import cv2
import torch
import numpy as np


class ShapeLoader:
    def __init__(self, pathEvents, pathCalib, startTime, device="cpu"):
        self.pathEvents = pathEvents
        self.pathCalib = pathCalib
        self.startTime = startTime
        self.device = device
        self.sensor_shape = (180, 240)
        self.events = None
        self.rectified = None
        self.num_events = 0
        self.num_rectified_events = 0

    def load_events(self):
        events = []

        with open(self.pathEvents, 'r') as file:
            for line in file:
                if line.startswith("#") or line.strip() == "":
                    continue
                parts = line.strip().split()
                if len(parts) != 4:
                    continue
                t, x, y, p = map(float, parts)
                if self.startTime is None or t >= self.startTime:
                    events.append([1e6 * t, x, y, p])

        # wrzucamy od razu w tensor
        self.events = torch.tensor(events, dtype=torch.float32, device=self.device)
        self.num_events = self.events.shape[0]

    def rectify_events(self):
        # wczytanie parametrów kalibracyjnych
        with open(self.pathCalib, "r") as f:
            line = f.readline().strip()
            calib = list(map(float, line.split()))
            if len(calib) != 9:
                raise ValueError(
                    f"Niepoprawna liczba parametrów w {self.pathCalib} (oczekiwano 9, jest {len(calib)})."
                )

        fx, fy, cx, cy, k1, k2, p1, p2, k3 = calib

        cameraMatrix = np.array([[fx, 0, cx],
                                 [0, fy, cy],
                                 [0, 0, 1]], dtype=np.float32)
        distCoeffs = np.array([k1, k2, p1, p2, k3], dtype=np.float32)

        # bierzemy tylko kolumny x,y → (N,2)
        pts_np = self.events[:, 1:3].cpu().numpy().reshape(-1, 1, 2)

        # korekcja OpenCV
        undistorted = cv2.undistortPoints(pts_np, cameraMatrix, distCoeffs, P=cameraMatrix)
        undistorted = undistorted.reshape(-1, 2)  # (N,2)

        # konwersja z powrotem do torch
        undistorted_torch = torch.from_numpy(undistorted).to(self.device)

        # podmieniamy x,y w tensorze events
        rectified = self.events.clone()
        rectified[:, 1:3] = undistorted_torch

        # maska: zostawiamy tylko eventy w sensorze
        mask_x = (rectified[:, 1] >= 0) & (rectified[:, 1] < self.sensor_shape[1])
        mask_y = (rectified[:, 2] >= 0) & (rectified[:, 2] < self.sensor_shape[0])
        mask = mask_x & mask_y

        self.rectified = rectified[mask]
        self.num_rectified_events = self.rectified.shape[0]

    def get_events(self, idx_start, idx_end):
        return self.events[idx_start:idx_end]

    def get_rectified(self, idx_start, idx_end):
        return self.rectified[idx_start:idx_end]

    def generate_voxel_grid(self, idx_start, idx_end, num_bins=5, use_rectified=True):
        """
        Konwertuje paczkę zdarzeń na reprezentację Voxel Grid (B, H, W).
        """
        if use_rectified and self.rectified is not None:
            events = self.get_rectified(idx_start, idx_end)
        else:
            events = self.get_events(idx_start, idx_end)

        H, W = self.sensor_shape
        if len(events) == 0:
            return torch.zeros((num_bins, H, W), dtype=torch.float32, device=self.device)

        t = events[:, 0]
        # Zaokrąglamy ułamkowe współrzędne (z rectify) do całkowitych pikseli
        x = events[:, 1].round().long()
        y = events[:, 2].round().long()
        p = events[:, 3]

        # Konwersja polaryzacji {0, 1} na {-1, 1}
        if p.min() >= 0:
            p = (p * 2.0) - 1.0

        # Maska bezpieczeństwa, by nie wyjść poza tablicę po zaokrągleniu
        valid_mask = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        t, x, y, p = t[valid_mask], x[valid_mask], y[valid_mask], p[valid_mask]

        if len(t) == 0:
            return torch.zeros((num_bins, H, W), dtype=torch.float32, device=self.device)

        # 1. Normalizacja czasu
        t_min, t_max = t.min(), t.max()
        if t_min == t_max:
            t_norm = torch.zeros_like(t)
        else:
            t_norm = (num_bins - 1) * (t - t_min) / (t_max - t_min)

        # 2. Indeksy warstw czasowych
        t0 = t_norm.floor().long()
        t1 = t0 + 1
        t1 = torch.clamp(t1, max=num_bins - 1)

        # 3. Wagi interpolacji
        w0 = t1.float() - t_norm
        w1 = t_norm - t0.float()

        # Korekta dla ostatniego zdarzenia
        w0[t0 == t1] = 1.0
        w1[t0 == t1] = 0.0

        # 4. Inicjalizacja i akumulacja (scatter_add_)
        voxel_grid = torch.zeros((num_bins, H, W), dtype=torch.float32, device=self.device)

        idx0 = t0 * H * W + y * W + x
        idx1 = t1 * H * W + y * W + x

        val0 = p * w0
        val1 = p * w1

        voxel_grid.view(-1).scatter_add_(0, idx0, val0)
        voxel_grid.view(-1).scatter_add_(0, idx1, val1)

        return voxel_grid