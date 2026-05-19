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
        x = events[:, 1]
        y = events[:, 2]
        p = events[:, 3]

        # Konwersja polaryzacji {0, 1} na {-1, 1}
        if p.min() >= 0:
            p = (p * 2.0) - 1.0

        # Maska bezpieczeństwa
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
        t1 = (t0 + 1).clamp(max=num_bins - 1)

        # 3. Wagi interpolacji czasowej
        w0 = t1.float() - t_norm
        w1 = t_norm - t0.float()

        # Korekta dla ostatniego zdarzenia
        w0[t0 == t1] = 1.0
        w1[t0 == t1] = 0.0

        # 4. Bilinear voting: indeksy przestrzenne i wagi
        x0 = x.floor().long()
        y0 = y.floor().long()
        x1 = (x0 + 1).clamp(max=W - 1)
        y1 = (y0 + 1).clamp(max=H - 1)

        dx = x - x0.float()
        dy = y - y0.float()

        wx0, wx1 = 1.0 - dx, dx
        wy0, wy1 = 1.0 - dy, dy

        # 5. Inicjalizacja i akumulacja (scatter_add_)
        voxel_grid = torch.zeros((num_bins, H, W), dtype=torch.float32, device=self.device)
        flat = voxel_grid.view(-1)

        for tb, wt in [(t0, w0), (t1, w1)]:
            base = tb * (H * W)
            flat.scatter_add_(0, base + y0 * W + x0, p * wt * wy0 * wx0)
            flat.scatter_add_(0, base + y0 * W + x1, p * wt * wy0 * wx1)
            flat.scatter_add_(0, base + y1 * W + x0, p * wt * wy1 * wx0)
            flat.scatter_add_(0, base + y1 * W + x1, p * wt * wy1 * wx1)

        return voxel_grid