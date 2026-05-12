import torch
import torch.nn as nn


class CMaxLoss(nn.Module):
    def __init__(self, sensor_shape=(180, 240)):
        super(CMaxLoss, self).__init__()
        self.height, self.width = sensor_shape

    def warp_events(self, events, flow, reference=0.5):
        ts = events[:, 0]
        x = events[:, 1]
        y = events[:, 2]
        p = events[:, 3] # Polaryzacja

        maxTs = ts[-1]
        minTs = ts[0]
        tSpan = maxTs - minTs + 1e-9

        tsRef = minTs + tSpan * reference
        dt = (ts - tsRef) / tSpan

        x_warped = x - dt * flow[0]
        y_warped = y - dt * flow[1]

        warpedEvents = torch.stack([dt, x_warped, y_warped, p], dim=-1)

        return warpedEvents, dt

    def calculate_iwe(self, warped_events, dt, event_weights=None):
        """
        event_weights: tensor [N] z prawdopodobieństwami z UNeta.
                       Jeśli podane, wariancja będzie przez nie zważona.
        """
        N = warped_events.shape[0]
        image = warped_events.new_zeros((self.height * self.width))

        floor_xy = torch.floor(warped_events[:, 1:3])
        frac_xy = warped_events[:, 1:3] - floor_xy
        floor_xy = floor_xy.long()
        x = floor_xy[:, 0]
        y = floor_xy[:, 1]

        inds = torch.cat([
            x + y * self.width,
            x + (y + 1) * self.width,
            (x + 1) + y * self.width,
            (x + 1) + (y + 1) * self.width
        ], dim=-1)

        inds_mask = torch.cat([
            (0 <= x) * (x < self.width) * (0 <= y) * (y < self.height),
            (0 <= x) * (x < self.width) * (0 <= y + 1) * (y + 1 < self.height),
            (0 <= x + 1) * (x + 1 < self.width) * (0 <= y) * (y < self.height),
            (0 <= x + 1) * (x + 1 < self.width) * (0 <= y + 1) * (y + 1 < self.height)
        ], dim=-1)

        inds = (inds * inds_mask).long()

        w_pos0 = (1 - frac_xy[:, 0]) * (1 - frac_xy[:, 1])
        w_pos1 = (1 - frac_xy[:, 0]) * frac_xy[:, 1]
        w_pos2 = frac_xy[:, 0] * (1 - frac_xy[:, 1])
        w_pos3 = frac_xy[:, 0] * frac_xy[:, 1]

        vals = torch.cat([w_pos0, w_pos1, w_pos2, w_pos3], dim=-1)
        vals = vals * inds_mask

        if event_weights is not None:
            # Powielamy wagi 4-krotnie (bo każde zdarzenie rzutuje na 4 piksele)
            weights_expanded = event_weights.repeat(4)
            vals = vals * weights_expanded

        image.scatter_add_(0, inds, vals)
        return image.reshape((self.height, self.width))

    def variance_loss(self, iwe):
        """
        ZGODNIE Z KONCEPCJĄ: Liczymy wariancję TYLKO dla segmentu.
        Ignorujemy całe puste tło matrycy 180x240, które sztucznie zaniżało średnią.
        """
        valid_pixels = iwe[iwe > 1e-6]
        if valid_pixels.numel() < 2:
            return torch.tensor(0.0, device=iwe.device, requires_grad=True)
        mean = torch.mean(valid_pixels)
        variance = torch.mean((valid_pixels - mean) ** 2)

        return variance

    def forward(self, events, flow, event_weights=None):
        """
        Główna funkcja wywoływana podczas liczenia straty w pętli uczącej.
        """
        warped_events, dt = self.warp_events(events, flow)
        iwe = self.calculate_iwe(warped_events, dt, event_weights)
        variance = self.variance_loss(iwe)

        return -variance