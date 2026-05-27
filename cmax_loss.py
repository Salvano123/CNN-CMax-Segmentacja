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
        p = events[:, 3]

        maxTs = ts[-1]
        minTs = ts[0]
        tSpan = maxTs - minTs + 1e-9

        tsRef = minTs + tSpan * reference
        dt = (ts - tsRef) / tSpan

        x_warped = x - dt * flow[0]
        y_warped = y - dt * flow[1]

        warpedEvents = torch.stack([dt, x_warped, y_warped, p], dim=-1)

        return warpedEvents, dt

    def calculate_iwe(self, warped_events, dt):
        N = warped_events.shape[0]
        image = warped_events.new_zeros((self.height * self.width))

        # Zabezpieczenie przed rzutowaniem zdarzeń z tła w lewy górny róg
        x_clamped = torch.clamp(warped_events[:, 1], 0, self.width - 1.001)
        y_clamped = torch.clamp(warped_events[:, 2], 0, self.height - 1.001)

        floor_x = torch.floor(x_clamped).long()
        floor_y = torch.floor(y_clamped).long()

        frac_x = x_clamped - floor_x.float()
        frac_y = y_clamped - floor_y.float()

        inds = torch.cat([
            floor_x + floor_y * self.width,
            floor_x + (floor_y + 1) * self.width,
            (floor_x + 1) + floor_y * self.width,
            (floor_x + 1) + (floor_y + 1) * self.width
        ], dim=-1)

        inds_mask = torch.cat([
            (0 <= floor_x) * (floor_x < self.width) * (0 <= floor_y) * (floor_y < self.height),
            (0 <= floor_x) * (floor_x < self.width) * (0 <= floor_y + 1) * (floor_y + 1 < self.height),
            (0 <= floor_x + 1) * (floor_x + 1 < self.width) * (0 <= floor_y) * (floor_y < self.height),
            (0 <= floor_x + 1) * (floor_x + 1 < self.width) * (0 <= floor_y + 1) * (floor_y + 1 < self.height)
        ], dim=-1)

        w_pos0 = (1 - frac_x) * (1 - frac_y)
        w_pos1 = (1 - frac_x) * frac_y
        w_pos2 = frac_x * (1 - frac_y)
        w_pos3 = frac_x * frac_y

        vals = torch.cat([w_pos0, w_pos1, w_pos2, w_pos3], dim=-1)
        vals = vals * inds_mask

        # Maskowanie nieważnych indeksów (żeby nie psuć piksela 0,0)
        valid_inds = inds[inds_mask > 0]
        valid_vals = vals[inds_mask > 0]

        image.scatter_add_(0, valid_inds, valid_vals)
        return image.reshape((self.height, self.width))

    def variance_loss(self, iwe):
        valid_pixels = iwe[iwe > 1e-6]
        if valid_pixels.numel() < 2:
            return torch.tensor(0.0, device=iwe.device, requires_grad=True)

        mean = torch.mean(valid_pixels)
        variance = torch.mean((valid_pixels - mean) ** 2)
        return variance

    def forward(self, events, flow):
        if events.shape[0] == 0:
            dummy = torch.tensor(0.0, device=events.device, requires_grad=True)
            return dummy, torch.zeros((self.height, self.width), device=events.device)

        warped_events, dt = self.warp_events(events, flow)
        iwe = self.calculate_iwe(warped_events, dt)
        variance = self.variance_loss(iwe)

        return -variance, iwe