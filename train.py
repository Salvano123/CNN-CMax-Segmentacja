import torch
import torch.optim as optim
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import numpy as np
import os
from tqdm import tqdm

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from shape_loader import ShapeLoader
from cmax_loss import CMaxLoss


def extract_event_probabilities(mask_probs, events, sensor_shape=(180, 240)):
    H, W = sensor_shape
    x, y = events[:, 1], events[:, 2]
    x_norm = (x / (W - 1)) * 2.0 - 1.0
    y_norm = (y / (H - 1)) * 2.0 - 1.0
    grid = torch.stack([x_norm, y_norm], dim=-1).view(1, 1, -1, 2)
    return F.grid_sample(mask_probs, grid, align_corners=True, padding_mode='border').squeeze(0).squeeze(1)


def find_optimal_flow_weighted(events, weights, criterion, device, iters=10, lr=5.0):
    with torch.enable_grad():
        flow = torch.zeros(2, dtype=torch.float32, device=device, requires_grad=True)
        optimizer_flow = optim.Adam([flow], lr=lr)

        valid_mask = weights > 0.1
        num_valid = valid_mask.sum()

        if num_valid < 20:
            return flow.detach()

        valid_events = events[valid_mask]
        valid_weights = weights[valid_mask]

        if num_valid > 1500:
            rand_idx = torch.randperm(num_valid, device=device)[:1500]
            opt_events = valid_events[rand_idx]
            opt_weights = valid_weights[rand_idx]
        else:
            opt_events = valid_events
            opt_weights = valid_weights

        for _ in range(iters):
            optimizer_flow.zero_grad()
            loss_raw, _ = criterion(opt_events, flow)
            loss_weighted = loss_raw * opt_weights.detach().mean()
            loss_weighted.backward()
            optimizer_flow.step()

    return flow.detach()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] START: Szybki CMax + Compactness(20.0) na Translacji | Urządzenie: {device}")

    NUM_CLASSES = 11
    NUM_BINS = 5
    BATCH_SIZE = 7500
    NUM_EPOCHS = 35

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("epoch_results", exist_ok=True)

    model = smp.Unet(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        in_channels=NUM_BINS + 2,
        classes=NUM_CLASSES,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = CMaxLoss(sensor_shape=(180, 240)).to(device)

    # Upewnić się że ścieżki są poprawne
    pathEvents = r"C:\Users\hp\Documents\inz\model\Shapes_Translation\events.txt"
    pathCalib = r"C:\Users\hp\Documents\inz\model\Shapes_Translation\calib.txt"
    startTime = 0.0

    loader = ShapeLoader(pathEvents, pathCalib, startTime=startTime, device=device)
    loader.load_events()
    loader.rectify_events()

    best_loss = float('inf')

    H, W = 180, 240
    y_grid, x_grid = torch.meshgrid(torch.linspace(-1, 1, H, device=device),
                                    torch.linspace(-1, 1, W, device=device),
                                    indexing='ij')
    coord_grid = torch.stack([x_grid, y_grid], dim=0).unsqueeze(0)

    total_events = loader.num_rectified_events
    total_batches = total_events // BATCH_SIZE

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0

        batch_starts = list(range(0, total_batches * BATCH_SIZE, BATCH_SIZE))
        pbar = tqdm(batch_starts, desc=f"Epoka {epoch + 1}/{NUM_EPOCHS}", unit="batch")

        last_vis_data = None
        last_iwe_total = None

        for batch_idx, start_idx in enumerate(pbar):
            end_idx = start_idx + BATCH_SIZE
            optimizer.zero_grad()

            voxel_grid = loader.generate_voxel_grid(start_idx, end_idx, num_bins=NUM_BINS, use_rectified=True)
            events = loader.get_rectified(start_idx, end_idx).float()

            voxel_input = torch.cat([voxel_grid.unsqueeze(0), coord_grid], dim=1)

            logits = model(voxel_input)
            mask_probs = F.softmax(logits, dim=1)
            event_probs = extract_event_probabilities(mask_probs, events)

            event_presence = torch.sum(torch.abs(voxel_grid), dim=0)
            event_mask_raw = (event_presence > 1e-5).float().unsqueeze(0).unsqueeze(0)
            event_mask = F.max_pool2d(event_mask_raw, kernel_size=15, stride=1, padding=7).squeeze()
            empty_space_mask = 1.0 - event_mask

            bg_penalty = torch.mean(mask_probs[0, 1:] * empty_space_mask)

            batch_cmax_loss = torch.tensor(0.0, device=device)
            compactness_loss = torch.tensor(0.0, device=device)
            active_classes = 0

            batch_iwe_sum = torch.zeros((H, W), device=device)

            for k in range(1, NUM_CLASSES):
                probs_k = event_probs[k]
                if probs_k.sum() < 20.0: continue
                active_classes += 1

                v_opt = find_optimal_flow_weighted(events, probs_k, criterion, device)

                assigned_mask = mask_probs[0].argmax(dim=0) == k
                assigned_probs = extract_event_probabilities(assigned_mask.float().unsqueeze(0).unsqueeze(0), events)

                mask_1d = assigned_probs.squeeze() > 0.5
                valid_events = events[mask_1d]

                if len(valid_events) > 10:
                    loss_k, iwe_k = criterion(valid_events, v_opt)
                    confidence = probs_k[mask_1d].mean()
                    batch_cmax_loss = batch_cmax_loss + (loss_k * confidence)

                    batch_iwe_sum += iwe_k

                mask_k = mask_probs[0, k] * event_mask
                mass_k = mask_k.sum() + 1e-8
                center_x = torch.sum(mask_k * x_grid) / mass_k
                center_y = torch.sum(mask_k * y_grid) / mass_k
                spatial_var = torch.sum(mask_k * ((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)) / mass_k

                compactness_loss = compactness_loss + spatial_var

            if isinstance(batch_cmax_loss, torch.Tensor) and active_classes > 0:
                LAMBDA_COMPACT = 20.0
                LAMBDA_BG = 10.0

                total_loss = batch_cmax_loss + (LAMBDA_COMPACT * compactness_loss) + (LAMBDA_BG * bg_penalty)

                total_loss.backward()
                optimizer.step()
                epoch_loss += total_loss.item()
                pbar.set_postfix(Loss=f"{total_loss.item():.2f}", Act=active_classes)

            # Zapisujemy dane dla ostatniego batcha do wizualizacji
            if batch_idx == len(batch_starts) - 1:
                last_vis_data = {
                    "summed": torch.sum(voxel_grid, dim=0).cpu().numpy(),
                    "mask": torch.argmax(mask_probs, dim=1).squeeze(0).cpu().numpy()
                }
                last_iwe_total = batch_iwe_sum.detach().cpu().numpy()

        avg_epoch_loss = epoch_loss / len(batch_starts)
        print(f"\n[*] Epoka {epoch + 1} skończona. Średni Loss: {avg_epoch_loss:.4f}")

        if last_vis_data is not None and last_iwe_total is not None:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))

            # Panel 1: Oryginał
            vmax = np.max(np.abs(last_vis_data["summed"])) + 1e-5
            axes[0].imshow(last_vis_data["summed"], cmap='bwr', vmin=-vmax, vmax=vmax)
            axes[0].set_title("Oryginalne Wydarzenia")
            axes[0].axis('off')

            # Panel 2: Segmentacja
            axes[1].imshow(last_vis_data["mask"], cmap='tab20', vmin=0, vmax=NUM_CLASSES - 1)
            axes[1].set_title(f"Segmentacja (Epoka {epoch + 1})")
            axes[1].axis('off')

            # Panel 3: IWE (Wyostrzony Ruch)
            vmax_iwe = np.max(np.abs(last_iwe_total)) + 1e-5
            axes[2].imshow(last_iwe_total, cmap='gray', vmin=0, vmax=vmax_iwe)
            axes[2].set_title(f"Wyostrzony Ruch (IWE)")
            axes[2].axis('off')

            filepath = os.path.join("epoch_results", f"epoka_{epoch + 1:03d}.png")
            fig.savefig(filepath, bbox_inches='tight', dpi=150)
            plt.close(fig)

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            print(f"[*] Znaleziono nowy najlepszy model! Zapisuję...")
            torch.save(model.state_dict(), "unet_best_cmax.pth")


if __name__ == "__main__":
    main()