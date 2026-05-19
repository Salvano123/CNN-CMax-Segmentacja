import torch
import torch.optim as optim
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import numpy as np
import os
from tqdm import tqdm

import matplotlib

matplotlib.use('TkAgg')  # Lub 'Qt5Agg' zależnie od Twojego systemu
import matplotlib.pyplot as plt

from shape_loader import ShapeLoader
from cmax_loss import CMaxLoss


def display_iwe(iwe_dict: dict, voxel_grid: torch.Tensor, mask_probs: torch.Tensor, batch_idx: int):
    """Display original events and segmentation on top, IWE per segment below."""
    n = len(iwe_dict)
    if n == 0:
        return

    n_cols = max(n, 2)
    fig = plt.figure(num="IWE Display", figsize=(max(12, 3 * n_cols), 8))
    fig.clf()
    gs = fig.add_gridspec(2, n_cols, hspace=0.4, wspace=0.3)

    mid = n_cols // 2
    ax_ev = fig.add_subplot(gs[0, :mid])
    ax_seg = fig.add_subplot(gs[0, mid:])

    events_img = torch.sum(voxel_grid, dim=0).detach().cpu().numpy()
    vmax_ev = np.abs(events_img).max() + 1e-5
    ax_ev.imshow(events_img, cmap='bwr', vmin=-vmax_ev, vmax=vmax_ev)
    ax_ev.set_title("Oryginalne zdarzenia")
    ax_ev.axis('off')

    seg_img = torch.argmax(mask_probs, dim=1).squeeze(0).detach().cpu().numpy()
    ax_seg.imshow(seg_img, cmap='tab10', vmin=0, vmax=mask_probs.shape[1] - 1)
    ax_seg.set_title("Segmentacja")
    ax_seg.axis('off')

    for i, (k, iwe) in enumerate(sorted(iwe_dict.items())):
        ax = fig.add_subplot(gs[1, i])
        iwe_img = iwe.detach().cpu().numpy()
        vmax_iwe = np.abs(iwe_img).max() + 1e-5
        ax.imshow(iwe_img, cmap='bwr', vmin=-vmax_iwe, vmax=vmax_iwe)
        ax.set_title(f"Segment {k}")
        ax.axis('off')

    fig.suptitle(f"Batch {batch_idx + 1}", fontsize=12)
    fig.tight_layout()
    # fig.canvas.draw()
    # fig.canvas.flush_events()
    # plt.waitforbuttonpress()
    plt.pause(0.001)


def extract_event_probabilities(mask_probs, events, sensor_shape=(180, 240)):
    H, W = sensor_shape
    x, y = events[:, 1], events[:, 2]
    x_norm = (x / (W - 1)) * 2.0 - 1.0
    y_norm = (y / (H - 1)) * 2.0 - 1.0
    grid = torch.stack([x_norm, y_norm], dim=-1).view(1, 1, -1, 2)
    return F.grid_sample(mask_probs, grid, align_corners=True, padding_mode='border').squeeze()


def find_optimal_flow(events_k, criterion, device, iters=20, lr=5.0):
    with torch.enable_grad():
        flow = torch.zeros(2, dtype=torch.float32, device=device, requires_grad=True)
        optimizer_flow = optim.Adam([flow], lr=lr)
        for _ in range(iters):
            optimizer_flow.zero_grad()
            loss, _ = criterion(events_k, flow)
            loss.backward()
            optimizer_flow.step()
    return flow.detach()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] START PEŁNEGO TRENINGU | Urządzenie: {device}")

    # --- Konfiguracja ---
    NUM_CLASSES = 8
    NUM_BINS = 5
    BATCH_SIZE = 15000
    NUM_EPOCHS = 200

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("epoch_results", exist_ok=True)

    # --- Modele ---
    model = smp.Unet(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=NUM_BINS,
        classes=NUM_CLASSES,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = CMaxLoss(sensor_shape=(180, 240)).to(device)

    # Ścieżki - UPEWNIJ SIĘ ŻE SĄ POPRAWNE
    pathEvents = r"/home/vision/Datasets/Tracking/shapes_translation/events.txt"
    pathCalib = r"/home/vision/Datasets/Tracking/shapes_translation/calib.txt"
    startTime = 0.0

    # pathEvents = r"/home/vision/Datasets/Tracking/shapes_rotation/events.txt"
    # pathCalib = r"/home/vision/Datasets/Tracking/shapes_rotation/calib.txt"
    # startTime = 9.0

    loader = ShapeLoader(pathEvents, pathCalib, startTime=startTime, device=device)
    loader.load_events()
    loader.rectify_events()

    best_loss = float('inf')

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0

        LIMIT_BATCHES = 8

        batch_starts = list(range(0, LIMIT_BATCHES * BATCH_SIZE, BATCH_SIZE))
        print(f"[*] Rozpoczynam mikro-trening na {len(batch_starts)} paczkach (od początku datasetu).")
        pbar = tqdm(batch_starts, desc=f"Epoka {epoch + 1}/{NUM_EPOCHS}", unit="batch")

        # Kontenery na dane z OSTATNIEGO batcha
        last_vis_data = None

        for batch_idx, start_idx in enumerate(pbar):
            end_idx = start_idx + BATCH_SIZE
            optimizer.zero_grad()

            # 1. Dane
            voxel_grid = loader.generate_voxel_grid(start_idx, end_idx, num_bins=NUM_BINS, use_rectified=True)
            voxel_input = voxel_grid.unsqueeze(0)
            events = loader.get_rectified(start_idx, end_idx).float()

            # 2. Forward UNet
            logits = model(voxel_input)
            mask_probs = F.softmax(logits, dim=1)
            event_probs = extract_event_probabilities(mask_probs, events)

            batch_loss = 0.0
            iwe_dict = {}

            # 3. CMax dla każdego segmentu (k=1..7)
            for k in range(1, NUM_CLASSES):
                probs_k = event_probs[k]
                if probs_k.sum() < 10.0: continue

                with torch.no_grad():
                    # Wybieramy pewne zdarzenia dla optymalizacji ruchu
                    mask_conf = probs_k > 0.4
                    if mask_conf.sum() > 30:
                        v_opt = find_optimal_flow(events[mask_conf], criterion, device)
                    else:
                        v_opt = torch.zeros(2, device=device)

                # Strata ważona maską z sieci
                loss_k, iwe = criterion(events, v_opt, event_weights=probs_k)
                batch_loss += loss_k
                iwe_dict[k] = iwe.detach()

            display_iwe(iwe_dict, voxel_grid, mask_probs, batch_idx)

            # Upewniamy się, że batch_loss to tensor
            if isinstance(batch_loss, torch.Tensor):
                total_loss = batch_loss

                total_loss.backward()
                optimizer.step()
                epoch_loss += total_loss.item()
                pbar.set_postfix(L=f"{total_loss.item():.2f}")

            if batch_idx == len(batch_starts) - 1:
                last_vis_data = {
                    "summed": torch.sum(voxel_grid, dim=0).cpu().numpy(),
                    "mask": torch.argmax(mask_probs, dim=1).squeeze(0).cpu().numpy(),
                    "loss": batch_loss.item() if isinstance(batch_loss, torch.Tensor) else 0
                }

        with torch.no_grad():
            # --- LOGIKA ZAPISU NAJLEPSZEGO MODELU ---
            avg_epoch_loss = epoch_loss / len(batch_starts)
            print(f"\n[*] Epoka {epoch + 1} skończona. Średni Loss: {avg_epoch_loss:.4f}")

            # Jeśli obecna epoka ma lepszy (bardziej ujemny) loss niż dotychczasowy rekord:
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                print(f"[*] Znaleziono nowy najlepszy model (Loss: {best_loss:.4f})! Zapisuję...")

                torch.save(model.state_dict(), "unet_best_cmax.pth")

    input("\nPress Enter to exit...")


if __name__ == "__main__":
    main()