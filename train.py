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
            loss = criterion(events_k, flow)
            loss.backward()
            optimizer_flow.step()
    return flow.detach()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] START PEŁNEGO TRENINGU | Urządzenie: {device}")

    # --- Konfiguracja ---
    NUM_CLASSES = 8
    NUM_BINS = 5
    BATCH_SIZE = 5000
    NUM_EPOCHS = 200  # Przy pełnym datasecie 30 epok to już bardzo dużo czasu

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
    pathEvents = r"C:\Users\hp\Documents\inz\model\Shapes_Translation\events.txt"
    pathCalib = r"C:\Users\hp\Documents\inz\model\Shapes_Translation\calib.txt"

    loader = ShapeLoader(pathEvents, pathCalib, startTime=0, device=device)
    loader.load_events()
    best_loss = float('inf')
    # Konfiguracja okna do wizualizacji
    plt.ion()
    fig, (ax_real, ax_pred) = plt.subplots(1, 2, figsize=(12, 5))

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
            voxel_grid = loader.generate_voxel_grid(start_idx, end_idx, num_bins=NUM_BINS, use_rectified=False)
            voxel_input = voxel_grid.unsqueeze(0)
            events = loader.get_events(start_idx, end_idx).float()

            # 2. Forward UNet
            logits = model(voxel_input)
            mask_probs = F.softmax(logits, dim=1)
            event_probs = extract_event_probabilities(mask_probs, events)

            batch_loss = 0.0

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
                loss_k = criterion(events, v_opt, event_weights=probs_k)
                batch_loss += loss_k

            # ---> TUTAJ KOŃCZY SIĘ PĘTLA FOR K <---


            # Upewniamy się, że batch_loss to tensor
            if isinstance(batch_loss, torch.Tensor):
                total_loss = batch_loss

                total_loss.backward()  # Teraz wykonuje się tylko RAZ na paczkę!
                optimizer.step()
                epoch_loss += total_loss.item()
                pbar.set_postfix(L=f"{total_loss.item():.2f}")
            # =========================================================

            # Jeśli to ostatni batch w epoce, zapisz dane do narysowania
            if batch_idx == len(batch_starts) - 1:
                last_vis_data = {
                    "summed": torch.sum(voxel_grid, dim=0).cpu().numpy(),
                    "mask": torch.argmax(mask_probs, dim=1).squeeze(0).cpu().numpy(),
                    "loss": batch_loss.item() if isinstance(batch_loss, torch.Tensor) else 0
                }

        # --- WIZUALIZACJA PO EPOCE ---
        if last_vis_data is not None:
            with torch.no_grad():
                ax_real.clear()
                vmax = np.max(np.abs(last_vis_data["summed"])) + 1e-5
                ax_real.imshow(last_vis_data["summed"], cmap='bwr', vmin=-vmax, vmax=vmax)
                ax_real.set_title(f"Ostatni Batch - Oryginał")
                ax_real.axis('off')

                ax_pred.clear()
                ax_pred.imshow(last_vis_data["mask"], cmap='tab10', vmin=0, vmax=7)
                ax_pred.set_title(f"Segmentacja po Epoce {epoch + 1}")
                ax_pred.axis('off')

                plt.pause(0.5)

                # --- LOGIKA ZAPISU NAJLEPSZEGO MODELU ---
                avg_epoch_loss = epoch_loss / len(batch_starts)
                print(f"\n[*] Epoka {epoch + 1} skończona. Średni Loss: {avg_epoch_loss:.4f}")

                # Jeśli obecna epoka ma lepszy (bardziej ujemny) loss niż dotychczasowy rekord:
                if avg_epoch_loss < best_loss:
                    best_loss = avg_epoch_loss
                    print(f"[*] Znaleziono nowy najlepszy model (Loss: {best_loss:.4f})! Zapisuję...")

                    # Zapisujemy pod jedną, stałą nazwą - nadpisując poprzedni słabszy model
                    torch.save(model.state_dict(), "unet_best_cmax.pth")


    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()