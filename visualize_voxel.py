import torch
import numpy as np
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from shape_loader import ShapeLoader


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Używam urządzenia: {device}")

    # Zmieńcie ścieżki na swoje lokalne!
    pathEvents = r"C:\Users\hp\Documents\inz\model\Shapes_Translation\events.txt"
    pathCalib = r"C:\Users\hp\Documents\inz\model\Shapes_Translation\calib.txt"
    startTime = 0

    loader = ShapeLoader(pathEvents, pathCalib, startTime, device=device)
    loader.load_events()
    print(f"Załadowano {loader.num_events} oryginalnych zdarzeń.")

    batch_size = 5000
    start_idx = 10000*200
    end_idx = start_idx + batch_size
    num_bins = 5

    voxel_grid = loader.generate_voxel_grid(start_idx, end_idx, num_bins=num_bins, use_rectified=False)
    voxel_np = voxel_grid.cpu().numpy()

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    fig.suptitle(f"Voxel Grid (Oryginalne zdarzenia, Paczka: {batch_size})", fontsize=16)

    vmax = np.max(np.abs(voxel_np))
    if vmax == 0: vmax = 1.0
    vmin = -vmax

    for i in range(num_bins):
        row = i // 3
        col = i % 3
        ax = axes[row, col]

        im = ax.imshow(voxel_np[i], cmap='bwr', vmin=vmin, vmax=vmax)
        ax.set_title(f"Bin czasowy {i + 1}/{num_bins}")
        ax.axis('off')

    ax_sum = axes[1, 2]
    summed_grid = np.sum(voxel_np, axis=0)
    im_sum = ax_sum.imshow(summed_grid, cmap='bwr', vmin=vmin, vmax=vmax)
    ax_sum.set_title("Zsumowany Voxel Grid (Cała paczka)")
    ax_sum.axis('off')

    fig.colorbar(im, ax=axes.ravel().tolist(), label="Wartość w Voxel Gridzie", aspect=40)

    plt.show()


if __name__ == "__main__":
    main()