import os
import glob
import rasterio
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GBA_HEIGHT_TIF = "../../data/gba/gba_height_hanoi.tif"
CLASSIFIED_DIR = "../../data/open_buildings_classified"
OUT_DIR = "../../images/height_distributions_post_fusion"

FINAL_HEIGHT_BAND = 2

def plot_hist(valid: np.ndarray, title: str, out_path: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(valid, bins=100, range=(0, 100), color="#3b4cc0", edgecolor="none")
    ax.axvline(30, color="red", linestyle="--", label="30m Class 2 threshold")
    ax.set_yscale("log")
    ax.set_xlabel("height (m)")
    ax.set_ylabel("pixel count (log scale)")
    ax.set_title(title)
    ax.legend()

    if valid.size > 0:
        pctiles = np.percentile(valid, [50, 90, 99])
        ax.text(
            0.98, 0.95,
            f"p50={pctiles[0]:.1f} p90={pctiles[1]:.1f} p99={pctiles[2]:.1f}",
            transform=ax.transAxes, ha="right", va="top",
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved to {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with rasterio.open(GBA_HEIGHT_TIF) as src:
        gba_height = src.read(1).astype(np.float32)
    gba_valid = gba_height[(gba_height > 0) & ~np.isnan(gba_height)]
    plot_hist(gba_valid, "GBA rasterized height (Hanoi)", os.path.join(OUT_DIR, "gba_height_dist.png"))

    files = sorted(glob.glob(os.path.join(CLASSIFIED_DIR, "*.tif")))
    for path in files:
        basename = os.path.basename(path)
        with rasterio.open(path) as src:
            final_height = src.read(FINAL_HEIGHT_BAND).astype(np.float32)
        valid = final_height[(final_height > 0) & ~np.isnan(final_height)]
        out_path = os.path.join(OUT_DIR, basename.replace(".tif", "_final_height_dist.png"))
        plot_hist(valid, f"{basename} final_height (post-fusion)", out_path)


if __name__ == "__main__":
    main()