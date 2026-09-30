import os
import glob
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GBA_HEIGHT_TIF = "../../data/gba/gba_height_hanoi.tif"
CLASSIFIED_DIR = "../../data/open_buildings_classified"
OUT_DIR = "../../images/height_distributions_post_fusion"

FINAL_HEIGHT_BAND = 2
CLASS2_THRESHOLD = 30
HIST_BINS = 100
HIST_RANGE = (0, 100)


def valid_heights(array):
    return array[(array > 0) & ~np.isnan(array)]


def plot_hist(heights, title: str, out_path: str):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(heights, bins=HIST_BINS, range=HIST_RANGE, color="#3b4cc0", edgecolor="none")
    ax.axvline(CLASS2_THRESHOLD, color="red", linestyle="--", label=f"{CLASS2_THRESHOLD}m Class 2 threshold")
    ax.set_yscale("log")
    ax.set_xlabel("height (m)")
    ax.set_ylabel("pixel count (log scale)")
    ax.set_title(title)
    ax.legend()

    if heights.size > 0:
        p50, p90, p99 = np.percentile(heights, [50, 90, 99])
        ax.text(0.98, 0.95, f"p50={p50:.1f} p90={p90:.1f} p99={p99:.1f}",
                transform=ax.transAxes, ha="right", va="top")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Wrote {out_path}")


def read_band(path: str, band: int):
    with rasterio.open(path) as src:
        return src.read(band).astype(np.float32)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    gba = valid_heights(read_band(GBA_HEIGHT_TIF, 1))
    plot_hist(gba, "GBA rasterized height (Hanoi)", os.path.join(OUT_DIR, "gba_height_dist.png"))

    for path in sorted(glob.glob(os.path.join(CLASSIFIED_DIR, "*.tif"))):
        basename = os.path.basename(path)
        heights = valid_heights(read_band(path, FINAL_HEIGHT_BAND))
        out_path = os.path.join(OUT_DIR, basename.replace(".tif", "_final_height_dist.png"))
        plot_hist(heights, f"{basename} final_height (post-fusion)", out_path)


if __name__ == "__main__":
    main()
