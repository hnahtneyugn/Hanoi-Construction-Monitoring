import os
import glob
import rasterio
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = "../../data/open_buildings_temporal_v1_cleaned"
OUT_DIR = "../../images/open_buildings_height_distributions"
HEIGHT_BAND = 2

def plot_year(path: str, out_path: str):
    with rasterio.open(path) as src:
        height = src.read(HEIGHT_BAND).astype(np.float32)

    valid = height[(height > 0) & ~np.isnan(height)]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(valid, bins=100, range=(0, 100), color="#3b4cc0", edgecolor="none")
    ax.axvline(30, color="red", linestyle="--", label="30m Class 2 threshold")
    ax.set_yscale("log")
    ax.set_xlabel("building_height (m)")
    ax.set_ylabel("pixel count (log scale)")
    ax.set_title(os.path.basename(path))
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved to {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(BASE_DIR, "*.tif")))
    for path in files:
        basename = os.path.basename(path)
        out_path = os.path.join(OUT_DIR, basename.replace(".tif", "_height_dist.png"))
        plot_year(path, out_path)


if __name__ == "__main__":
    main()