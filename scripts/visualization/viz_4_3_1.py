import os

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from rasterio.windows import Window

S1_RAW_DIR = "../../data/sentinel1"
S1_LIA_DIR = "../../data/sentinel1_lia_corrected"
DEM_PATH = "../../data/copernicus_dem/Hanoi_DEM_10m.tif"
OUT_PATH = "figures/fig_4_3_lia_correction.png"
YEAR = 2023
MONTH = 12
ORBIT = "ASC"
VV_BAND = 1
ORIGIN_X = 530000.0
ORIGIN_Y = 2365020.0
PIXEL_SIZE = 10.0
CENTRE_X = 536778
CENTRE_Y = 2330469
WINDOW_PX = 3000
READ_SHAPE = 750
VV_VMIN = -20.0
VV_VMAX = -2.0
SLOPE_VMAX = 35.0


def build_window():
    col_off = int((CENTRE_X - ORIGIN_X) / PIXEL_SIZE) - WINDOW_PX // 2
    row_off = int((ORIGIN_Y - CENTRE_Y) / PIXEL_SIZE) - WINDOW_PX // 2
    return Window(col_off, row_off, WINDOW_PX, WINDOW_PX)


def read_band(path, band, window):
    with rasterio.open(path) as src:
        data = src.read(band, window=window, out_shape=(READ_SHAPE, READ_SHAPE)).astype(np.float32)
        if src.nodata is not None:
            data = np.where(data == src.nodata, np.nan, data)
    return data


def report_descriptions(path):
    with rasterio.open(path) as src:
        print(f"path={path}_bands={src.count}_descriptions={src.descriptions}")


def compute_slope(elevation):
    dzdy, dzdx = np.gradient(elevation, PIXEL_SIZE)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


def collect_panels():
    window = build_window()
    raw_path = os.path.join(S1_RAW_DIR, f"S1_{YEAR}_{MONTH:02d}_{ORBIT}.tif")
    lia_path = os.path.join(S1_LIA_DIR, f"S1_{YEAR}_{MONTH:02d}_{ORBIT}_corrected.tif")
    report_descriptions(raw_path)
    report_descriptions(lia_path)
    elevation = read_band(DEM_PATH, 1, window)
    return {
        "slope": compute_slope(elevation),
        "before": read_band(raw_path, VV_BAND, window),
        "after": read_band(lia_path, VV_BAND, window),
    }


def render(panels):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
    slope_image = axes[0].imshow(panels["slope"], cmap="magma", vmin=0.0, vmax=SLOPE_VMAX)
    axes[0].set_title("Terrain slope")
    fig.colorbar(slope_image, ax=axes[0], fraction=0.046, label="degrees")
    axes[1].imshow(panels["before"], cmap="gray", vmin=VV_VMIN, vmax=VV_VMAX)
    axes[1].set_title("VV before correction")
    vv_image = axes[2].imshow(panels["after"], cmap="gray", vmin=VV_VMIN, vmax=VV_VMAX)
    axes[2].set_title("VV after correction")
    fig.colorbar(vv_image, ax=axes[2], fraction=0.046, label="dB")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    extent_km = WINDOW_PX * PIXEL_SIZE / 1000.0
    fig.suptitle(f"Ba Vi, {extent_km:.2f} km x {extent_km:.2f} km, December {YEAR}, {ORBIT}")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    print(f"written={OUT_PATH}")


def main():
    panels = collect_panels()
    delta = np.nanmean(panels["after"] - panels["before"])
    print(f"mean_shift_db={delta:.4f}")
    render(panels)


if __name__ == "__main__":
    main()