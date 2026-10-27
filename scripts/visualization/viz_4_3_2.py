import os

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from rasterio.windows import Window

S1_STACKED_DIR = "../../data/sentinel1_stacked"
OUT_PATH = "figures/fig_4_3_orbit_asymmetry.png"
YEAR = 2023
MONTH = 12
VV_ASC_BAND = 1
VV_DESC_BAND = 3
ORIGIN_X = 530000.0
ORIGIN_Y = 2365020.0
PIXEL_SIZE = 10.0
CENTRE_X = 598235
CENTRE_Y = 2321798
WINDOW_PX = 300
READ_SHAPE = 300
VV_VMIN = -20.0
VV_VMAX = 2.0
DIFF_LIMIT = 20.0


def build_window():
    col_off = int((CENTRE_X - ORIGIN_X) / PIXEL_SIZE) - WINDOW_PX // 2
    row_off = int((ORIGIN_Y - CENTRE_Y) / PIXEL_SIZE) - WINDOW_PX // 2
    return Window(col_off, row_off, WINDOW_PX, WINDOW_PX)


def read_bands(path, bands, window):
    with rasterio.open(path) as src:
        print(f"path={path}_descriptions={src.descriptions}")
        data = src.read(bands, window=window, out_shape=(READ_SHAPE, READ_SHAPE)).astype(np.float32)
        if src.nodata is not None:
            data = np.where(data == src.nodata, np.nan, data)
    return data


def collect_panels():
    path = os.path.join(S1_STACKED_DIR, f"S1_stacked_{YEAR}_{MONTH:02d}.tif")
    stack = read_bands(path, [VV_ASC_BAND, VV_DESC_BAND], build_window())
    return {"asc": stack[0], "desc": stack[1], "diff": stack[0] - stack[1]}


def render(panels):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
    axes[0].imshow(panels["asc"], cmap="gray", vmin=VV_VMIN, vmax=VV_VMAX)
    axes[0].set_title("VV ascending")
    vv_image = axes[1].imshow(panels["desc"], cmap="gray", vmin=VV_VMIN, vmax=VV_VMAX)
    axes[1].set_title("VV descending")
    fig.colorbar(vv_image, ax=axes[1], fraction=0.046, label="dB")
    diff_image = axes[2].imshow(panels["diff"], cmap="RdBu_r", vmin=-DIFF_LIMIT, vmax=DIFF_LIMIT)
    axes[2].set_title("Ascending minus descending")
    fig.colorbar(diff_image, ax=axes[2], fraction=0.046, label="dB")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    extent_m = WINDOW_PX * PIXEL_SIZE / 1000
    fig.suptitle(f"Vinhomes Ocean Park, Gia Lam, {extent_m:.0f} km x {extent_m:.0f} km, December {YEAR}")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    print(f"written={OUT_PATH}")


def main():
    panels = collect_panels()
    render(panels)


if __name__ == "__main__":
    main()