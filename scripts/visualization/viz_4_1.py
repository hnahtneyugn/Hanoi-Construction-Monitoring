import os

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle
from rasterio.windows import Window

S1_DIR = "../../data/sentinel1_stacked"
S2_DIR = "../../data/sentinel2"
LABEL_DIR = "../../data/labels_monotonic"
OUT_PATH = "figures/fig_4_1_worked_example.png"
PATCH_ID = "p_004469_002633"
ROW_OFF = 4469
COL_OFF = 2633
SIZE = 128
YEAR_T1 = 2019
YEAR_T2 = 2022
LABEL_MONTH = 12
S2_RGB_BANDS = (3, 2, 1)
S1_VV_ASC_BAND = 1
BUILT_CLASSES = (1, 2)
INVALID_CLASS = 0
S1_VMIN = -22.0
S1_VMAX = -2.0
S2_PERCENTILES = (2.0, 98.0)


def window():
    return Window(COL_OFF, ROW_OFF, SIZE, SIZE)


def read_bands(path, bands):
    with rasterio.open(path) as src:
        data = src.read(bands, window=window()).astype(np.float32)
        if src.nodata is not None:
            data = np.where(data == src.nodata, np.nan, data)
    return data


def read_label(year):
    path = os.path.join(LABEL_DIR, f"label_{year}.tif")
    with rasterio.open(path) as src:
        return src.read(1, window=window())


def shared_rgb_stretch(stack_t1, stack_t2, low, high):
    out_t1 = np.empty_like(stack_t1)
    out_t2 = np.empty_like(stack_t2)
    for i in range(stack_t1.shape[0]):
        pooled = np.concatenate([stack_t1[i].ravel(), stack_t2[i].ravel()])
        finite = pooled[np.isfinite(pooled)]
        lo, hi = np.percentile(finite, [low, high])
        out_t1[i] = np.clip((stack_t1[i] - lo) / (hi - lo + 1e-9), 0.0, 1.0)
        out_t2[i] = np.clip((stack_t2[i] - lo) / (hi - lo + 1e-9), 0.0, 1.0)
        print(f"band={i + 1}_lo={lo:.6f}_hi={hi:.6f}")
    return np.transpose(out_t1, (1, 2, 0)), np.transpose(out_t2, (1, 2, 0))


def change_target(label_t1, label_t2):
    built1 = np.isin(label_t1, BUILT_CLASSES)
    built2 = np.isin(label_t2, BUILT_CLASSES)
    valid = (label_t1 != INVALID_CLASS) & (label_t2 != INVALID_CLASS)
    target = np.where(built2 & ~built1, 1.0, 0.0)
    return np.where(valid, target, np.nan)


def collect_panels():
    s2_t1 = read_bands(os.path.join(S2_DIR, f"S2_{YEAR_T1}_{LABEL_MONTH:02d}.tif"), S2_RGB_BANDS)
    s2_t2 = read_bands(os.path.join(S2_DIR, f"S2_{YEAR_T2}_{LABEL_MONTH:02d}.tif"), S2_RGB_BANDS)
    s1_t1 = read_bands(os.path.join(S1_DIR, f"S1_stacked_{YEAR_T1}_{LABEL_MONTH:02d}.tif"), [S1_VV_ASC_BAND])[0]
    s1_t2 = read_bands(os.path.join(S1_DIR, f"S1_stacked_{YEAR_T2}_{LABEL_MONTH:02d}.tif"), [S1_VV_ASC_BAND])[0]
    label_t1 = read_label(YEAR_T1)
    label_t2 = read_label(YEAR_T2)
    low, high = S2_PERCENTILES
    rgb_t1, rgb_t2 = shared_rgb_stretch(s2_t1, s2_t2, low, high)
    return {
        "s1_t1": s1_t1,
        "s1_t2": s1_t2,
        "s2_t1": rgb_t1,
        "s2_t2": rgb_t2,
        "change": change_target(label_t1, label_t2),
    }


def render(panels):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes[0, 0].imshow(panels["s1_t1"], cmap="gray", vmin=S1_VMIN, vmax=S1_VMAX)
    axes[0, 0].set_title(f"Sentinel-1 VV, December {YEAR_T1}")
    axes[1, 0].imshow(panels["s1_t2"], cmap="gray", vmin=S1_VMIN, vmax=S1_VMAX)
    axes[1, 0].set_title(f"Sentinel-1 VV, December {YEAR_T2}")
    axes[0, 1].imshow(panels["s2_t1"])
    axes[0, 1].set_title(f"Sentinel-2 true colour, December {YEAR_T1}")
    axes[1, 1].imshow(panels["s2_t2"])
    axes[1, 1].set_title(f"Sentinel-2 true colour, December {YEAR_T2}")
    axes[0, 2].imshow(panels["change"], cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 2].set_title("New built-up target")
    axes[1, 2].axis("off")
    for ax in axes.ravel():
        if ax.has_data():
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{PATCH_ID}, 128 x 128 px at 10 m, 1.28 km x 1.28 km")
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    print(f"written={OUT_PATH}")


def main():
    panels = collect_panels()
    changed = np.nansum(panels["change"])
    print(f"patch={PATCH_ID}_change_pixels={int(changed)}_of={SIZE * SIZE}")
    render(panels)


if __name__ == "__main__":
    main()