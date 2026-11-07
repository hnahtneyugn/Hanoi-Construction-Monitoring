import argparse
import os
import matplotlib
import numpy as np
import rasterio

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Patch

ROI_PX = 33543531
LOW_RISE = 1
HIGH_RISE = 2
INVALID_CLASS = 0
YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
MONTH = 12
BLOCK = 8
LOW_THRESHOLD = 0.5
PATTERN = "pred_{year}_{month:02d}.tif"
N_ROWS = 2
N_COLS = 4
COLOR_LOW = "#D9594D"
COLOR_HIGH = "#8C1A73"
COLOR_OTHER = "#F2F2F2"
COLOR_INVALID = "#FFFFFF"
FIGSIZE = (11.0, 6.2)
DPI = 220
OUT_NAME = "fig_5_7_december_grid.png"
TITLE_PREFIX = "December"


def raster_path(directory, pattern, year, month):
    return os.path.join(directory, pattern.format(year=year, month=month))


def read_classes(path):
    with rasterio.open(path) as src:
        return src.read(1)


def observed_fraction(path):
    if not os.path.exists(path):
        return None
    array = read_classes(path)
    return int(np.count_nonzero(array != INVALID_CLASS)) / ROI_PX


def block_view(mask, block):
    rows, cols = mask.shape
    rows_trim = rows - rows % block
    cols_trim = cols - cols % block
    view = mask[:rows_trim, :cols_trim]
    return view.reshape(rows_trim // block, block, cols_trim // block, block)


def block_any(mask, block):
    return block_view(mask, block).any(axis=(1, 3))


def block_fraction(mask, block):
    return block_view(mask, block).mean(axis=(1, 3))


def build_panel(array, block, low_threshold):
    valid = array != INVALID_CLASS
    low = block_fraction(array == LOW_RISE, block) >= low_threshold
    high = block_any(array == HIGH_RISE, block)
    seen = block_any(valid, block)
    rgb = np.zeros(low.shape + (3,), dtype=np.float32)
    rgb[...] = matplotlib.colors.to_rgb(COLOR_INVALID)
    rgb[seen] = matplotlib.colors.to_rgb(COLOR_OTHER)
    rgb[low] = matplotlib.colors.to_rgb(COLOR_LOW)
    rgb[high] = matplotlib.colors.to_rgb(COLOR_HIGH)
    coverage = int(valid.sum()) / ROI_PX
    return rgb, coverage


def draw(panels, out_path, has_optical, unlabelled, prefix):
    fig, axes = plt.subplots(N_ROWS, N_COLS, figsize=FIGSIZE, squeeze=False)
    for position, (year, rgb, drawn, optical) in enumerate(panels):
        ax = axes[position // N_COLS][position % N_COLS]
        ax.imshow(rgb, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("0.75")
            side.set_linewidth(0.7)
        label = f"{prefix} {year}".strip()
        if year in unlabelled:
            label = f"{label}, no reference labels"
        ax.set_title(label, fontsize=10)
        note = None
        if optical is not None:
            note = f"optical {optical * 100:.1f} percent"
        elif drawn < 0.999 or drawn > 1.001:
            note = f"classified {drawn * 100:.1f} percent of the ROI"
        if note:
            ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=7,
                    color="0.25", va="bottom", ha="left")
    for position in range(len(panels), N_ROWS * N_COLS):
        axes[position // N_COLS][position % N_COLS].axis("off")
    handles = [
        Patch(facecolor=COLOR_LOW, label="low-rise built-up"),
        Patch(facecolor=COLOR_HIGH, label="high-rise built-up"),
        Patch(facecolor=COLOR_OTHER, label="other valid classes"),
    ]
    if not has_optical:
        handles.append(Patch(facecolor=COLOR_INVALID, edgecolor="0.75",
                             label="no observation"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"wrote={out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--pattern", default=PATTERN)
    parser.add_argument("--years", type=int, nargs="+", default=YEARS)
    parser.add_argument("--month", type=int, default=MONTH)
    parser.add_argument("--block", type=int, default=BLOCK)
    parser.add_argument("--low-threshold", type=float, default=LOW_THRESHOLD)
    parser.add_argument("--observed-dir", default=None)
    parser.add_argument("--observed-pattern", default=PATTERN)
    parser.add_argument("--unlabelled-years", type=int, nargs="*", default=[])
    parser.add_argument("--title-prefix", default=TITLE_PREFIX)
    parser.add_argument("--out", default=OUT_NAME)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    panels = []
    any_observed = False
    for year in args.years:
        path = raster_path(args.pred_dir, args.pattern, year, args.month)
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing_raster={path}")
        array = read_classes(path)
        rgb, drawn = build_panel(array, args.block, args.low_threshold)
        observed = None
        if args.observed_dir:
            observed = observed_fraction(
                raster_path(args.observed_dir, args.observed_pattern, year, args.month)
            )
            any_observed = any_observed or observed is not None
        panels.append((year, rgb, drawn, observed))
        low_px = int(np.count_nonzero(array == LOW_RISE))
        high_px = int(np.count_nonzero(array == HIGH_RISE))
        shown = "na" if observed is None else f"{observed:.4f}"
        print(f"year={year}_classified={drawn:.4f}_observed={shown}"
              f"_low={low_px}_high={high_px}")
    draw(panels, os.path.join(args.out_dir, args.out), any_observed,
         set(args.unlabelled_years), args.title_prefix)


if __name__ == "__main__":
    main()