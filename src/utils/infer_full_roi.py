"""
Full ROI sliding window inference.

Centre crop tiling rather than accumulation. Each output pixel is written once,
from a window that gave it at least `margin` pixels of context on every side,
so there are no seams and memory stays flat. Seams matter because the cluster
size distribution in construction_clusters.py is the statistic most sensitive
to them: a seam through a cluster either splits one component into two or welds
two into one.

Output uses the label convention, class values 1 to 6 with 0 for invalid, and
is named label_YYYY.tif for a single December so that check_label_stability.py
and construction_clusters.py can be pointed at the prediction directory with no
code change. A multi month run writes pred_YYYY_MM.tif instead.

Normalisation comes from the existing norm_stats.json through PatchIndex. Do not
regenerate those statistics: inference must use exactly what the model trained
with or the years are not comparable, and nothing would error.
"""

import argparse
import numpy as np
import rasterio
import torch

from pathlib import Path
from rasterio.windows import Window

from src.models import build_model
from src.training.config import load_config, resolve_paths
from src.training.dataset import PatchIndex, finalise_stack
from src.training.train import primary_semantic_head

VALIDITY_GROUPS = {"s1": [(0, 1), (2, 3)], "s2": [(0, 1, 2, 3)]}
INVALID_CLASS = 0
N_CLASSES = 6


def modality_path(cfg, modality, year, month):
    key = "s1_dir" if modality == "s1" else "s2_dir"
    name = cfg["filenames"][modality].format(year=year, month=month)
    return cfg["paths"][key] / name


def read_window(src, window):
    arr = src.read(window=window, boundless=True, fill_value=np.nan).astype(np.float32)
    if src.nodata is not None:
        arr = np.where(arr == src.nodata, np.nan, arr)
    return arr


def build_tensor(src, index, modality, cfg, window, device):
    arr = read_window(src, window)
    stack = finalise_stack(
        arr, cfg["data"][f"{modality}_bands"], index.band_stats[modality],
        VALIDITY_GROUPS[modality],
    )
    return torch.from_numpy(stack).unsqueeze(0).to(device)


def tile_plan(size, patch, margin):
    core = patch - 2 * margin
    for start in range(0, size, core):
        core_size = min(core, size - start)
        win_start = min(max(start - margin, 0), max(size - patch, 0))
        yield start, core_size, win_start


def open_sources(cfg, year, month):
    sources = {}
    missing = []
    for modality in cfg["model"]["modalities"]:
        path = modality_path(cfg, modality, year, month)
        if not path.exists():
            missing.append(str(path))
            continue
        sources[modality] = rasterio.open(path)
    if missing:
        for src in sources.values():
            src.close()
        return None, missing
    return sources, []


@torch.no_grad()
def infer_month(model, sources, index, cfg, device, patch, margin, head, mask_invalid):
    height, width = next(iter(sources.values())).shape
    out = np.zeros((height, width), dtype=np.uint8)
    rows = list(tile_plan(height, patch, margin))
    cols = list(tile_plan(width, patch, margin))
    for r_i, (row, core_h, win_row) in enumerate(rows):
        for col, core_w, win_col in cols:
            window = Window(win_col, win_row, patch, patch)
            inputs = {}
            valid = None
            for modality, src in sources.items():
                tensor = build_tensor(src, index, modality, cfg, window, device)
                inputs[f"{modality}_t1"] = tensor
                inputs[f"{modality}_t2"] = tensor
                if modality == "s2":
                    valid = tensor[0, -1].cpu().numpy() > 0
            pred = model(inputs)[f"sem_{head}_t1"].argmax(dim=1)[0].cpu().numpy()
            pred = pred.astype(np.uint8) + 1
            if mask_invalid and valid is not None:
                pred = np.where(valid, pred, INVALID_CLASS).astype(np.uint8)
            top = row - win_row
            left = col - win_col
            out[row:row + core_h, col:col + core_w] = pred[
                top:top + core_h, left:left + core_w
            ]
        print(f"rowband={r_i + 1}of{len(rows)}")
    return out


def write_raster(path, array, profile):
    profile = profile.copy()
    profile.update(count=1, dtype="uint8", nodata=INVALID_CLASS, compress="lzw")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
        dst.set_band_description(1, "PredictedClass")


def report_counts(tag, array):
    counts = np.bincount(array.ravel(), minlength=N_CLASSES + 1)[:N_CLASSES + 1]
    print(
        f"{tag}_invalid={counts[0]}_c1={counts[1]}_c2={counts[2]}"
        f"_c3={counts[3]}_c4={counts[4]}_c5={counts[5]}_c6={counts[6]}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--months", type=int, nargs="+", default=None)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep-invalid", action="store_true")
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    patch = cfg["data"]["patch_size"]
    label_month = cfg["data"]["label_month"]
    months = args.months if args.months else [label_month]
    annual = len(months) == 1 and months[0] == label_month
    margin = (patch - args.stride) // 2
    if margin < 0:
        raise ValueError(f"stride_exceeds_patch_stride={args.stride}_patch={patch}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device}_patch={patch}_stride={args.stride}_margin={margin}"
        f"_months={months}_annual_naming={annual}"
    )

    index = PatchIndex(cfg)
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    head = primary_semantic_head(cfg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    skipped = []

    for year in args.years:
        for month in months:
            sources, missing = open_sources(cfg, year, month)
            if sources is None:
                if annual:
                    raise FileNotFoundError(f"missing_raster={missing}")
                print(f"skip={year}-{month:02d}_missing={missing}")
                skipped.append((year, month))
                continue
            profile = next(iter(sources.values())).profile
            array = infer_month(
                model, sources, index, cfg, device,
                patch, margin, head, not args.keep_invalid,
            )
            for src in sources.values():
                src.close()
            name = f"label_{year}.tif" if annual else f"pred_{year}_{month:02d}.tif"
            target = out_dir / name
            write_raster(target, array, profile)
            print(f"written={target}")
            report_counts(f"{year}-{month:02d}", array)

    if skipped:
        print(f"skipped_months={len(skipped)}_list={skipped}")
    print(f"done_out={out_dir}")


if __name__ == "__main__":
    main()
