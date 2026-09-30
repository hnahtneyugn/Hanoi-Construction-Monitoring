import argparse
import json
import numpy as np
import rasterio

from pathlib import Path
from rasterio.windows import Window

from src.training.config import load_config, resolve_paths
from src.training.dataset import PatchIndex, build_change_target

BAND_OF_ORBIT = {"asc": 1, "desc": 3}


def read_vv_stack(cfg, index, patch_id, orbit):
    row_off, col_off, size = index.window_of[patch_id]
    window = Window(col_off, row_off, size, size)
    frames = []
    for year in cfg["acf"]["years"]:
        for month in range(1, 13):
            path = cfg["paths"]["s1_dir"] / cfg["filenames"]["s1"].format(year=year, month=month)
            if not path.exists():
                continue
            with rasterio.open(path) as src:
                bands = [BAND_OF_ORBIT[o] for o in (["asc", "desc"] if orbit == "both" else [orbit])]
                data = src.read(bands, window=window).astype(np.float32)
            frame = np.nanmean(np.where(np.isfinite(data), data, np.nan), axis=0)
            frames.append(frame)
    if not frames:
        return None
    return np.stack(frames, axis=0)


def acf_statistic(stack, max_lag=None):
    valid = np.isfinite(stack)
    filled = np.where(valid, stack, np.nan)
    mean = np.nanmean(filled, axis=0)
    centred = np.where(valid, filled - mean, 0.0)
    denom = (centred**2).sum(axis=0)
    n = stack.shape[0]
    lags = range(1, n if max_lag is None else min(max_lag + 1, n))
    total = np.zeros(stack.shape[1:], dtype=np.float64)
    for k in lags:
        total += (centred[: n - k] * centred[k:]).sum(axis=0)
    return np.divide(total, denom, out=np.zeros_like(total), where=denom > 0)


def confusion(pred, target, ignore):
    keep = target != ignore
    pred, target = pred[keep], target[keep]
    tp = int(((pred == 1) & (target == 1)).sum())
    fp = int(((pred == 1) & (target == 0)).sum())
    fn = int(((pred == 0) & (target == 1)).sum())
    tn = int(((pred == 0) & (target == 0)).sum())
    return tp, fp, fn, tn


def matthews(tp, fp, fn, tn):
    numerator = tp * tn - fp * fn
    denominator = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return numerator / denominator if denominator > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--orbit", default="both", choices=["asc", "desc", "both"])
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    index = PatchIndex(cfg)
    ignore = cfg["data"]["label_ignore_index"]
    years = cfg["data"]["supervised_years"]
    month = cfg["data"]["label_month"]

    label_first = cfg["paths"]["label_dir"] / cfg["filenames"]["label"].format(year=years[0])
    label_last = cfg["paths"]["label_dir"] / cfg["filenames"]["label"].format(year=years[-1])

    scores, targets = [], []
    patch_ids = index.patch_ids(args.split)
    for patch_id in patch_ids:
        if not index.s1_ok(patch_id, years[-1], month):
            continue
        stack = read_vv_stack(cfg, index, patch_id, args.orbit)
        if stack is None or stack.shape[0] < 3:
            continue
        row_off, col_off, size = index.window_of[patch_id]
        window = Window(col_off, row_off, size, size)
        with rasterio.open(label_first) as src:
            first = src.read(1, window=window).astype(np.int64)
        with rasterio.open(label_last) as src:
            last = src.read(1, window=window).astype(np.int64)
        scores.append(acf_statistic(stack, cfg["acf"]["max_lag"]))
        targets.append(build_change_target(first, last, cfg))
    if not scores:
        raise ValueError(f"no_usable_patches_for_split={args.split}")

    scores = np.concatenate([s.ravel() for s in scores])
    targets = np.concatenate([t.ravel() for t in targets])
    threshold = np.percentile(scores[np.isfinite(scores)], args.percentile)
    pred = (scores >= threshold).astype(np.int64)

    tp, fp, fn, tn = confusion(pred, targets, ignore)
    mcc = matthews(tp, fp, fn, tn)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    results = {
        "orbit": args.orbit,
        "n_patches": len(patch_ids),
        "n_timesteps": int(stack.shape[0]),
        "percentile": args.percentile,
        "threshold": float(threshold),
        "mcc": float(mcc),
        "mcc_normalised": float((mcc + 1) / 2),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / max(precision + recall, 1e-9)),
        "iou": float(tp / max(tp + fp + fn, 1)),
    }
    print(json.dumps(results, indent=2))
    out_dir = Path(args.out) if args.out else cfg["paths"]["out_dir"] / f"acf_{args.orbit}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"metrics_{args.split}.json").write_text(json.dumps(results, indent=2))
    print(f"wrote={out_dir}")


if __name__ == "__main__":
    main()
