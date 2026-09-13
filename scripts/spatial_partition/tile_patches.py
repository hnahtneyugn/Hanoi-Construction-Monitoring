import os
from collections import defaultdict
import numpy as np
import rasterio

OUT_DIR = "../../data/phase3"
BLOCK_SPLITS_CSV = os.path.join(OUT_DIR, "block_splits.csv")
USABLE_MASK_TIF = os.path.join(OUT_DIR, "usable_mask.tif")

S2_PATTERN = "../../data/sentinel2_processed/S2_{y}_{m:02d}_indices.tif"
S1_PATTERN = "../../data/sentinel1_fused/S1_fused_{y}_{m:02d}.tif"
LABEL_PATTERN = "../../data/final_labels/label_{y}.tif"

PATCH_SIZE = 128
TRAIN_STRIDE = 64
EVAL_STRIDE = 128

YEARS = list(range(2018, 2024))
MONTHS = list(range(1, 13))
SUPERVISED_YEARS = list(range(2018, 2024))
LABEL_MONTH = 12

S2_VALIDITY_BAND = 1
S1_VALIDITY_BAND = 1
LABEL_BAND = 1
BUILT_CLASSES = (1, 2, 3)
HIGHRISE_CLASS = 2
NODATA = 0

MAX_INVALID_FRAC = 0.30

SPLITS = ("train", "val", "test")
SPLIT_CODE = {"train": 1, "val": 2, "test": 3}
AREA = PATCH_SIZE * PATCH_SIZE


def read_blocks(path):
    rows, header = [], None
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split(",")
            if header is None:
                header = parts
                continue
            if parts and parts[0]:
                rows.append(dict(zip(header, parts)))
    for r in rows:
        for k in ("block_id", "row_off", "col_off", "height", "width"):
            r[k] = int(r[k])
    return rows


def integral_image(mask):
    out = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    np.cumsum(mask, axis=0, dtype=np.int64, out=out[1:, 1:])
    np.cumsum(out[1:, 1:], axis=1, out=out[1:, 1:])
    return out


def window_sums(integral, rows, cols):
    s = PATCH_SIZE
    return (integral[rows + s, cols + s] - integral[rows, cols + s]
            - integral[rows + s, cols] + integral[rows, cols])


def candidate_positions(blocks, usable):
    rows, cols, bids, splits = [], [], [], []
    for b in blocks:
        if b["split"] not in SPLITS:
            continue
        code = SPLIT_CODE[b["split"]]
        r0, c0, h, w = b["row_off"], b["col_off"], b["height"], b["width"]
        sub = usable[r0:r0 + h, c0:c0 + w] == code
        if not sub.any():
            continue
        rr = np.where(sub.any(axis=1))[0]
        cc = np.where(sub.any(axis=0))[0]
        stride = TRAIN_STRIDE if b["split"] == "train" else EVAL_STRIDE
        for r in range(rr[0], rr[-1] + 2 - PATCH_SIZE, stride):
            for c in range(cc[0], cc[-1] + 2 - PATCH_SIZE, stride):
                rows.append(r0 + r)
                cols.append(c0 + c)
                bids.append(b["block_id"])
                splits.append(b["split"])
    return np.array(rows), np.array(cols), np.array(bids), np.array(splits)


def filter_contained(usable, rows, cols, bids, splits):
    keep = np.zeros(len(rows), dtype=bool)
    for sp in SPLITS:
        sel = splits == sp
        if not sel.any():
            continue
        integral = integral_image(usable == SPLIT_CODE[sp])
        keep[sel] = window_sums(integral, rows[sel], cols[sel]) == AREA
    dropped = int((~keep).sum())
    print(f"Containment check: {int(keep.sum()):,} kept, {dropped:,} rejected for crossing a boundary or buffer")
    return rows[keep], cols[keep], bids[keep], splits[keep]


def resolve_months(pattern):
    found, missing = {}, []
    for y in YEARS:
        for m in MONTHS:
            path = pattern.format(y=y, m=m)
            if os.path.exists(path):
                found[(y, m)] = path
            else:
                missing.append((y, m))
    return found, missing


def invalid_fractions(path, band, rows, cols, is_label=False):
    with rasterio.open(path) as src:
        arr = src.read(band)
    bad = (arr == NODATA) if is_label else np.isnan(arr)
    return window_sums(integral_image(bad), rows, cols) / AREA


def class_fractions(path, rows, cols):
    with rasterio.open(path) as src:
        lab = src.read(LABEL_BAND)
    invalid = window_sums(integral_image(lab == NODATA), rows, cols) / AREA
    built = window_sums(integral_image(np.isin(lab, BUILT_CLASSES)), rows, cols) / AREA
    high = window_sums(integral_image(lab == HIGHRISE_CLASS), rows, cols) / AREA
    return invalid, built, high


def percentiles(name, values):
    v = np.asarray(values)
    if v.size == 0:
        print(f"{name}: no data")
        return
    qs = [0, 10, 25, 50, 75, 90, 95, 99, 100]
    line = " ".join(f"p{q}={np.percentile(v, q):.3f}" for q in qs)
    print(f"{name} n={v.size:,} {line}")


def report_positions(rows, bids, splits):
    print(f"Patch positions: {len(rows):,}")
    for sp in SPLITS:
        sel = splits == sp
        nb = len(set(bids[sel].tolist()))
        print(f"{sp}: {int(sel.sum()):,} positions across {nb} blocks")


def report_empty_blocks(blocks, bids, splits):
    used = set(bids.tolist())
    for sp in SPLITS:
        assigned = [b["block_id"] for b in blocks if b["split"] == sp]
        empty = [b for b in assigned if b not in used]
        print(f"{sp}: {len(empty)} of {len(assigned)} blocks yielded no patch")


def write_csv(path, header, rows):
    with open(path, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print(f"Wrote {path} ({len(rows):,} rows)")


def main():
    for p in (BLOCK_SPLITS_CSV, USABLE_MASK_TIF):
        if not os.path.exists(p):
            raise SystemExit(f"Missing {p}, run Tasks 3.1 and 3.2 first")

    blocks = read_blocks(BLOCK_SPLITS_CSV)
    with rasterio.open(USABLE_MASK_TIF) as src:
        usable = src.read(1)
        px_m = abs(src.transform[0])

    print(f"Patch: {PATCH_SIZE} px = {PATCH_SIZE * px_m / 1000:.2f} km")
    print(f"Stride: train {TRAIN_STRIDE}, eval {EVAL_STRIDE}")

    rows, cols, bids, splits = candidate_positions(blocks, usable)
    if len(rows) == 0:
        raise SystemExit("Zero candidate positions, block size is smaller than patch plus buffer")
    rows, cols, bids, splits = filter_contained(usable, rows, cols, bids, splits)
    report_positions(rows, bids, splits)
    report_empty_blocks(blocks, bids, splits)

    ids = [f"p_{r:06d}_{c:06d}" for r, c in zip(rows, cols)]
    write_csv(os.path.join(OUT_DIR, "patches.csv"),
              "patch_id,block_id,split,row_off,col_off,size",
              [(i, b, s, r, c, PATCH_SIZE) for i, b, s, r, c in zip(ids, bids, splits, rows, cols)])

    s2_found, s2_missing = resolve_months(S2_PATTERN)
    s1_found, s1_missing = resolve_months(S1_PATTERN)
    print(f"S2 months present: {len(s2_found)}/{len(YEARS) * 12}, missing {len(s2_missing)}")
    print(f"S1 months present: {len(s1_found)}/{len(YEARS) * 12}, missing {len(s1_missing)}")
    both = sorted(set(s2_found) & set(s1_found))
    s1_only = sorted(set(s1_found) - set(s2_found))
    print(f"Both modalities: {len(both)} months, of which December: {sum(1 for _, m in both if m == 12)}")
    print(f"S1 only (inference, no training signal): {len(s1_only)} months")

    validity, dist = [], defaultdict(list)
    for modality, found, band in (("S2", s2_found, S2_VALIDITY_BAND), ("S1", s1_found, S1_VALIDITY_BAND)):
        per_year = defaultdict(list)
        for (y, m), path in sorted(found.items()):
            frac = invalid_fractions(path, band, rows, cols)
            dist[modality].extend(frac.tolist())
            per_year[y].append((m, float(frac.mean()), int((frac <= MAX_INVALID_FRAC).sum())))
            validity.extend((i, y, m, modality, round(float(f), 5), int(f <= MAX_INVALID_FRAC))
                            for i, f in zip(ids, frac))
        for y in sorted(per_year):
            months = per_year[y]
            mean_inv = float(np.mean([x[1] for x in months]))
            mean_ok = float(np.mean([x[2] for x in months]))
            print(f"{modality} {y}: {len(months)} months, mean invalid {mean_inv:.3f}, mean usable {mean_ok:,.0f}/{len(rows):,}")
            for m, inv, ok in months:
                if ok < 0.5 * len(rows):
                    print(f"{modality} {y}-{m:02d}: only {ok:,} usable, mean invalid {inv:.3f}")

    percentiles("S2 invalid fraction", dist["S2"])
    percentiles("S1 invalid fraction", dist["S1"])
    print(f"MAX_INVALID_FRAC is currently {MAX_INVALID_FRAC}, a placeholder, calibrate it from the percentiles above")

    write_csv(os.path.join(OUT_DIR, "patch_month_validity.csv"),
              "patch_id,year,month,modality,invalid_frac,usable", validity)

    label_rows, label_dist = [], []
    for y in SUPERVISED_YEARS:
        path = LABEL_PATTERN.format(y=y)
        if not os.path.exists(path):
            print(f"{y}: missing {path}, not skipped silently, resolve this")
            continue
        inv, built, high = class_fractions(path, rows, cols)
        label_dist.extend(inv.tolist())
        n_ok = int((inv <= MAX_INVALID_FRAC).sum())
        n_high = int((high > 0).sum())
        print(f"Label {y}: usable {n_ok:,}/{len(rows):,}, mean invalid {inv.mean():.3f}, patches with class 2 {n_high:,}")
        label_rows.extend((i, y, LABEL_MONTH, round(float(a), 5), round(float(b), 5), round(float(c), 6), int(a <= MAX_INVALID_FRAC))
                          for i, a, b, c in zip(ids, inv, built, high))
    percentiles("Label invalid fraction", label_dist)

    write_csv(os.path.join(OUT_DIR, "patch_label_stats.csv"),
              "patch_id,year,month,invalid_frac,built_frac,class2_frac,usable", label_rows)

    print("QA: load patches.csv positions over usable_mask.tif and confirm no patch crosses a boundary")
    print("QA: read one patch window from an S2 tensor and the matching label, confirm they show the same ground")

    print("Done")

if __name__ == "__main__":
    main()
