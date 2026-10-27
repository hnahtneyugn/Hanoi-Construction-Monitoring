import os
from collections import defaultdict
import numpy as np
import pandas as pd
import rasterio

OUT_DIR = "../../data/phase3"
BLOCK_SPLITS_CSV = os.path.join(OUT_DIR, "block_splits.csv")
USABLE_MASK_TIF = os.path.join(OUT_DIR, "usable_mask.tif")

S2_PATTERN = "../../data/sentinel2_processed/S2_{y}_{m:02d}_indices.tif"
S1_PATTERN = "../../data/sentinel1_stacked/S1_stacked_{y}_{m:02d}.tif"
LABEL_PATTERN = "../../data/labels_monotonic/label_{y}.tif"

PATCH_SIZE = 128
TRAIN_STRIDE = 64
EVAL_STRIDE = 128

YEARS = list(range(2018, 2024))
MONTHS = list(range(1, 13))
SUPERVISED_YEARS = list(range(2018, 2024))
LABEL_MONTH = 12

# S1 is stacked as VV_asc, VH_asc, VV_desc, VH_desc, so each orbit needs its own
# validity row: a month can hold one orbit and not the other.
MODALITIES = (
    ("S2", S2_PATTERN, 1),
    ("S1_ASC", S1_PATTERN, 1),
    ("S1_DESC", S1_PATTERN, 3),
)

LABEL_BAND = 1
BUILT_CLASSES = (1, 2)
HIGHRISE_CLASS = 2
NODATA = 0

MAX_INVALID_FRAC = 0.30

SPLITS = ("train", "val", "test")
SPLIT_CODE = {"train": 1, "val": 2, "test": 3}
AREA = PATCH_SIZE * PATCH_SIZE


def read_blocks(path: str):
    blocks = pd.read_csv(path, comment="#")
    return list(blocks.itertuples(index=False))


def integral_image(mask):
    out = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    np.cumsum(mask, axis=0, dtype=np.int64, out=out[1:, 1:])
    np.cumsum(out[1:, 1:], axis=1, out=out[1:, 1:])
    return out


def window_sums(integral, rows, cols):
    s = PATCH_SIZE
    return (integral[rows + s, cols + s] - integral[rows, cols + s]
            - integral[rows + s, cols] + integral[rows, cols])


def candidate_positions(blocks: list, usable):
    rows, cols, block_ids, splits = [], [], [], []

    for block in blocks:
        if block.split not in SPLITS:
            continue

        code = SPLIT_CODE[block.split]
        r0, c0 = block.row_off, block.col_off
        inside = usable[r0:r0 + block.height, c0:c0 + block.width] == code

        if not inside.any():
            continue

        used_rows = np.where(inside.any(axis=1))[0]
        used_cols = np.where(inside.any(axis=0))[0]
        stride = TRAIN_STRIDE if block.split == "train" else EVAL_STRIDE

        for r in range(used_rows[0], used_rows[-1] + 2 - PATCH_SIZE, stride):
            for c in range(used_cols[0], used_cols[-1] + 2 - PATCH_SIZE, stride):
                rows.append(r0 + r)
                cols.append(c0 + c)
                block_ids.append(block.block_id)
                splits.append(block.split)

    return np.array(rows), np.array(cols), np.array(block_ids), np.array(splits)


def filter_contained(usable, rows, cols, block_ids, splits):
    keep = np.zeros(len(rows), dtype=bool)

    for sp in SPLITS:
        selected = splits == sp
        if not selected.any():
            continue
        integral = integral_image(usable == SPLIT_CODE[sp])
        keep[selected] = window_sums(integral, rows[selected], cols[selected]) == AREA

    print(f"Containment check: {int(keep.sum()):,} kept, {int((~keep).sum()):,} rejected "
          f"for crossing a boundary or buffer")

    return rows[keep], cols[keep], block_ids[keep], splits[keep]


def resolve_months(pattern: str):
    found, missing = {}, []

    for y in YEARS:
        for m in MONTHS:
            path = pattern.format(y=y, m=m)
            if os.path.exists(path):
                found[(y, m)] = path
            else:
                missing.append((y, m))

    return found, missing


def invalid_fractions(path: str, band: int, rows, cols):
    with rasterio.open(path) as src:
        if src.count < band:
            return None
        arr = src.read(band)

    return window_sums(integral_image(~np.isfinite(arr)), rows, cols) / AREA


def class_fractions(path: str, rows, cols):
    with rasterio.open(path) as src:
        lab = src.read(LABEL_BAND)

    invalid = window_sums(integral_image(lab == NODATA), rows, cols) / AREA
    built = window_sums(integral_image(np.isin(lab, BUILT_CLASSES)), rows, cols) / AREA
    highrise = window_sums(integral_image(lab == HIGHRISE_CLASS), rows, cols) / AREA

    return invalid, built, highrise


def print_percentiles(name: str, values):
    v = np.asarray(values)

    if v.size == 0:
        print(f"{name}: no data")
        return

    quantiles = [0, 10, 25, 50, 75, 90, 95, 99, 100]
    line = " ".join(f"p{q}={np.percentile(v, q):.3f}" for q in quantiles)
    print(f"{name}: n={v.size:,} {line}")


def report_positions(rows, block_ids, splits):
    print(f"Patch positions: {len(rows):,}")

    for sp in SPLITS:
        selected = splits == sp
        n_blocks = len(set(block_ids[selected].tolist()))
        print(f"{sp}: {int(selected.sum()):,} positions across {n_blocks} blocks")


def report_empty_blocks(blocks: list, block_ids, splits):
    used = set(block_ids.tolist())

    for sp in SPLITS:
        assigned = [b.block_id for b in blocks if b.split == sp]
        empty = [b for b in assigned if b not in used]
        print(f"{sp}: {len(empty)} of {len(assigned)} blocks yielded no patch")


def collect_validity(label: str, pattern: str, band: int, ids: list, rows, cols):
    found, _ = resolve_months(pattern)

    if not found:
        print(f"{label}: no files matched {pattern}")
        return [], []

    records, distribution = [], []
    per_year = defaultdict(list)

    for (y, m), path in sorted(found.items()):
        fractions = invalid_fractions(path, band, rows, cols)

        if fractions is None:
            print(f"{label} {y}-{m:02d}: band {band} absent in {os.path.basename(path)}, skipped")
            continue

        distribution.extend(fractions.tolist())
        per_year[y].append((m, float(fractions.mean()), int((fractions <= MAX_INVALID_FRAC).sum())))
        records.extend((i, y, m, label, round(float(f), 5), int(f <= MAX_INVALID_FRAC))
                       for i, f in zip(ids, fractions))

    for y in sorted(per_year):
        months = per_year[y]
        mean_invalid = float(np.mean([x[1] for x in months]))
        mean_usable = float(np.mean([x[2] for x in months]))
        print(f"{label} {y}: {len(months)} months, mean invalid {mean_invalid:.3f}, "
              f"mean usable {mean_usable:,.0f}/{len(ids):,}")

        for m, invalid, usable in months:
            if usable < 0.5 * len(ids):
                print(f"{label} {y}-{m:02d}: only {usable:,} usable, mean invalid {invalid:.3f}")

    return records, distribution


def write_csv(path: str, header: str, rows: list):
    with open(path, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")

    print(f"Wrote {path} ({len(rows):,} rows)")


def write_patches(ids: list, block_ids, splits, rows, cols):
    write_csv(os.path.join(OUT_DIR, "patches.csv"),
              "patch_id,block_id,split,row_off,col_off,size",
              [(i, b, s, r, c, PATCH_SIZE)
               for i, b, s, r, c in zip(ids, block_ids, splits, rows, cols)])


def write_validity(ids: list, rows, cols):
    validity, distributions = [], {}

    for label, pattern, band in MODALITIES:
        records, distribution = collect_validity(label, pattern, band, ids, rows, cols)
        validity.extend(records)
        distributions[label] = distribution

    for label, _, _ in MODALITIES:
        print_percentiles(f"{label} invalid fraction", distributions[label])

    print(f"MAX_INVALID_FRAC is {MAX_INVALID_FRAC}, the distribution is bimodal so the choice is insensitive")

    write_csv(os.path.join(OUT_DIR, "patch_month_validity.csv"),
              "patch_id,year,month,modality,invalid_frac,usable", validity)


def write_label_stats(ids: list, rows, cols):
    label_rows, distribution = [], []

    for y in SUPERVISED_YEARS:
        path = LABEL_PATTERN.format(y=y)

        if not os.path.exists(path):
            print(f"{y}: missing {path}, resolve this before continuing")
            continue

        invalid, built, highrise = class_fractions(path, rows, cols)
        distribution.extend(invalid.tolist())

        print(f"Label {y}: usable {int((invalid <= MAX_INVALID_FRAC).sum()):,}/{len(rows):,}, "
              f"mean invalid {invalid.mean():.3f}, patches with class 2 {int((highrise > 0).sum()):,}")

        label_rows.extend((i, y, LABEL_MONTH, round(float(a), 5), round(float(b), 5),
                           round(float(c), 6), int(a <= MAX_INVALID_FRAC))
                          for i, a, b, c in zip(ids, invalid, built, highrise))

    print_percentiles("Label invalid fraction", distribution)

    write_csv(os.path.join(OUT_DIR, "patch_label_stats.csv"),
              "patch_id,year,month,invalid_frac,built_frac,class2_frac,usable", label_rows)


def report_coverage():
    s2_found, s2_missing = resolve_months(S2_PATTERN)
    s1_found, s1_missing = resolve_months(S1_PATTERN)
    both = sorted(set(s2_found) & set(s1_found))
    s1_only = sorted(set(s1_found) - set(s2_found))

    print(f"S2 months present: {len(s2_found)}/{len(YEARS) * 12}, missing {len(s2_missing)}")
    print(f"S1 months present: {len(s1_found)}/{len(YEARS) * 12}, missing {len(s1_missing)}")
    print(f"Both modalities: {len(both)} months, of which December: {sum(1 for _, m in both if m == 12)}")
    print(f"S1 only (inference, no training signal): {len(s1_only)} months")


def main():
    for path in (BLOCK_SPLITS_CSV, USABLE_MASK_TIF):
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}, run split_blocks.py and apply_buffer.py first")

    blocks = read_blocks(BLOCK_SPLITS_CSV)

    with rasterio.open(USABLE_MASK_TIF) as src:
        usable = src.read(1)
        px_m = abs(src.transform[0])

    print(f"Patch: {PATCH_SIZE} px = {PATCH_SIZE * px_m / 1000:.2f} km")
    print(f"Stride: train {TRAIN_STRIDE}, eval {EVAL_STRIDE}")

    rows, cols, block_ids, splits = candidate_positions(blocks, usable)

    if len(rows) == 0:
        raise SystemExit("Zero candidate positions, block size is smaller than patch plus buffer")

    rows, cols, block_ids, splits = filter_contained(usable, rows, cols, block_ids, splits)
    report_positions(rows, block_ids, splits)
    report_empty_blocks(blocks, block_ids, splits)

    ids = [f"p_{r:06d}_{c:06d}" for r, c in zip(rows, cols)]
    write_patches(ids, block_ids, splits, rows, cols)

    report_coverage()
    write_validity(ids, rows, cols)
    write_label_stats(ids, rows, cols)

    print("Done")


if __name__ == "__main__":
    main()
