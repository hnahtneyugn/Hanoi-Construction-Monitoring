import argparse
import itertools
import os
import numpy as np
import pandas as pd
import rasterio

from rasterio.windows import Window

DEFAULT_LABEL_DIR = "../../data/final_labels"
DEFAULT_OUT_DIR = "../../data/phase3"

YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
CLEAN_YEARS = [2019, 2021, 2022, 2023]

BUILT_CLASSES = (1, 2)
INVALID_CLASS = 0
N_CLASSES = 7
PIXEL_AREA_KM2 = 1.0e-4
STRIPE_ROWS = 512


def label_path(label_dir: str, year: int):
    return os.path.join(label_dir, f"label_{year}.tif")


def read_stripe(src, window):
    label = src.read(1, window=window)
    return label, np.isin(label, BUILT_CLASSES), label != INVALID_CLASS


def pair_accumulators():
    return {pair: {"construction": 0, "demolition": 0, "jointly_valid": 0,
                   "built_y1": 0, "built_y2": 0}
            for pair in itertools.combinations(YEARS, 2)}


def accumulate_pairs(pairs: dict, built: dict, valid: dict):
    for (y1, y2), acc in pairs.items():
        jointly_valid = valid[y1] & valid[y2]
        b1 = built[y1] & jointly_valid
        b2 = built[y2] & jointly_valid

        acc["construction"] += int((~b1 & b2 & jointly_valid).sum())
        acc["demolition"] += int((b1 & ~b2 & jointly_valid).sum())
        acc["jointly_valid"] += int(jointly_valid.sum())
        acc["built_y1"] += int(b1.sum())
        acc["built_y2"] += int(b2.sum())


def count_changes(built: dict, valid: dict, shape):
    all_valid = np.ones(shape, dtype=bool)
    for year in CLEAN_YEARS:
        all_valid &= valid[year]

    n_changes = np.zeros(shape, dtype=np.uint8)
    for a, b in zip(CLEAN_YEARS, CLEAN_YEARS[1:]):
        n_changes += (built[a] != built[b]).astype(np.uint8)

    return np.where(all_valid, n_changes, 0), all_valid


def analyse(label_dir: str, out_dir: str):
    sources = {year: rasterio.open(label_path(label_dir, year)) for year in YEARS}
    reference = sources[YEARS[0]]
    height, width = reference.height, reference.width
    profile = reference.profile.copy()
    profile.update(count=1, dtype="uint8", nodata=255)

    pairs = pair_accumulators()
    n_transitions = len(CLEAN_YEARS) - 1
    change_hist = np.zeros(n_transitions + 1, dtype=np.int64)
    class_counts = {year: np.zeros(N_CLASSES, dtype=np.int64) for year in YEARS}

    os.makedirs(out_dir, exist_ok=True)
    flicker_path = os.path.join(out_dir, "flicker_map.tif")

    with rasterio.open(flicker_path, "w", **profile) as dst:
        for row_off in range(0, height, STRIPE_ROWS):
            rows = min(STRIPE_ROWS, height - row_off)
            window = Window(0, row_off, width, rows)
            built, valid = {}, {}

            for year in YEARS:
                label, built[year], valid[year] = read_stripe(sources[year], window)
                class_counts[year] += np.bincount(label.ravel(), minlength=N_CLASSES)[:N_CLASSES]

            accumulate_pairs(pairs, built, valid)
            n_changes, all_valid = count_changes(built, valid, (rows, width))

            change_hist += np.bincount(n_changes[all_valid].ravel(),
                                       minlength=n_transitions + 1)[:n_transitions + 1]

            dst.write(np.where(all_valid, n_changes, 255).astype(np.uint8), 1, window=window)

    for src in sources.values():
        src.close()

    return pairs, change_hist, class_counts, flicker_path


def write_transitions(pairs: dict, out_dir: str):
    rows = []

    for (y1, y2), acc in sorted(pairs.items()):
        construction = acc["construction"]
        demolition = acc["demolition"]
        delta_transitions = construction - demolition
        delta_counts = acc["built_y2"] - acc["built_y1"]

        rows.append({
            "year_1": y1,
            "year_2": y2,
            "gap": y2 - y1,
            "construction_px": construction,
            "demolition_px": demolition,
            "construction_km2": construction * PIXEL_AREA_KM2,
            "demolition_km2": demolition * PIXEL_AREA_KM2,
            "R": demolition / construction if construction else float("nan"),
            "jointly_valid_px": acc["jointly_valid"],
            "built_y1": acc["built_y1"],
            "built_y2": acc["built_y2"],
            "delta_transitions": delta_transitions,
            "delta_counts": delta_counts,
            "correctness_ok": delta_transitions == delta_counts,
        })

    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, "label_transitions.csv")
    df.to_csv(path, index=False)
    print(f"Wrote {path} ({len(df)} rows)")

    for r in df[df.gap == 1].itertuples(index=False):
        print(f"Consecutive {r.year_1} to {r.year_2}: construction {r.construction_km2:.1f} km2, "
              f"demolition {r.demolition_km2:.1f} km2, R {r.R:.3f}")

    failed = df[~df.correctness_ok]
    print(f"Correctness check: {len(df)} pairs, {len(failed)} failed")

    for r in failed.itertuples(index=False):
        print(f"Failed {r.year_1} to {r.year_2}: transitions {r.delta_transitions}, counts {r.delta_counts}")


def write_toggle(change_hist, out_dir: str):
    total = int(change_hist.sum())
    ever = int(change_hist[1:].sum())
    multi = int(change_hist[2:].sum())
    always = int(change_hist[-1])

    df = pd.DataFrame([{"n_changes": i, "pixels": int(change_hist[i]),
                        "km2": int(change_hist[i]) * PIXEL_AREA_KM2}
                       for i in range(change_hist.size)])
    path = os.path.join(out_dir, "toggle_stats.csv")
    df.to_csv(path, index=False)

    print(f"Wrote {path}")
    print(f"Toggle years {CLEAN_YEARS}, all valid {total:,} px")
    print(f"Ever changed {ever:,}, changed more than once {multi:,}, M {multi / ever if ever else float('nan'):.4f}")
    print(f"Toggled on every transition: {always:,} px = {always * PIXEL_AREA_KM2:.1f} km2")


def write_class_counts(class_counts: dict, out_dir: str):
    rows = []

    for year, counts in class_counts.items():
        roi = int(counts[1:].sum())
        for cls in range(N_CLASSES):
            rows.append({"year": year, "class": cls, "pixels": int(counts[cls]),
                         "share_of_roi": int(counts[cls]) / roi if cls else float("nan")})

    path = os.path.join(out_dir, "class_prevalence.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {path}")

    for year in YEARS:
        counts = class_counts[year]
        print(f"{year}: roi {int(counts[1:].sum()):,} px, c1 {counts[1]:,}, c2 {counts[2]:,}, "
              f"c3 {counts[3]:,}, c4 {counts[4]:,}, c5 {counts[5]:,}, c6 {counts[6]:,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-dir", default=DEFAULT_LABEL_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    print(f"label_dir={args.label_dir} out_dir={args.out_dir}")
    pairs, change_hist, class_counts, flicker_path = analyse(args.label_dir, args.out_dir)

    write_class_counts(class_counts, args.out_dir)
    write_transitions(pairs, args.out_dir)
    write_toggle(change_hist, args.out_dir)

    print(f"Wrote {flicker_path}")


if __name__ == "__main__":
    main()