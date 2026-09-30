import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
CONSTRUCTION_YEARS = [2018, 2019, 2020, 2021]

OB_DIR = "../../data/open_buildings_classified"
S2_DIR = "../../data/sentinel2_processed"
S1_DIR = "../../data/sentinel1_stacked"
ROADS_PATH = "../../data/openstreetmap/road_class_labels.tif"
USABLE_MASK_PATH = "../../data/phase3/usable_mask.tif"
OUT_CSV = "../../hanoi_assets/sar_calibration_derived.csv"

VEG_THRESH = 0.5
WATER_THRESH = 0.1
CURRENT_THRESH = -6.0

TRAIN_CODE = 1
MIN_SPACING_PX = 15
MAX_PER_CLASS_PER_YEAR = 20000
STRIPE_ROWS = 512
SEED = 20260924

CLASSES = ("agri", "construction")


def ob_path(year: int):
    return os.path.join(OB_DIR, f"open_buildings_{year}_classified.tif")


def s2_path(year: int):
    return os.path.join(S2_DIR, f"S2_{year}_12_indices.tif")


def s1_path(year: int):
    return os.path.join(S1_DIR, f"S1_stacked_{year}_12.tif")


def linear_mean_db(asc, desc):
    stack = np.stack([np.power(10.0, asc / 10.0), np.power(10.0, desc / 10.0)])

    with np.errstate(invalid="ignore"):
        mean_linear = np.nanmean(stack, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(mean_linear)


def candidate_bare_mask(building, road, ndvi, mndwi):
    return (building == 0) & (road != 1) & (mndwi <= WATER_THRESH) & (ndvi <= VEG_THRESH)


def thin_indices(rows, cols, seen_cells: set, rng, max_keep: int):
    if rows.size == 0:
        return np.empty(0, dtype=np.int64)

    keep = []

    # One sample per MIN_SPACING_PX cell, so nearby pixels do not count as
    # independent observations.
    for i in rng.permutation(rows.size):
        cell = (int(rows[i]) // MIN_SPACING_PX, int(cols[i]) // MIN_SPACING_PX)

        if cell in seen_cells:
            continue

        seen_cells.add(cell)
        keep.append(i)

        if len(keep) >= max_keep:
            break

    return np.array(keep, dtype=np.int64)


def stripe_targets(year: int, ob: dict, road, ndvi, mndwi, vv, train, never_built):
    base = candidate_bare_mask(ob[year], road, ndvi, mndwi) & train & np.isfinite(vv)
    targets = {"agri": base & never_built}

    if year in CONSTRUCTION_YEARS:
        # Built by the next December and still built the December after, so
        # single-year label flicker does not enter the construction class.
        appears = (ob[year] == 0) & (ob[year + 1] > 0) & (ob[year + 2] > 0)
        targets["construction"] = base & appears

    return targets


def collect_samples():
    rng = np.random.default_rng(SEED)
    ob_src = {y: rasterio.open(ob_path(y)) for y in YEARS}
    s2_src = {y: rasterio.open(s2_path(y)) for y in YEARS}
    s1_src = {y: rasterio.open(s1_path(y)) for y in YEARS}
    roads_src = rasterio.open(ROADS_PATH)
    mask_src = rasterio.open(USABLE_MASK_PATH)

    height, width = mask_src.height, mask_src.width
    records = []
    seen_cells = {label: set() for label in CLASSES}
    kept = {(y, label): 0 for y in YEARS for label in CLASSES}

    for row_off in range(0, height, STRIPE_ROWS):
        window = Window(0, row_off, width, min(STRIPE_ROWS, height - row_off))
        train = mask_src.read(1, window=window) == TRAIN_CODE

        if not train.any():
            continue

        road = roads_src.read(1, window=window)
        ob = {y: ob_src[y].read(1, window=window) for y in YEARS}

        never_built = np.ones_like(train)
        for y in YEARS:
            never_built &= ob[y] == 0

        for year in YEARS:
            ndvi = s2_src[year].read(1, window=window)
            mndwi = s2_src[year].read(2, window=window)
            vv = linear_mean_db(s1_src[year].read(1, window=window),
                                s1_src[year].read(3, window=window))

            for label, mask in stripe_targets(year, ob, road, ndvi, mndwi, vv, train, never_built).items():
                budget = MAX_PER_CLASS_PER_YEAR - kept[(year, label)]

                if budget <= 0 or not mask.any():
                    continue

                r_local, c_local = np.nonzero(mask)
                r_global = r_local + row_off
                idx = thin_indices(r_global, c_local, seen_cells[label], rng, budget)

                if idx.size == 0:
                    continue

                kept[(year, label)] += idx.size
                records.extend({
                    "year": year,
                    "row": int(r_global[i]),
                    "col": int(c_local[i]),
                    "label": label,
                    "vv_linmean": float(vv[r_local[i], c_local[i]]),
                } for i in idx)

    for src in list(ob_src.values()) + list(s2_src.values()) + list(s1_src.values()):
        src.close()
    roads_src.close()
    mask_src.close()

    return pd.DataFrame(records)


def auc_score(scores, positive):
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)

    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())

    if n_pos == 0 or n_neg == 0:
        return float("nan")

    return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def evaluate(scores, positive, threshold: float):
    predicted = scores >= threshold
    recall_construction = (predicted & positive).sum() / positive.sum()
    recall_agri = (~predicted & ~positive).sum() / (~positive).sum()
    return recall_construction, recall_agri, (recall_construction + recall_agri) / 2.0


def best_threshold(scores, positive, n_points=2000):
    grid = np.linspace(np.percentile(scores, 0.1), np.percentile(scores, 99.9), n_points)
    scored = [(t, *evaluate(scores, positive, t)) for t in grid]
    return max(scored, key=lambda row: row[3])


def report(df: pd.DataFrame):
    for (year, label), n in df.groupby(["year", "label"]).size().items():
        print(f"Samples {year} {label}: {n:,}")

    for label, r in df.groupby("label")["vv_linmean"].agg(["count", "mean", "std"]).iterrows():
        print(f"Class {label}: n={int(r['count']):,} mean={r['mean']:.3f} dB sd={r['std']:.3f}")

    scores = df["vv_linmean"].values
    positive = (df["label"] == "construction").values

    print(f"AUC: {auc_score(scores, positive):.4f}")

    construction, agri, balanced = evaluate(scores, positive, CURRENT_THRESH)
    print(f"Current threshold {CURRENT_THRESH:.2f}: recall construction {construction:.3f}, "
          f"recall agri {agri:.3f}, balanced accuracy {balanced:.3f}")

    threshold, construction, agri, balanced = best_threshold(scores, positive)
    print(f"Optimal threshold {threshold:.3f}: recall construction {construction:.3f}, "
          f"recall agri {agri:.3f}, balanced accuracy {balanced:.3f}")


def main():
    df = collect_samples()

    if df.empty:
        raise SystemExit("No samples collected, check paths and mask codes")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} ({len(df):,} rows)")

    report(df)


if __name__ == "__main__":
    main()
