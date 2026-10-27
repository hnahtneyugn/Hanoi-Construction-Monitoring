"""
Sampling frame for independent validation points.

Draws points from test blocks only, stratified into predicted new construction
and predicted stable unbuilt, thinned to a minimum separation so that no two
points share the same autocorrelated neighbourhood. The change autocorrelation
range was measured at 115 m, so the default thinning is 150 m.

The protocol is blind: validation_points.csv carries no prediction, and
validation_answers.csv is the key. Digitise before opening the key. That
removes confirmation bias and is worth one sentence in the methodology.

Writes validation_points.csv and validation_answers.csv.
"""

import argparse
import os

import numpy as np
import pandas as pd
import rasterio

BUILT_CLASSES = (1, 2)
INVALID_CLASS = 0
MIN_SEPARATION_M = 150.0
PIXEL_SIZE_M = 10.0


def read_year(directory, year):
    with rasterio.open(os.path.join(directory, f"label_{year}.tif")) as src:
        return src.read(1), src.transform, src.crs


def test_block_mask(patches_csv, shape):
    df = pd.read_csv(patches_csv, dtype={"patch_id": str})
    mask = np.zeros(shape, dtype=bool)
    for r in df[df["split"] == "test"].itertuples():
        row, col, size = int(r.row_off), int(r.col_off), int(r.size)
        mask[row:row + size, col:col + size] = True
    return mask


def thin(rows, cols, min_cells, rng):
    order = rng.permutation(rows.size)
    taken_rows, taken_cols, seen = [], [], set()
    for i in order:
        cell = (rows[i] // min_cells, cols[i] // min_cells)
        if cell in seen:
            continue
        seen.add(cell)
        taken_rows.append(int(rows[i]))
        taken_cols.append(int(cols[i]))
    return np.asarray(taken_rows), np.asarray(taken_cols)


def draw(mask, n, min_cells, rng, label):
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        print(f"stratum={label}_available=0")
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    rows, cols = thin(rows, cols, min_cells, rng)
    take = min(n, rows.size)
    pick = rng.choice(rows.size, size=take, replace=False)
    print(f"stratum={label}_available={rows.size}_drawn={take}")
    return rows[pick], cols[pick]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--patches", required=True)
    parser.add_argument("--year-1", type=int, required=True)
    parser.add_argument("--year-2", type=int, required=True)
    parser.add_argument("--n-change", type=int, default=100)
    parser.add_argument("--n-stable", type=int, default=100)
    parser.add_argument("--min-separation", type=float, default=MIN_SEPARATION_M)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    min_cells = max(int(round(args.min_separation / PIXEL_SIZE_M)), 1)
    print(f"min_separation_m={args.min_separation}_cells={min_cells}_seed={args.seed}")

    prev, transform, crs = read_year(args.pred_dir, args.year_1)
    curr, _, _ = read_year(args.pred_dir, args.year_2)
    test_mask = test_block_mask(args.patches, prev.shape)

    valid = (prev != INVALID_CLASS) & (curr != INVALID_CLASS) & test_mask
    built_prev = np.isin(prev, BUILT_CLASSES)
    built_curr = np.isin(curr, BUILT_CLASSES)
    change_mask = ~built_prev & built_curr & valid
    stable_mask = ~built_prev & ~built_curr & valid

    cr, cc = draw(change_mask, args.n_change, min_cells, rng, "predicted_new_construction")
    sr, sc = draw(stable_mask, args.n_stable, min_cells, rng, "predicted_stable_unbuilt")

    rows = np.concatenate([cr, sr])
    cols = np.concatenate([cc, sc])
    truth = np.array(["new_construction"] * cr.size + ["stable_unbuilt"] * sr.size)
    order = rng.permutation(rows.size)
    rows, cols, truth = rows[order], cols[order], truth[order]

    xs, ys = [], []
    for row, col in zip(rows, cols):
        x, y = transform * (col + 0.5, row + 0.5)
        xs.append(float(x))
        ys.append(float(y))

    points = pd.DataFrame({
        "point_id": np.arange(1, rows.size + 1),
        "x": xs,
        "y": ys,
        "row": rows,
        "col": cols,
        "year_1": args.year_1,
        "year_2": args.year_2,
        "observed_new_construction": "",
        "confidence": "",
        "note": "",
    })
    answers = pd.DataFrame({
        "point_id": np.arange(1, rows.size + 1),
        "predicted_stratum": truth,
    })

    points_path = os.path.join(args.out_dir, "validation_points.csv")
    answers_path = os.path.join(args.out_dir, "validation_answers.csv")
    points.to_csv(points_path, index=False)
    answers.to_csv(answers_path, index=False)
    print(f"crs={crs}")
    print(f"wrote={points_path}_n={rows.size}")
    print(f"wrote={answers_path}")
    print("digitise_validation_points_before_opening_answers")


if __name__ == "__main__":
    main()
