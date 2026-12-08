import csv
import os
import numpy as np
import rasterio

PRED_DIR = "../../data/predictions_roi"
S2_DIR = "../../data/sentinel2_processed"
REFERENCE = "../../data/final_labels/label_2023.tif"
OUT_CSV = "../../data/phase5/coverage_correlation.csv"
PRED_PATTERN = "pred_{year}_{month:02d}.tif"
S2_PATTERN = "S2_{year}_{month:02d}_indices.tif"
YEARS = list(range(2018, 2026))
MONTHS = list(range(1, 13))
BUILT_CLASSES = (1, 2)
NDVI_BAND = 1
LOW_COVERAGE = 0.5
FULL_COVERAGE = 0.999
CHECK_MONTHS = ((2020, 12), (2024, 12))


def read_band(path, band=1):
    with rasterio.open(path) as src:
        return src.read(band)


def month_row(year, month, keep, n_keep):
    pred_path = os.path.join(PRED_DIR, PRED_PATTERN.format(year=year, month=month))
    s2_path = os.path.join(S2_DIR, S2_PATTERN.format(year=year, month=month))
    if not (os.path.exists(pred_path) and os.path.exists(s2_path)):
        return None
    pred = read_band(pred_path)[keep]
    ndvi = read_band(s2_path, NDVI_BAND)[keep]
    built = int(np.count_nonzero(np.isin(pred, BUILT_CLASSES)))
    optical = int(np.count_nonzero(np.isfinite(ndvi)))
    return {"year": year, "month": month, "built_px": built, "optical_px": optical,
            "built_share": built / n_keep, "coverage": optical / n_keep}


def collect_rows(keep):
    n_keep = int(keep.sum())
    print(f"footprint_px={n_keep}")
    rows = []
    for year in YEARS:
        for month in MONTHS:
            row = month_row(year, month, keep, n_keep)
            if row is not None:
                rows.append(row)
                print(f"{year}-{month:02d}_built_share={row['built_share']:.4f}_coverage={row['coverage']:.4f}")
    return rows


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote={path}")


def group_mean(share, mask, name):
    if not mask.any():
        print(f"{name}_months=0")
        return
    print(f"{name}_months={int(mask.sum())}_mean_built_share={share[mask].mean():.4f}")


def summarise(rows):
    share = np.array([r["built_share"] for r in rows])
    coverage = np.array([r["coverage"] for r in rows])
    print(f"months={len(rows)}")
    print(f"pearson_r={np.corrcoef(coverage, share)[0, 1]:.4f}")
    group_mean(share, coverage < LOW_COVERAGE, "below_half_coverage")
    group_mean(share, coverage >= FULL_COVERAGE, "full_coverage")
    for row in rows:
        if (row["year"], row["month"]) in CHECK_MONTHS:
            print(f"check_{row['year']}-{row['month']:02d}_coverage={row['coverage']:.4f}")


def main():
    keep = read_band(REFERENCE) != 0
    rows = collect_rows(keep)
    if not rows:
        raise SystemExit("no_months_found")
    write_csv(rows, OUT_CSV)
    summarise(rows)


if __name__ == "__main__":
    main()