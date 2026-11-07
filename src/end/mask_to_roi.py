import argparse
import csv
import os
import numpy as np
import rasterio

from rasterio.windows import Window

INVALID_CLASS = 0
N_CLASSES = 6
CLASS_NAMES = ["low_rise", "high_rise", "road", "bare_or_fallow", "vegetation", "water"]
STRIPE_ROWS = 512
PATTERN = "pred_{year}_{month:02d}.tif"
MONTHS = list(range(1, 13))


def target_files(directory, pattern, years, months):
    found = []
    seen = set()
    for year in years:
        for month in months:
            name = pattern.format(year=year, month=month)
            path = os.path.join(directory, name)
            if path in seen:
                continue
            seen.add(path)
            if os.path.exists(path):
                found.append((year, month, name, path))
    return found


def check_grid(reference, target):
    if (reference.height, reference.width) != (target.height, target.width):
        raise ValueError(
            f"grid_mismatch_reference={reference.height}x{reference.width}"
            f"_target={target.height}x{target.width}"
        )
    if reference.transform != target.transform:
        raise ValueError("transform_mismatch_reference_and_target_do_not_align")


def mask_one(reference, in_path, out_path, stripe_rows):
    counts = np.zeros(N_CLASSES, dtype=np.int64)
    roi_px = 0
    dropped = 0
    with rasterio.open(in_path) as src:
        check_grid(reference, src)
        profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", nodata=INVALID_CLASS, compress="lzw")
        with rasterio.open(out_path, "w", **profile) as dst:
            for row0 in range(0, src.height, stripe_rows):
                rows = min(stripe_rows, src.height - row0)
                window = Window(0, row0, src.width, rows)
                array = src.read(1, window=window)
                keep = reference.read(1, window=window) != INVALID_CLASS
                dropped += int(np.count_nonzero((array != INVALID_CLASS) & ~keep))
                array = np.where(keep, array, INVALID_CLASS).astype(np.uint8)
                dst.write(array, 1, window=window)
                roi_px += int(np.count_nonzero(keep))
                for index in range(N_CLASSES):
                    counts[index] += int(np.count_nonzero(array == index + 1))
            dst.set_band_description(1, src.descriptions[0] or "PredictedClass")
    return counts, roi_px, dropped


def write_summary(rows, path):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["year", "month"] + CLASS_NAMES
                        + ["roi_px", "dropped_outside_roi", "built_px", "built_share"])
        writer.writerows(rows)
    print(f"wrote={path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--pattern", default=PATTERN)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--months", type=int, nargs="+", default=MONTHS)
    parser.add_argument("--stripe-rows", type=int, default=STRIPE_ROWS)
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    reference = rasterio.open(args.reference)
    print(f"reference={args.reference}_size={reference.height}x{reference.width}")

    targets = target_files(args.in_dir, args.pattern, args.years, args.months)
    if not targets:
        raise FileNotFoundError(
            f"no_rasters_in={args.in_dir}_pattern={args.pattern}"
        )
    print(f"rasters_found={len(targets)}")

    rows = []
    try:
        for year, month, name, in_path in targets:
            out_path = os.path.join(args.out_dir, name)
            counts, roi_px, dropped = mask_one(
                reference, in_path, out_path, args.stripe_rows
            )
            built = int(counts[0] + counts[1])
            share = built / roi_px if roi_px else 0.0
            print(f"year={year}_month={month:02d}_roi_px={roi_px}"
                  f"_dropped_outside_roi={dropped}_low={int(counts[0])}"
                  f"_high={int(counts[1])}_built_share={share:.6f}")
            rows.append([year, month] + [int(c) for c in counts]
                        + [roi_px, dropped, built, round(share, 6)])
    finally:
        reference.close()

    if args.summary_csv:
        write_summary(rows, args.summary_csv)
    print(f"done_masked={len(rows)}_out={args.out_dir}")


if __name__ == "__main__":
    main()
