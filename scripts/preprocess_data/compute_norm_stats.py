import json
import os
import re
import sys
import numpy as np
import rasterio

S1_DIR = "../../data/sentinel1_stacked"
S2_DIR = "../../data/sentinel2_processed"
PHASE3_DIR = "../../data/phase3"
OUT_PATH = "../../data/phase3/norm_stats.json"

S1_PATTERN = r"S1_stacked_(\d{4})_(\d{2})\.tif$"
S2_PATTERN = r"S2_(\d{4})_(\d{2})_indices\.tif$"

USABLE_MASK_PATH = os.path.join(PHASE3_DIR, "usable_mask.tif")
TRAIN_MASK_VALUE = 1
EXPECTED_TRAIN_PX = 23_556_980

S1_BAND_NAMES = ["VV_asc", "VH_asc", "VV_desc", "VH_desc"]
S2_BAND_NAMES = ["NDVI", "MNDWI", "NDBI", "ENDISI"]

STRIPE_ROWS = 512


def list_month_files(directory, pattern):
    """Return [(year, month, path)] sorted by date, for files matching the pattern."""
    if not os.path.isdir(directory):
        return []

    compiled = re.compile(pattern)
    found = []
    for name in os.listdir(directory):
        match = compiled.search(name)
        if match is None:
            continue
        year = int(match.group(1))
        month = int(match.group(2))
        found.append((year, month, os.path.join(directory, name)))

    found.sort(key=lambda item: (item[0], item[1]))
    return found


def load_train_mask():
    """Boolean mask of buffered training pixels, from the Task 3.2 usable mask."""
    with rasterio.open(USABLE_MASK_PATH) as src:
        mask_values = src.read(1)

    train_mask = mask_values == TRAIN_MASK_VALUE
    n_train = int(np.count_nonzero(train_mask))
    print(f"train mask pixels {n_train:,}")

    if n_train != EXPECTED_TRAIN_PX:
        print(f"expected {EXPECTED_TRAIN_PX:,} from Task 3.2")
        print(f"check TRAIN_MASK_VALUE ({TRAIN_MASK_VALUE}) against the encoding of {USABLE_MASK_PATH}")

    return train_mask


def stripe_windows(height, width, stripe_rows):
    windows = []
    for row_start in range(0, height, stripe_rows):
        row_count = min(stripe_rows, height - row_start)
        windows.append(rasterio.windows.Window(0, row_start, width, row_count))
    return windows


def accumulate_file(path, n_bands, train_mask):
    """Add one raster's contribution to the running count, sum and sum-of-squares."""
    counts = np.zeros(n_bands, dtype=np.int64)
    sums = np.zeros(n_bands, dtype=np.float64)
    sums_squared = np.zeros(n_bands, dtype=np.float64)

    with rasterio.open(path) as src:
        if src.count < n_bands:
            print(f"{os.path.basename(path)} has {src.count} bands, expected {n_bands}, skipped")
            return counts, sums, sums_squared

        for window in stripe_windows(src.height, src.width, STRIPE_ROWS):
            block = src.read(indexes=list(range(1, n_bands + 1)), window=window).astype(np.float64)
            mask_block = train_mask[
                window.row_off : window.row_off + window.height,
                window.col_off : window.col_off + window.width,
            ]

            for band_index in range(n_bands):
                values = block[band_index]
                usable = mask_block & np.isfinite(values)
                selected = values[usable]
                counts[band_index] = counts[band_index] + selected.size
                sums[band_index] = sums[band_index] + selected.sum()
                sums_squared[band_index] = sums_squared[band_index] + np.square(selected).sum()

    return counts, sums, sums_squared


def accumulate_modality(files, n_bands, train_mask):
    counts = np.zeros(n_bands, dtype=np.int64)
    sums = np.zeros(n_bands, dtype=np.float64)
    sums_squared = np.zeros(n_bands, dtype=np.float64)

    for year, month, path in files:
        file_counts, file_sums, file_sums_squared = accumulate_file(path, n_bands, train_mask)
        counts = counts + file_counts
        sums = sums + file_sums
        sums_squared = sums_squared + file_sums_squared
        print(f"{year}-{month:02d} {os.path.basename(path)} valid {file_counts[0]:,}")

    return counts, sums, sums_squared


def finalise_stats(counts, sums, sums_squared, band_names):
    stats = {}
    for band_index, name in enumerate(band_names):
        count = int(counts[band_index])
        if count == 0:
            print(f"band {name} has no valid training pixels")
            stats[name] = {"mean": None, "std": None, "valid_px": 0}
            continue

        mean = sums[band_index] / count
        variance = sums_squared[band_index] / count - mean * mean
        variance = max(variance, 0.0)
        std = float(np.sqrt(variance))

        if std == 0.0:
            print(f"band {name} has zero variance, normalisation would divide by zero")

        stats[name] = {"mean": float(mean), "std": std, "valid_px": count}
        print(f"band {name} mean {mean:.6f} std {std:.6f} valid {count:,}")

    return stats


def process_modality(label, directory, pattern, band_names, train_mask):
    files = list_month_files(directory, pattern)
    if not files:
        print(f"no {label} files matched in {directory}")
        print(f"check the directory and the pattern: {pattern}")
        return None

    print(f"{label} files matched {len(files)}")
    counts, sums, sums_squared = accumulate_modality(files, len(band_names), train_mask)
    stats = finalise_stats(counts, sums, sums_squared, band_names)

    return {"n_files": len(files), "bands": band_names, "stats": stats}


def main():
    if not os.path.exists(USABLE_MASK_PATH):
        print(f"missing {USABLE_MASK_PATH}")
        sys.exit(1)

    train_mask = load_train_mask()

    s1_result = process_modality("s1", S1_DIR, S1_PATTERN, S1_BAND_NAMES, train_mask)
    s2_result = process_modality("s2", S2_DIR, S2_PATTERN, S2_BAND_NAMES, train_mask)

    if s1_result is None and s2_result is None:
        print("nothing computed, no statistics written")
        sys.exit(1)

    output = {
        "train_mask_px": int(np.count_nonzero(train_mask)),
        "s1": s1_result,
        "s2": s2_result,
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as handle:
        json.dump(output, handle, indent=2)
    print(f"written {OUT_PATH}")


if __name__ == "__main__":
    main()
