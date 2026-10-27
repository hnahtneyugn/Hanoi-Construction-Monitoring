"""
Connected component size distribution of new construction, per year transition.

Runs on the new construction mask, never on the total built mask. Components of
the total built mask merge Hanoi's continuous fabric into a few enormous blobs,
which is the same failure that ended the footprint based classification in
Phase 2. New construction is spatially sparse, so component size is a
meaningful measurement there.

One pixel is exactly 100 m squared at 10 m, which lands on the supervisor's own
reference numbers: about 100 m squared per component is a private house,
several thousand is an apartment block.

Produces a full ROI version as the product and a test blocks only version as
the evidence. Matching distributions show the full ROI trend is not memorised
training labels.

Writes cluster_bins.csv and cluster_components.csv.
"""

import argparse
import os

import numpy as np
import pandas as pd
import rasterio

from scipy.ndimage import center_of_mass
from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as ndi_label

BUILT_CLASSES = (1, 2)
INVALID_CLASS = 0
PIXEL_AREA_M2 = 100.0

SIZE_BINS = [(1, 1), (2, 9), (10, 49), (50, 10 ** 9)]
BIN_LABELS = [
    "1px_100m2",
    "2to9px_200to900m2",
    "10to49px_1000to4900m2",
    "50px_plus_5000m2_plus",
]
TOP_COMPONENTS = 200
YEARS = [2018, 2019, 2020, 2021, 2022, 2023]


def label_path(directory, year):
    return os.path.join(directory, f"label_{year}.tif")


def read_year(directory, year):
    with rasterio.open(label_path(directory, year)) as src:
        return src.read(1), src.transform, src.crs


def test_block_mask(patches_csv, shape):
    df = pd.read_csv(patches_csv, dtype={"patch_id": str})
    mask = np.zeros(shape, dtype=bool)
    for r in df[df["split"] == "test"].itertuples():
        row, col, size = int(r.row_off), int(r.col_off), int(r.size)
        mask[row:row + size, col:col + size] = True
    return mask


def new_construction(prev, curr):
    valid = (prev != INVALID_CLASS) & (curr != INVALID_CLASS)
    built_prev = np.isin(prev, BUILT_CLASSES)
    built_curr = np.isin(curr, BUILT_CLASSES)
    return (~built_prev & built_curr & valid), valid


def bin_sizes(sizes):
    counts = np.zeros(len(SIZE_BINS), dtype=np.int64)
    pixels = np.zeros(len(SIZE_BINS), dtype=np.int64)
    for i, (low, high) in enumerate(SIZE_BINS):
        hit = (sizes >= low) & (sizes <= high)
        counts[i] = int(hit.sum())
        pixels[i] = int(sizes[hit].sum())
    return counts, pixels


def analyse_pair(mask, structure):
    labelled, n = ndi_label(mask, structure=structure)
    if n == 0:
        return np.zeros(0, dtype=np.int64), labelled, 0
    sizes = np.bincount(labelled.ravel(), minlength=n + 1)[1:]
    return sizes, labelled, n


def component_rows(year_1, year_2, scope, sizes, labelled, transform, limit):
    if sizes.size == 0:
        return []
    order = np.argsort(sizes)[::-1][:limit]
    ids = (order + 1).tolist()
    centres = center_of_mass(np.ones_like(labelled, dtype=np.uint8), labelled, ids)
    rows = []
    for comp_id, centre in zip(ids, centres):
        row_c, col_c = centre
        x, y = transform * (col_c + 0.5, row_c + 0.5)
        size = int(sizes[comp_id - 1])
        rows.append({
            "year_1": year_1,
            "year_2": year_2,
            "scope": scope,
            "component_id": comp_id,
            "size_px": size,
            "area_m2": size * PIXEL_AREA_M2,
            "centre_x": float(x),
            "centre_y": float(y),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-dir", required=True)
    parser.add_argument("--patches", required=True)
    parser.add_argument("--years", type=int, nargs="+", default=YEARS)
    parser.add_argument("--connectivity", type=int, default=1)
    parser.add_argument("--top", type=int, default=TOP_COMPONENTS)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    structure = generate_binary_structure(2, args.connectivity)
    print(f"label_dir={args.label_dir}_connectivity={args.connectivity}")

    bin_rows = []
    comp_rows = []
    prev_arr = None
    prev_year = None
    test_mask = None

    for year in args.years:
        arr, transform, _ = read_year(args.label_dir, year)
        if test_mask is None:
            test_mask = test_block_mask(args.patches, arr.shape)
            print(f"test_block_px={int(test_mask.sum())}")
        if prev_arr is not None:
            mask, valid = new_construction(prev_arr, arr)
            for scope in ("full", "test"):
                scoped = mask if scope == "full" else (mask & test_mask)
                scoped_valid = valid if scope == "full" else (valid & test_mask)
                sizes, labelled, n = analyse_pair(scoped, structure)
                counts, pixels = bin_sizes(sizes)
                denom = int(scoped_valid.sum())
                for i, name in enumerate(BIN_LABELS):
                    bin_rows.append({
                        "year_1": prev_year,
                        "year_2": year,
                        "scope": scope,
                        "size_bin": name,
                        "n_components": int(counts[i]),
                        "total_px": int(pixels[i]),
                        "total_m2": int(pixels[i]) * PIXEL_AREA_M2,
                        "frac_of_valid": int(pixels[i]) / denom if denom else 0.0,
                        "valid_px": denom,
                    })
                comp_rows += component_rows(
                    prev_year, year, scope, sizes, labelled, transform, args.top
                )
                total_px = int(sizes.sum())
                print(
                    f"{prev_year}to{year}_scope={scope}_components={n}"
                    f"_px={total_px}_km2={total_px * PIXEL_AREA_M2 / 1e6:.2f}"
                )
                for i, name in enumerate(BIN_LABELS):
                    print(f"{prev_year}to{year}_{scope}_{name}_n={counts[i]}_px={pixels[i]}")
        prev_arr = arr
        prev_year = year

    bins_path = os.path.join(args.out_dir, "cluster_bins.csv")
    comps_path = os.path.join(args.out_dir, "cluster_components.csv")
    pd.DataFrame(bin_rows).to_csv(bins_path, index=False)
    pd.DataFrame(comp_rows).to_csv(comps_path, index=False)
    print(f"wrote={bins_path}")
    print(f"wrote={comps_path}")


if __name__ == "__main__":
    main()
