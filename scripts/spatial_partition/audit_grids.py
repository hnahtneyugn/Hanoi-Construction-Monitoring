import glob
import os
import sys
import rasterio

REFERENCE_RASTER = "../../data/final_labels/label_2023.tif"

PATCH_SIZE = 128
BLOCK_GRID = 15

# Expected file and band counts after the orbit-stacking rework. A mismatch
# means the pipeline produced something other than what is expected.
RASTER_FAMILIES = {
    "labels": ("../../data/final_labels/label_*.tif", 6, 1),
    "labels_monotonic": ("../../data/labels_monotonic/label_*.tif", 6, 1),
    "s2_indices": ("../../data/sentinel2_processed/*.tif", 60, 4),
    "s1_stacked": ("../../data/sentinel1_stacked/*.tif", 72, 4),
    "roads": ("../../data/openstreetmap/road_class_labels.tif", 1, 1),
    "usable_mask": ("../../data/phase3/usable_mask.tif", 1, 1),
}

# Affine transforms are floats, so exact equality is too strict. 1e-6 m is one
# micrometre, a ten-millionth of a pixel; anything larger is real misalignment.
TRANSFORM_TOL = 1e-6


def describe(path: str):
    with rasterio.open(path) as src:
        return {
            "crs": src.crs,
            "transform": tuple(src.transform)[:6],
            "shape": (src.height, src.width),
            "count": src.count,
            "dtypes": src.dtypes,
            "nodata": src.nodata,
            "descriptions": src.descriptions,
        }


def print_reference(ref: dict):
    height, width = ref["shape"]
    px_w = abs(ref["transform"][0])
    px_h = abs(ref["transform"][4])
    extent_x = width * px_w / 1000.0
    extent_y = height * px_h / 1000.0

    print(f"Reference raster: {REFERENCE_RASTER}")
    print(f"CRS: {ref['crs']}")
    print(f"Shape: {height} x {width} = {height * width:,} px")
    print(f"Pixel size: {px_w} x {px_h} CRS units")
    print(f"Extent: {extent_x:.2f} x {extent_y:.2f} km = {extent_x * extent_y:,.0f} km2")
    print(f"Block size at {BLOCK_GRID}x{BLOCK_GRID}: {extent_x / BLOCK_GRID:.2f} x {extent_y / BLOCK_GRID:.2f} km")
    print(f"Patch size at {PATCH_SIZE} px: {PATCH_SIZE * px_w / 1000.0:.2f} km")

    if min(extent_x, extent_y) / BLOCK_GRID < PATCH_SIZE * px_w / 1000.0:
        print("Warning: block is smaller than one patch before buffering")


def find_problems(path: str, ref: dict, expected_bands: int):
    d = describe(path)
    problems = []

    if d["crs"] != ref["crs"]:
        problems.append(f"CRS {d['crs']} instead of {ref['crs']}")

    if d["shape"] != ref["shape"]:
        problems.append(f"shape {d['shape']} instead of {ref['shape']}")

    drift = max(abs(a - b) for a, b in zip(d["transform"], ref["transform"]))
    if drift > TRANSFORM_TOL:
        problems.append(f"transform drift {drift:.3e} above {TRANSFORM_TOL:.0e}")

    if d["count"] != expected_bands:
        problems.append(f"{d['count']} bands instead of {expected_bands}")

    if len(set(d["dtypes"])) > 1:
        problems.append(f"mixed band dtypes {d['dtypes']}")

    return d, problems


def check_family(family: str, pattern: str, expected_files: int, expected_bands: int, ref: dict):
    paths = sorted(glob.glob(pattern))
    failures = []

    print(f"Family {family}: {len(paths)} files found, {expected_files} expected")

    if not paths:
        return [f"{family}: no files matched {pattern}"], 0

    if len(paths) != expected_files:
        failures.append(f"{family}: {len(paths)} files instead of {expected_files}")
        print(f"Failed {family}: wrong file count")

    for path in paths:
        d, problems = find_problems(path, ref, expected_bands)
        name = os.path.basename(path)
        if problems:
            failures.append(f"{name}: {'; '.join(problems)}")
            print(f"Failed {name}: {'; '.join(problems)}")
        else:
            bands = ",".join(x for x in d["descriptions"] if x) or "unnamed"
            print(f"Passed {name}: {d['count']} bands [{bands}], dtype {d['dtypes'][0]}, nodata {d['nodata']}")

    return failures, len(paths)


def main():
    if not os.path.exists(REFERENCE_RASTER):
        raise SystemExit(f"Missing reference raster {REFERENCE_RASTER}")

    ref = describe(REFERENCE_RASTER)
    print_reference(ref)

    failures, total = [], 0
    for family, (pattern, n_files, n_bands) in RASTER_FAMILIES.items():
        family_failures, n = check_family(family, pattern, n_files, n_bands, ref)
        failures.extend(family_failures)
        total += n

    print(f"Audited {total} rasters")

    if failures:
        print(f"Result: FAIL, {len(failures)} problems")
        for f in failures:
            print(f)
        sys.exit(1)

    print("Result: PASS, all rasters share the reference grid")


if __name__ == "__main__":
    main()
