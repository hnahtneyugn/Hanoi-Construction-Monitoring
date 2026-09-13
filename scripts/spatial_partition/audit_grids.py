import glob
import os
import sys
import rasterio

REFERENCE_RASTER = "../../data/final_labels/label_2023.tif"

# Glob patterns for every raster family that Phase 3 will read windows from.
RASTER_FAMILIES = {
    "labels": "../../data/final_labels/label_*.tif",
    "s2_indices": "../../data/sentinel2_processed/*.tif",
    "s1_fused": "../../data/sentinel1_fused/*.tif",
    "roads": "../../data/openstreetmap/road_class_labels.tif",
}

# Affine transforms are floats. Exact equality is too strict (GEE/rasterio
# round-tripping introduces sub-nanometre drift); anything above this is a
# genuine misalignment. 1e-6 m = 1 micrometre, i.e. 1e-7 of a pixel.
TRANSFORM_TOL = 1e-6


def describe(path):
    with rasterio.open(path) as src:
        return {
            "crs": src.crs,
            "transform": tuple(src.transform)[:6],
            "shape": (src.height, src.width),
            "count": src.count,
            "dtypes": src.dtypes,
            "nodata": src.nodata,
        }


def main():
    if not os.path.exists(REFERENCE_RASTER):
        sys.exit(f"FATAL: reference raster not found: {REFERENCE_RASTER}")

    ref = describe(REFERENCE_RASTER)
    print("REFERENCE GRID")
    print(f"File: {REFERENCE_RASTER}")
    print(f"CRS: {ref['crs']}")
    print(f"Shape: {ref['shape'][0]} rows x {ref['shape'][1]} cols "
          f"= {ref['shape'][0] * ref['shape'][1]:,} px")
    print(f"Transform: {ref['transform']}")

    px_w = abs(ref["transform"][0])
    px_h = abs(ref["transform"][4])
    print(f"Pixel size: {px_w} x {px_h} (CRS units)")
    extent_x_km = ref["shape"][1] * px_w / 1000.0
    extent_y_km = ref["shape"][0] * px_h / 1000.0
    print(f"Extent: {extent_x_km:.2f} km x {extent_y_km:.2f} km "
          f"= {extent_x_km * extent_y_km:,.0f} km^2 (bounding box)")
    print("Compare the extent above against the Roadmap's '~2 km x 2 km'")
    print("Block claim. With a 15x15 grid, block size will be:")
    print(f"{extent_x_km / 15:.2f} km x {extent_y_km / 15:.2f} km")
    print("A 256 px patch is 2.56 km. If block size < 2.56 km + buffer,")
    print("Task 3.3 will produce ZERO patches.")

    failures = []
    for family, pattern in RASTER_FAMILIES.items():
        paths = sorted(glob.glob(pattern))
        print(f"FAMILY: {family} pattern={pattern} files={len(paths)}")
        if not paths:
            print("WARNING: no files matched. Check the path.")
            failures.append(f"{family}: no files matched '{pattern}'")
            continue

        for p in paths:
            d = describe(p)
            problems = []
            if d["crs"] != ref["crs"]:
                problems.append(f"CRS {d['crs']} != {ref['crs']}")
            if d["shape"] != ref["shape"]:
                problems.append(f"shape {d['shape']} != {ref['shape']}")
            tdiff = max(abs(a - b) for a, b in zip(d["transform"], ref["transform"]))
            if tdiff > TRANSFORM_TOL:
                problems.append(f"transform drift {tdiff:.3e} > {TRANSFORM_TOL:.0e}")

            if problems:
                print(f"  FAIL {os.path.basename(p)}")
                for pr in problems:
                    print(f"       - {pr}")
                failures.append(f"{os.path.basename(p)}: {'; '.join(problems)}")
            else:
                print(f"Ok   {os.path.basename(p)}  "
                      f"Count={d['count']} dtype={d['dtypes'][0]} nodata={d['nodata']}")

    if failures:
        print(f"RESULT: FAIL -- {len(failures)} problem(s).")
        for f in failures:
            print(f"- {f}")
        print("DO NOT PROCEED TO TASK 3.1. Patch windows are only transferable")
        sys.exit(1)
    else:
        print("RESULT: PASS -- all rasters share the reference grid.")
        print("Safe to proceed to split_blocks.py (Task 3.1).")


if __name__ == "__main__":
    main()
