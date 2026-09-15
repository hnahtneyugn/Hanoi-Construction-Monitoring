import os
import numpy as np
import rasterio

SENTINEL1_DIR = "../../data/sentinel1_lia_corrected"
TARGET_DIR = "../../data/sentinel1_stacked"

VV_BAND = 1
VH_BAND = 2

BAND_DESCRIPTIONS = ["VV_asc", "VH_asc", "VV_desc", "VH_desc"]


def parse_filename(filename: str):
    name = filename.replace(".tif", "")
    parts = name.split("_")
    year = int(parts[1])
    month = int(parts[2])
    orbit = parts[3]
    return year, month, orbit


def read_orbit(path):
    if path is None:
        return None, None, None
    with rasterio.open(path) as src:
        vv = src.read(VV_BAND).astype(np.float32)
        vh = src.read(VH_BAND).astype(np.float32)
        grid = (src.profile, src.transform, src.shape)
    return vv, vh, grid


def check_grids(asc_grid, desc_grid):
    if asc_grid is None or desc_grid is None:
        return
    _, asc_transform, asc_shape = asc_grid
    _, desc_transform, desc_shape = desc_grid
    if asc_shape != desc_shape or asc_transform != desc_transform:
        raise ValueError(
            f"Grid mismatch between orbits: ASC {asc_shape} {asc_transform} "
            f"vs DESC {desc_shape} {desc_transform}"
        )


def empty_like(reference_shape):
    return np.full(reference_shape, np.nan, dtype=np.float32)


def stack_month(asc_path, desc_path, out_path):
    asc_vv, asc_vh, asc_grid = read_orbit(asc_path)
    desc_vv, desc_vh, desc_grid = read_orbit(desc_path)
    check_grids(asc_grid, desc_grid)

    reference = asc_grid if asc_grid is not None else desc_grid
    profile, _, shape = reference

    if asc_vv is None:
        asc_vv = empty_like(shape)
        asc_vh = empty_like(shape)
    if desc_vv is None:
        desc_vv = empty_like(shape)
        desc_vh = empty_like(shape)

    profile.update(count=4, dtype="float32", nodata=np.nan)
    with rasterio.open(out_path, "w", **profile) as dst:
        for index, band in enumerate([asc_vv, asc_vh, desc_vv, desc_vh], start=1):
            dst.write(band, index)
            dst.set_band_description(index, BAND_DESCRIPTIONS[index - 1])

    asc_valid = ~np.isnan(asc_vv)
    desc_valid = ~np.isnan(desc_vv)
    both = int((asc_valid & desc_valid).sum())
    asc_only = int((asc_valid & ~desc_valid).sum())
    desc_only = int((~asc_valid & desc_valid).sum())
    neither = int((~asc_valid & ~desc_valid).sum())
    print(f"Both:{both:,} ASC_only:{asc_only:,} DESC_only:{desc_only:,} neither:{neither:,}")


def collect_files(directory):
    asc_files = {}
    desc_files = {}
    for filename in os.listdir(directory):
        if not filename.endswith(".tif"):
            continue
        year, month, orbit = parse_filename(filename)
        full_path = os.path.join(directory, filename)
        if orbit == "ASC":
            asc_files[(year, month)] = full_path
        elif orbit == "DESC":
            desc_files[(year, month)] = full_path
    return asc_files, desc_files


def main():
    os.makedirs(TARGET_DIR, exist_ok=True)

    asc_files, desc_files = collect_files(SENTINEL1_DIR)
    all_months = sorted(set(asc_files) | set(desc_files))
    print(f"Found {len(all_months)} year-month combinations across both orbits.")

    for year_month in all_months:
        year, month = year_month
        asc_path = asc_files.get(year_month)
        desc_path = desc_files.get(year_month)

        if asc_path is None:
            print(f"{year}-{month:02d} ASC missing, filled with nodata.")
        if desc_path is None:
            print(f"{year}-{month:02d} DESC missing, filled with nodata.")

        out_path = os.path.join(TARGET_DIR, f"S1_stacked_{year}_{month:02d}.tif")
        print(f"Stacking {year}-{month:02d}...")
        stack_month(asc_path, desc_path, out_path)
        print(f"Saved to {out_path}")

    print("Done")


if __name__ == "__main__":
    main()
