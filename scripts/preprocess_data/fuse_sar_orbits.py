import os
import rasterio
import numpy as np

SENTINEL1_DIR = "../../data/sentinel1_lia_corrected"
TARGET_DIR = "../../data/sentinel1_fused"

VV_BAND = 1
VH_BAND = 2

SKIP_MONTHS = {(2023, 7)}

def parse_filename(filename: str):
    name = filename.replace(".tif", "")
    parts = name.split("_")
    year = int(parts[1])
    month = int(parts[2])
    orbit = parts[3]
    return year, month, orbit


def fuse_month(asc_path: str, desc_path: str, out_path: str):
    with rasterio.open(asc_path) as src:
        profile = src.profile
        asc_vv = src.read(VV_BAND).astype(np.float32)
        asc_vh = src.read(VH_BAND).astype(np.float32)

    with rasterio.open(desc_path) as src2:
        desc_vv = src2.read(VV_BAND).astype(np.float32)
        desc_vh = src2.read(VH_BAND).astype(np.float32)

    asc_valid = ~np.isnan(asc_vv)
    desc_valid = ~np.isnan(desc_vv)

    fused_vv = np.where(
        asc_valid & desc_valid, np.maximum(asc_vv, desc_vv),
        np.where(asc_valid, asc_vv, desc_vv),
    )
    fused_vh = np.where(
        asc_valid & desc_valid, np.maximum(asc_vh, desc_vh),
        np.where(asc_valid, asc_vh, desc_vh),
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        fused_ratio = fused_vv - fused_vh

    profile.update(count=3, dtype="float32", nodata=np.nan)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(fused_vv, 1)
        dst.write(fused_vh, 2)
        dst.write(fused_ratio, 3)
        dst.set_band_description(1, "VV_fused")
        dst.set_band_description(2, "VH_fused")
        dst.set_band_description(3, "VV_VH_ratio_fused")

    both = int((asc_valid & desc_valid).sum())
    asc_only = int((asc_valid & ~desc_valid).sum())
    desc_only = int((~asc_valid & desc_valid).sum())
    neither = int((~asc_valid & ~desc_valid).sum())
    print(f"Both orbits: {both:,} | ASC only: {asc_only:,} | DESC only: {desc_only:,} | neither: {neither:,}")


def main():
    os.makedirs(TARGET_DIR, exist_ok=True)

    asc_files = {}
    desc_files = {}

    for filename in os.listdir(SENTINEL1_DIR):
        if not filename.endswith(".tif"):
            continue
        year, month, orbit = parse_filename(filename)
        full_path = os.path.join(SENTINEL1_DIR, filename)
        if orbit == "ASC":
            asc_files[(year, month)] = full_path
        elif orbit == "DESC":
            desc_files[(year, month)] = full_path

    all_months = sorted(set(asc_files) | set(desc_files))
    print(f"Found {len(all_months)} year-month combinations across both orbits.")

    for year_month in all_months:
        if year_month in SKIP_MONTHS:
            print(f"Skipping {year_month} (known missing orbit, decided out of scope).")
            continue

        asc_path = asc_files.get(year_month)
        desc_path = desc_files.get(year_month)

        if asc_path is None or desc_path is None:
            print(f"Skipping {year_month}: missing one orbit (ASC={asc_path is not None}, DESC={desc_path is not None}).")
            continue

        year, month = year_month
        out_path = os.path.join(TARGET_DIR, f"S1_fused_{year}_{month:02d}.tif")
        print(f"Fusing {year}-{month:02d}...")
        fuse_month(asc_path, desc_path, out_path)
        print(f"Saved to {out_path}")

    print("Done")

if __name__ == "__main__":
    main()