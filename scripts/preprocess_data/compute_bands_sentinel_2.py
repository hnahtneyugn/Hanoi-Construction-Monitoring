import os
import glob
import numpy as np
import rasterio

SENTINEL2_DIR = "../../data/sentinel2"
OUTPUT_DIR = "../../data/sentinel2_processed"

BAND_INDEX = {
    "B2": 1,
    "B3": 2,
    "B4": 3,
    "B8": 4,
    "B11": 5,
    "B12": 6,
    "clear_mask": 7,
}


def safe_normalized_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    result = np.where(denom != 0, (a - b) / denom, 0.0)
    return result.astype(np.float32)


def compute_ndvi(b8: np.ndarray, b4: np.ndarray) -> np.ndarray:
    return safe_normalized_diff(b8, b4)


def compute_mndwi(b3: np.ndarray, b11: np.ndarray) -> np.ndarray:
    return safe_normalized_diff(b3, b11)


def compute_ndbi(b11: np.ndarray, b8: np.ndarray) -> np.ndarray:
    return safe_normalized_diff(b11, b8)


def compute_endisi(b2: np.ndarray, b11: np.ndarray, b12: np.ndarray, mndwi: np.ndarray, invalid: np.ndarray) -> np.ndarray:
    swir_ratio = np.where(b12 != 0, b11 / b12, 0.0).astype(np.float32)
    mndwi_sq = mndwi ** 2

    b2_clear = np.where(invalid, np.nan, b2)
    swir_ratio_clear = np.where(invalid, np.nan, swir_ratio)
    mndwi_sq_clear = np.where(invalid, np.nan, mndwi_sq)

    alpha = (2.0 * np.nanmean(b2_clear)) / (np.nanmean(swir_ratio_clear) + np.nanmean(mndwi_sq_clear))

    inhibitor = alpha * (swir_ratio + mndwi_sq)
    return safe_normalized_diff(b2, inhibitor)


def process_month(s2_path: str, output_path: str):
    with rasterio.open(s2_path) as src:
        profile = src.profile.copy()

        b2 = src.read(BAND_INDEX["B2"]).astype(np.float32)
        b3 = src.read(BAND_INDEX["B3"]).astype(np.float32)
        b4 = src.read(BAND_INDEX["B4"]).astype(np.float32)
        b8 = src.read(BAND_INDEX["B8"]).astype(np.float32)
        b11 = src.read(BAND_INDEX["B11"]).astype(np.float32)
        b12 = src.read(BAND_INDEX["B12"]).astype(np.float32)
        clear_mask = src.read(BAND_INDEX["clear_mask"]).astype(np.float32)

    outside_roi = np.isnan(b2)
    cloud_invalid = clear_mask == 0
    invalid = cloud_invalid | outside_roi

    ndvi = compute_ndvi(b8, b4)
    mndwi = compute_mndwi(b3, b11)
    ndbi = compute_ndbi(b11, b8)
    endisi = compute_endisi(b2, b11, b12, mndwi, invalid)

    for idx in (ndvi, mndwi, ndbi, endisi):
        idx[invalid] = np.nan

    profile.update(count=4, dtype="float32", nodata=np.nan)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(ndvi, 1)
        dst.write(mndwi, 2)
        dst.write(ndbi, 3)
        dst.write(endisi, 4)
        dst.set_band_description(1, "NDVI")
        dst.set_band_description(2, "MNDWI")
        dst.set_band_description(3, "NDBI")
        dst.set_band_description(4, "ENDISI")

    return {
        "ndvi_range": (float(np.nanmin(ndvi)), float(np.nanmax(ndvi))),
        "mndwi_range": (float(np.nanmin(mndwi)), float(np.nanmax(mndwi))),
        "ndbi_range": (float(np.nanmin(ndbi)), float(np.nanmax(ndbi))),
        "endisi_range": (float(np.nanmin(endisi)), float(np.nanmax(endisi))),
        "cloud_fraction": float(cloud_invalid.mean()),
        "outside_roi_fraction": float(outside_roi.mean()),
    }



def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    s2_files = sorted(glob.glob(os.path.join(SENTINEL2_DIR, "*.tif")))
    print(f"Found {len(s2_files)} Sentinel-2 monthly files.")

    for s2_path in s2_files:
        basename = os.path.basename(s2_path)
        output_path = os.path.join(OUTPUT_DIR, basename.replace(".tif", "_indices.tif"))

        if os.path.exists(output_path):
            print(f"Skipping {basename}, already processed.")
            continue

        stats = process_month(s2_path, output_path)
        print(f"{basename} -> {os.path.basename(output_path)}  "
              f"| cloud={stats['cloud_fraction']:.1%}  outside_roi={stats['outside_roi_fraction']:.1%}  "
              f"NDVI={stats['ndvi_range']}  MNDWI={stats['mndwi_range']}")

    print("Done")

if __name__ == "__main__":
    main()