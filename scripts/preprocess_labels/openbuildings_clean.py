import os
import rasterio
import numpy as np

BASE_DIR = "../../data/open_buildings_temporal_v1"
SENTINEL_DIR = "../../data/sentinel2_processed"
TARGET_DIR = "../../data/open_buildings_temporal_v1_cleaned"

YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
MONTHS = [1, 2, 2, 1, 1, 2]

NDVI_BAND = 1
MNDWI_BAND = 2

PRESENCE_BAND = 3

PRESENCE_CONFIDENCE_THRESHOLD = 0.25

def clean_data(base_dir: str, sentinel_dir: str, target_dir: str):
    os.makedirs(target_dir, exist_ok=True)

    for year, month in zip(YEARS, MONTHS):
        print(f"Processing {year}-{month:02d}...")

        buildings_tif = os.path.join(base_dir, f"OpenBuildingsV1_{year}.tif")
        sentinel_processed_tif = os.path.join(sentinel_dir, f"S2_{year}_{month:02d}_indices.tif")
        output_tif = os.path.join(target_dir, f"open_buildings_{year}_cleaned.tif")

        with rasterio.open(buildings_tif) as src_bldg, rasterio.open(sentinel_processed_tif) as src_indices:
            
            # Optional but recommended check
            if src_bldg.shape != src_indices.shape:
                raise ValueError(f"Shape mismatch: Buildings {src_bldg.shape} vs S2 {src_indices.shape}")

            descriptions = src_bldg.descriptions
            
            profile = src_bldg.profile
            nodata_val = profile.get('nodata') or 0 
            
            # Read the 3 bands of the Open Buildings raster; shape (3, height, width)
            buildings_array = src_bldg.read() 
            
            # Read just the NDVI and MNDWI bands from the stacked S2 raster
            ndvi = src_indices.read(NDVI_BAND)
            mndwi = src_indices.read(MNDWI_BAND)

        building_presence = buildings_array[PRESENCE_BAND - 1]

        # Vegetation/water signal
        veg_or_water = (ndvi > 0.5) | (mndwi > 0.1)

        presence_unconfident = building_presence < PRESENCE_CONFIDENCE_THRESHOLD
        false_positives = veg_or_water & presence_unconfident

        # Clean the buildings array
        cleaned_buildings = np.copy(buildings_array)

        # Apply the mask across all 3 Open Buildings bands simultaneously
        cleaned_buildings[:, false_positives] = nodata_val

        # Save the cleaned 3-band raster
        with rasterio.open(output_tif, 'w', **profile) as dest:
            dest.write(cleaned_buildings)

            for i, desc in enumerate(descriptions, start=1):
                if desc:
                    dest.set_band_description(i, desc)

def main():
    clean_data(
        base_dir = BASE_DIR,
        sentinel_dir = SENTINEL_DIR,
        target_dir = TARGET_DIR
    )

if __name__ == "__main__":
    main()