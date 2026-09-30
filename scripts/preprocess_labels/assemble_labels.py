import os
import rasterio
import numpy as np

YEARS = [2018, 2019, 2020, 2021, 2022, 2023]

VEG_THRESH = 0.5 # NDVI
WATER_THRESH = 0.1 # MNDWI
SAR_THRESH = -6.0 # VV dB

DIRS = {
    "S1_FUSED_DIR": "../../data/sentinel1_stacked",
    "S2_REFERENCE_DIR": "../../data/sentinel2_processed",
    "OPEN_BUILDINGS_DIR": "../../data/open_buildings_classified",
    "OSM_ROADS_DIR": "../../data/openstreetmap",
    "OUTPUT_DIR": "../../data/final_labels"
}

def assemble_labels(**kwargs) -> None:
    os.makedirs(kwargs["OUTPUT_DIR"], exist_ok=True)

    for year in YEARS:
        with rasterio.open(os.path.join(kwargs["S1_FUSED_DIR"], f"S1_stacked_{year}_12.tif")) as src:
            vv = src.read(1)    # dB

        with rasterio.open(os.path.join(kwargs["S2_REFERENCE_DIR"], f"S2_{year}_12_indices.tif")) as src:
            ndvi = src.read(1)
            mndwi = src.read(2)
            profile = src.profile       # reuse grid/CRS/transform for output

        with rasterio.open(os.path.join(kwargs["OPEN_BUILDINGS_DIR"], f"open_buildings_{year}_classified.tif")) as src:
            building_class = src.read(1)   # 0=background, 1=Class1, 2=Class2

        with rasterio.open(os.path.join(kwargs["OSM_ROADS_DIR"], "road_class_labels.tif")) as src:
            road_mask = src.read(1)        # 0/1, static

        # Mask outside Hanoi ROI or cloud masked
        invalid = np.isnan(ndvi) | np.isnan(mndwi) | np.isnan(vv)

        # Handle individual masks
        building_mask = building_class > 0
        road_bool = road_mask == 1
        water_mask = mndwi > WATER_THRESH
        veg_mask = ndvi > VEG_THRESH

        # Candidate bare land means none of the above
        candidate_bare = ~building_mask & ~road_bool & ~water_mask & ~veg_mask

        # SAR check only applied to candidates
        is_agricultural = candidate_bare & (vv < SAR_THRESH)
        bare_mask = candidate_bare & ~is_agricultural
        # pixels that ARE candidate bare land but flagged agricultural get folded into vegetable (Class 5)
        veg_mask = veg_mask | is_agricultural

        # Priority: building > road > water > veg > bare
        label = np.select(
            [invalid, building_mask, road_bool, water_mask, veg_mask, bare_mask],
            [0, building_class, 3, 6, 5, 4],
            default=0
        ).astype(np.uint8)

        # Confidence flag: SAR-ambiguous pixels near the -6dB boundary
        # Flag anything within +/-1dB of threshold as low_confidence
        low_confidence = candidate_bare & (np.abs(vv - SAR_THRESH) < 1.0)

        # Output
        out_profile = profile.copy()
        out_profile.update(count=2, dtype='uint8', nodata=0)
        with rasterio.open(os.path.join(kwargs["OUTPUT_DIR"], f"label_{year}.tif"), 'w', **out_profile) as dst:
            dst.write(label, 1)
            dst.write(low_confidence.astype(np.uint8), 2)
            dst.set_band_description(1, "Labels")
            dst.set_band_description(2, "Low_confidence")
            
        print(f"{year}-12: building={building_mask.sum()}, road={road_bool.sum()}, "
            f"water={water_mask.sum()}, veg={veg_mask.sum()}, bare={bare_mask.sum()}, "
            f"low_conf={low_confidence.sum()}")


def main():
    assemble_labels(**DIRS)

if __name__ == "__main__":
    main()