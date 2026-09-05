import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import numpy as np

GBA_PATH = "../../data/gba/e105_n25_e110_n20.parquet"
ROI_PATH = "../../hanoi_assets/Hanoi_Admin_Borders.geojson"
REFERENCE_TIF = "../../data/open_buildings_temporal_v1_cleaned/open_buildings_2023_cleaned.tif"
OUT_TIF = "../../data/gba/gba_height_hanoi.tif"

def main():
    roi = gpd.read_file(ROI_PATH)

    with rasterio.open(REFERENCE_TIF) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_shape = (ref.height, ref.width)
        ref_profile = ref.profile

    gba = gpd.read_parquet(GBA_PATH)
    print(f"Loaded GBA: {len(gba):,} rows")

    roi_gba_crs = roi.to_crs(gba.crs)
    gba_hanoi = gpd.clip(gba, roi_gba_crs)
    print(f"Clipped to Hanoi ROI: {len(gba_hanoi):,} rows")

    gba_hanoi = gba_hanoi.to_crs(ref_crs)

    shapes = list(zip(gba_hanoi.geometry, gba_hanoi["height"]))

    gba_height_raster = rasterize(
        shapes,
        out_shape=ref_shape,
        transform=ref_transform,
        fill=np.nan,
        dtype="float32",
    )

    profile = ref_profile.copy()
    profile.update(count=1, dtype="float32", nodata=np.nan)

    with rasterio.open(OUT_TIF, "w", **profile) as dst:
        dst.write(gba_height_raster, 1)
        dst.set_band_description(1, "gba_height")

    valid = ~np.isnan(gba_height_raster)
    print(f"Rasterized GBA height pixels: {int(valid.sum()):,} / {valid.size:,}")
    print(f"saved to {OUT_TIF}")


if __name__ == "__main__":
    main()