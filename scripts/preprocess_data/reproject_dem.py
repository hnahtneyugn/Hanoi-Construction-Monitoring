import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np

DEM_TIF = "../../data/copernicus_dem/Hanoi_DEM_GLO30.tif"
REFERENCE_TIF = "../../data/open_buildings_temporal_v1_cleaned/open_buildings_2023_cleaned.tif"
OUT_TIF = "../../data/copernicus_dem/Hanoi_DEM_10m.tif"

def main():
    with rasterio.open(REFERENCE_TIF) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_shape = (ref.height, ref.width)
        ref_profile = ref.profile

    with rasterio.open(DEM_TIF) as src:
        dem_data = src.read(1).astype(np.float32)
        dem_crs = src.crs
        dem_transform = src.transform

    dem_10m = np.empty(ref_shape, dtype=np.float32)

    reproject(
        source=dem_data,
        destination=dem_10m,
        src_transform=dem_transform,
        src_crs=dem_crs,
        dst_transform=ref_transform,
        dst_crs=ref_crs,
        resampling=Resampling.bilinear,
    )

    profile = ref_profile.copy()
    profile.update(count=1, dtype="float32", nodata=np.nan)

    with rasterio.open(OUT_TIF, "w", **profile) as dst:
        dst.write(dem_10m, 1)
        dst.set_band_description(1, "elevation_m")

    print(f"DEM resampled to 10m grid, shape {dem_10m.shape}")
    print(f"Saved to {OUT_TIF}")


if __name__ == "__main__":
    main()