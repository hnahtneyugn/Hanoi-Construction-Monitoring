import os
import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.windows import Window, bounds as window_bounds
from shapely.geometry import box as shapely_box

OUT_DIR = "../../data/phase3"
PATCHES_CSV = os.path.join(OUT_DIR, "patches.csv")
USABLE_MASK_TIF = os.path.join(OUT_DIR, "usable_mask.tif")
GEOJSON_PATH = os.path.join(OUT_DIR, "patches.geojson")

ATTRIBUTES = ["patch_id", "block_id", "split", "row_off", "col_off"]


def main():
    for path in (PATCHES_CSV, USABLE_MASK_TIF):
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}, run tile_patches.py first")

    with rasterio.open(USABLE_MASK_TIF) as src:
        transform, crs = src.transform, src.crs

    patches = pd.read_csv(PATCHES_CSV, comment="#", dtype={"patch_id": str})

    geometries = [
        shapely_box(*window_bounds(Window(p.col_off, p.row_off, p.size, p.size), transform))
        for p in patches.itertuples(index=False)
    ]

    gdf = gpd.GeoDataFrame(patches[ATTRIBUTES], geometry=geometries, crs=crs)
    gdf.to_file(GEOJSON_PATH, driver="GeoJSON")

    print(f"Wrote {GEOJSON_PATH} ({len(gdf):,} polygons, CRS {crs})")
    print(f"Bounds: {gdf.total_bounds}")

    for split in ("train", "val", "test"):
        print(f"{split}: {int((gdf['split'] == split).sum()):,} polygons")


if __name__ == "__main__":
    main()
