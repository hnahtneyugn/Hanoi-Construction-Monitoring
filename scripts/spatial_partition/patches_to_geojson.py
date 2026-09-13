import os
import rasterio
from rasterio.windows import Window, bounds as window_bounds
import geopandas as gpd
from shapely.geometry import box as shapely_box

OUT_DIR = "../../data/phase3"
PATCHES_CSV = os.path.join(OUT_DIR, "patches.csv")
USABLE_MASK_TIF = os.path.join(OUT_DIR, "usable_mask.tif")
GEOJSON_PATH = os.path.join(OUT_DIR, "patches.geojson")


def read_patches(path):
    rows, header = [], None
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split(",")
            if header is None:
                header = parts
                continue
            if parts and parts[0]:
                rows.append(dict(zip(header, parts)))
    for r in rows:
        for k in ("block_id", "row_off", "col_off", "size"):
            r[k] = int(r[k])
    return rows


def main():
    for p in (PATCHES_CSV, USABLE_MASK_TIF):
        if not os.path.exists(p):
            raise SystemExit(f"Missing {p}, run tile_patches.py first")

    with rasterio.open(USABLE_MASK_TIF) as src:
        transform, crs = src.transform, src.crs

    patches = read_patches(PATCHES_CSV)
    geoms, attrs = [], []
    for r in patches:
        win = Window(r["col_off"], r["row_off"], r["size"], r["size"])
        geoms.append(shapely_box(*window_bounds(win, transform)))
        attrs.append({k: r[k] for k in ("patch_id", "block_id", "split", "row_off", "col_off")})

    gdf = gpd.GeoDataFrame(attrs, geometry=geoms, crs=crs)
    gdf.to_file(GEOJSON_PATH, driver="GeoJSON")
    print(f"Wrote {GEOJSON_PATH} ({len(gdf):,} polygons, CRS {crs})")
    print(f"Bounds: {gdf.total_bounds}")
    for sp in ("train", "val", "test"):
        print(f"{sp}: {int((gdf['split'] == sp).sum()):,} polygons")


if __name__ == "__main__":
    main()