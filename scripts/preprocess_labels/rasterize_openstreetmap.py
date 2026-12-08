import geopandas as gpd
import rasterio
from rasterio.features import rasterize

GEOJSON_PATH = "../../data/osm_yearly_roads/hanoi_roads_2025.geojson"
REFERENCE_RASTER_PATH = "../../data/sentinel1/S1_2025_12_ASC.tif"
TARGET_PATH = "../../data/openstreetmap/road_class_labels.tif"

WIDTH_BY_TYPE = {
    "motorway": 12, "trunk": 10, "primary": 8, "secondary": 6,
    "tertiary": 5, "residential": 3, "unclassified": 3,
    "service": 2, "motorway_link": 8, "trunk_link": 7,
    "primary_link": 6, "secondary_link": 5, "tertiary_link": 4,
}
DEFAULT_WIDTH = 3

def rasterize_osm(geojson_path: str, ref_raster_path: str, target_path: str, target_crs : str = "EPSG:32648"):
    road_gdf = gpd.read_file(filename=geojson_path)
    road_modified = road_gdf.to_crs(crs=target_crs)

    road_modified["geometry"] = road_modified.apply(
        lambda row: row.geometry.buffer(
            WIDTH_BY_TYPE.get(row.get("highway"), DEFAULT_WIDTH)
        ),
        axis=1,
    )

    with rasterio.open(ref_raster_path) as ref:
        out_shape = (ref.height, ref.width)
        transform = ref.transform
        profile = ref.profile.copy()

    road_mask = rasterize(
        [(geom, 1) for geom in road_modified.geometry if geom is not None],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )

    profile.update(count=1, dtype="uint8", nodata=0)
    with rasterio.open(target_path, "w", **profile) as dst:
        dst.write(road_mask, 1)

def main():
    rasterize_osm(
        geojson_path=GEOJSON_PATH,
        ref_raster_path=REFERENCE_RASTER_PATH,
        target_path=TARGET_PATH,
        target_crs="EPSG:32648"
    )


if __name__ == "__main__":
    main()
