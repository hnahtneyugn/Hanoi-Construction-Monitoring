import requests
import json
import time
import os
import geopandas as gpd
from shapely.geometry import LineString
from shapely.ops import unary_union


OVERPASS_URL = "https://overpass-api.de/api/interpreter"


OUTPUT_DIR = "../../data/osm_yearly_roads"
ROI_GEOJSON_PATH = "../../hanoi_assets/Hanoi_Admin_Borders.geojson"

YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
CLIP_TO_EXACT_ROI = True

custom_headers = {
    "User-Agent": "HanoiConstructionMonitoringScript/1.0 (tanguyenthanh1969@gmail.com)",
}

def load_roi(geojson_path: str):
    gdf = gpd.read_file(geojson_path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    minx, miny, maxx, maxy = gdf.total_bounds
    bbox = (miny, minx, maxy, maxx)  # (south, west, north, east) for Overpass

    # dissolve all 169 admin features into one geometry for clipping
    roi_polygon = unary_union(gdf.geometry)

    return bbox, roi_polygon

# Road types to include - adjust based on what you actually need
HIGHWAY_TYPES = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "residential", "unclassified", "service", "motorway_link",
    "trunk_link", "primary_link", "secondary_link", "tertiary_link",
]


# Build an Overpass QL query for a given date + bbox
def build_query(date_str: str, bbox: tuple, highway_types: list) -> str:
    south, west, north, east = bbox
    highway_filter = "|".join(highway_types)

    query = f"""
    [date:"{date_str}"][out:json][timeout:180];
    (
      way["highway"~"^({highway_filter})$"]({south},{west},{north},{east});
    );
    out geom;
    """
    return query


# Query Overpass and parse response into a GeoDataFrame
def fetch_roads_for_year(year: int, bbox: tuple, retries: int = 3) -> gpd.GeoDataFrame:
    date_str = f"{year}-12-31T23:59:59Z"
    query = build_query(date_str, bbox, HIGHWAY_TYPES)

    for attempt in range(1, retries + 1):
        try:
            print(f"Querying Overpass for {year} (attempt {attempt})...")
            response = requests.post(OVERPASS_URL, data={"data": query}, headers=custom_headers, timeout=200)
            print(response.status_code)
            print(response.text[:500])
            response.raise_for_status()
            data = response.json()
            break
        except (requests.RequestException, json.JSONDecodeError) as e:
            print(f"Attempt {attempt} failed: {e}")
            if attempt == retries:
                raise
            time.sleep(10 * attempt)

    features = []
    for element in data.get("elements", []):
        if element.get("type") != "way" or "geometry" not in element:
            continue
        coords = [(pt["lon"], pt["lat"]) for pt in element["geometry"]]
        if len(coords) < 2:
            continue
        geom = LineString(coords)
        tags = element.get("tags", {})
        features.append({
            "osm_id": element["id"],
            "highway": tags.get("highway", None),
            "name": tags.get("name", None),
            "geometry": geom,
        })

    gdf = gpd.GeoDataFrame(features, crs="EPSG:4326")
    return gdf


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading ROI from {ROI_GEOJSON_PATH} ...")
    bbox, roi_polygon = load_roi(ROI_GEOJSON_PATH)
    print(f"ROI bbox (south, west, north, east): {bbox}")

    for year in YEARS:
        out_path = os.path.join(OUTPUT_DIR, f"hanoi_roads_{year}.geojson")

        if os.path.exists(out_path):
            print(f"Skipping {year}, already exists: {out_path}")
            continue

        gdf = fetch_roads_for_year(year, bbox)

        if CLIP_TO_EXACT_ROI and len(gdf) > 0:
            before = len(gdf)
            gdf = gdf[gdf.intersects(roi_polygon)].copy()
            print(f"Clipped to exact ROI: {before} -> {len(gdf)} segments")

        gdf.to_file(out_path, driver="GeoJSON")
        print(f"Saved {len(gdf)} road segments -> {out_path}")

        time.sleep(5)

    print("\nDone. One GeoJSON per year saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()