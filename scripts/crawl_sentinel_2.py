import ee
import geemap
import os
import datetime
import geopandas as gpd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MAIN_DIR = BASE_DIR / "../data/sentinel_2"

TIME_START, TIME_END = "2020-01-01", "2020-01-30"
GEOMETRY_FILE_PATH = '../Hanoi_Admin_Borders.geojson'
BANDS_LIST = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']

os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(MAIN_DIR, exist_ok=True)

ee.Authenticate()
ee.Initialize(project='gen-lang-client-0292822679')


# Get Hanoi geometry from geojson file
def get_geometry_file(file):
    gdf = gpd.read_file(file)
    area_of_interest = geemap.gdf_to_ee(gdf=gdf)

    return area_of_interest


def get_dataset(geometry_file_path: str):

    # Mask cloud in Sentinel-2
    def maskS2clouds(image):
        qa = image.select('QA60')

        cloudBitMask = 1 << 10
        cirrusBitMask = 1 << 11
        mask = qa.bitwiseAnd(cloudBitMask).eq(0).And(qa.bitwiseAnd(cirrusBitMask).eq(0))

        return image.updateMask(mask).divide(10000)

    area_of_interest = get_geometry_file(geometry_file_path)
    hanoi_geometry = area_of_interest.geometry()

    dataset = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
                .filterDate(TIME_START, TIME_END) \
                .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',20)) \
                .filter(ee.Filter.bounds(hanoi_geometry)) \
                .select(BANDS_LIST) \
                .map(maskS2clouds)

    print('Dataset size:', dataset.size())
    print('Dataset info:', dataset.getInfo())
    
    return dataset, hanoi_geometry


def download_image(image_list, geometry_polygon):
    for i in range(image_list.size()):
        image_object = ee.Image(image_list.get(i))
        date_str = ee.Date(image_object.get('system:time_start')).format('YYYY-MM-dd').getInfo()
        geemap.ee_export_image(image_object, filename=f"S2_{date_str}.tif", scale=10, region=geometry_polygon, format='GEO_TIFF')


def main():
    dataset, hanoi_geometry = get_dataset(GEOMETRY_FILE_PATH)
    download_image(dataset.toList(dataset.size()), hanoi_geometry)


if __name__ == "__main__":
    main()