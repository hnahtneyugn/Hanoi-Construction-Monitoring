import ee
import geopandas as gpd
import geemap

# Initialize GEE
ee.Authenticate()
ee.Initialize(project='thesis12-507117')

BANDS_TO_EXPORT = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'clear_mask']
GEOMETRY_FILE_PATH = '../../hanoi_assets/Hanoi_Admin_Borders.geojson'
EXPORT_FOLDER = 'Hanoi_Sentinel2_Monthly_V2'


def get_geometry_file(file_path: str) -> ee.Geometry:
    gdf = gpd.read_file(file_path)
    return geemap.gdf_to_ee(gdf=gdf).geometry()


def process_s2_image(image: ee.Image) -> ee.Image:
    qa = image.select('QA60')

    # Bits 10 and 11 are clouds and cirrus, respectively
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11

    # Binary mask: 1 = Clear, 0 = Cloudy / Cirrus
    clear_mask = (
        qa.bitwiseAnd(cloud_bit_mask).eq(0)
        .And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
        .rename('clear_mask')
    )

    # Select 6 optical bands and scale reflectance (DN / 10000)
    optical = image.select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])

    # Actually mask out cloudy/cirrus pixels BEFORE compositing, so .median()
    # excludes them instead of blending contaminated values into the result
    optical_masked = optical.updateMask(clear_mask).divide(10000)

    # Attach the binary mask as the 7th band and cast everything to Float32
    processed = optical_masked.addBands(clear_mask).toFloat()
    return processed.copyProperties(image, image.propertyNames())

def export_monthly_sentinel2(start_year: int, end_year: int, roi, export_folder: str):
    s2_collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(roi)
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80))
        .map(process_s2_image)
    )

    task_count = 0

    for year in range(start_year, end_year + 1):
        for month in range(7, 13):
            start_date = ee.Date.fromYMD(year, month, 1)
            end_date = start_date.advance(1, 'month')

            # Filter for the specific month and compute the median composite
            monthly_collection = s2_collection.filterDate(start_date, end_date)
            monthly_composite = monthly_collection.median().clip(roi)
            
            file_name = f"S2_{year}_{month:02d}"

            # Prepare Float32 image with selected bands
            export_image = monthly_composite.select(BANDS_TO_EXPORT).toFloat()

            # Create Drive Export Task
            task = ee.batch.Export.image.toDrive(
                image=export_image,
                description=f"Export_{file_name}",
                folder=export_folder,
                fileNamePrefix=file_name,
                region=roi,
                scale=10,
                crs='EPSG:32648',
                maxPixels=1e13,
                fileFormat='GeoTIFF',
                formatOptions={
                    'cloudOptimized': True
                }
            )

            # Start asynchronous task in GEE backend
            task.start()
            task_count += 1
            print(f"Submitted task [{task_count}]: {file_name}")

    print(f"\nAll {task_count} export tasks successfully submitted to Google Earth Engine.")


def main():
    hanoi_roi = get_geometry_file(GEOMETRY_FILE_PATH)
    
    # Run export for the 2018-2025 timeframe (96 monthly composites)
    export_monthly_sentinel2(
        start_year=2025,
        end_year=2025,
        roi=hanoi_roi,
        export_folder=EXPORT_FOLDER
    )


if __name__ == "__main__":
    main()