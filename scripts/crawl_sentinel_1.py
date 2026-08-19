import ee
import geopandas as gpd
import geemap

# Initialize GEE
ee.Initialize(project='gen-lang-client-0292822679')

BANDS_TO_EXPORT = ['VV', 'VH', 'VV/VH']
GEOMETRY_FILE_PATH = '../hanoi_assets/Hanoi_Admin_Borders.geojson'
EXPORT_FOLDER = 'Hanoi_Sentinel1_Monthly'


def get_geometry_file(file_path: str):
    gdf = gpd.read_file(file_path)
    return geemap.gdf_to_ee(gdf=gdf).geometry()


def export_monthly_sentinel1(start_year: int, end_year: int, roi, export_folder: str):
    s1_collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(roi)
        .filter(ee.Filter.eq('transmitterReceiverPolarisation', ['VV', 'VH']))
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
    )

    task_count = 0

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            start_date = ee.Date.fromYMD(year, month, 1)
            end_date = start_date.advance(1, 'month')

            # Filter for the specific month and compute the median composite
            monthly_collection = s1_collection.filterDate(start_date, end_date)
            monthly_composite = monthly_collection.mean().clip(roi)

            # Create a new band VV / VH
            vv_vh_expression = 'b("VV") / b("VH")'
            vv_vh_img = monthly_composite.expression(vv_vh_expression).rename('VV/VH')
            monthly_composite = monthly_composite.addBands(vv_vh_img)

            file_name = f"S1_{year}_{month:02d}"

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

    print(f"\nAll {task_count} export tasks successfully submitted to Google Drive.")


def main():
    hanoi_roi = get_geometry_file(GEOMETRY_FILE_PATH)
    
    # Run export for the 2018-2025 timeframe (96 monthly composites)
    export_monthly_sentinel1(
        start_year=2018,
        end_year=2025,
        roi=hanoi_roi,
        export_folder=EXPORT_FOLDER
    )


if __name__ == "__main__":
    main()