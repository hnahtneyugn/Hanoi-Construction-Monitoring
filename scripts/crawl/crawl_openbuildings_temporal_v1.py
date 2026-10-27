import ee
import geopandas as gpd
import geemap

# Initialize GEE
ee.Initialize(project='groundtruth-labels')

BANDS_TO_EXPORT = ['building_fractional_count', 'building_height', 'building_presence']
GEOMETRY_FILE_PATH = '../../hanoi_assets/Hanoi_Admin_Borders.geojson'
EXPORT_FOLDER = 'Hanoi_OpenBuildings_Temporal_V1_4m'
EXPORT_YEARS = [2018, 2019, 2020, 2021, 2022, 2023]

def get_geometry_file(file_path: str):
    gdf = gpd.read_file(file_path)
    return geemap.gdf_to_ee(gdf=gdf).geometry()


def export_annual_openbuildings(export_years: list, roi, export_folder: str):
    # Export Open Buildings Temporal V1 data for selected years
    openbuildings_collection = ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")

    task_count = 0

    for year in export_years:
        start_date = ee.Date.fromYMD(year, 1, 1)
        end_date = start_date.advance(1, 'year')

        yearly_mosaic = (
            openbuildings_collection
            .filterDate(start_date, end_date)
            .filterBounds(roi)
            .mosaic()
            .clip(roi)
        )

        file_name = f"OpenBuildingsV1_{year}"

        # Prepare Float32 image with selected bands
        export_image = yearly_mosaic.select(BANDS_TO_EXPORT).toFloat()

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
    export_annual_openbuildings(
        export_years = EXPORT_YEARS,
        roi=hanoi_roi,
        export_folder=EXPORT_FOLDER
    )


if __name__ == "__main__":
    main()