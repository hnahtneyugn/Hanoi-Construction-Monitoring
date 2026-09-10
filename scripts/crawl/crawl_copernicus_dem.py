import ee
import geopandas as gpd
import geemap

ee.Initialize(project='groundtruth-labels')

GEOMETRY_FILE_PATH = '../../hanoi_assets/Hanoi_Admin_Borders.geojson'
EXPORT_FOLDER = 'Hanoi_Copernicus_DEM'
FILE_NAME = 'Hanoi_DEM_GLO30'


def get_geometry_file(file_path: str):
    gdf = gpd.read_file(file_path)
    return geemap.gdf_to_ee(gdf=gdf).geometry()


def export_dem(roi, export_folder: str, file_name: str):
    collection = ee.ImageCollection('COPERNICUS/DEM/GLO30_2024_1')
    native_proj = collection.first().projection()

    dem = collection.mosaic().setDefaultProjection(native_proj).select('DEM').clip(roi)

    task = ee.batch.Export.image.toDrive(
        image=dem.toFloat(),
        description=f"Export_{file_name}",
        folder=export_folder,
        fileNamePrefix=file_name,
        region=roi,
        scale=30,
        crs='EPSG:32648',
        maxPixels=1e13,
        fileFormat='GeoTIFF',
        formatOptions={
            'cloudOptimized': True
        }
    )

    task.start()
    print(f"Submitted task: {file_name}")


def main():
    hanoi_roi = get_geometry_file(GEOMETRY_FILE_PATH)
    export_dem(roi=hanoi_roi, export_folder=EXPORT_FOLDER, file_name=FILE_NAME)


if __name__ == "__main__":
    main()