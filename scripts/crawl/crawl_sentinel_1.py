import ee
import geopandas as gpd
import geemap

ee.Initialize(project='groundtruth-labels')

# 1. Added 'angle' to the final export list
BANDS_TO_EXPORT = ['VV', 'VH', 'VV_VH_ratio_dB', 'angle']
GEOMETRY_FILE_PATH = '../../hanoi_assets/Hanoi_Admin_Borders.geojson'
EXPORT_FOLDER = 'Hanoi_Sentinel1_Monthly_V3'

def get_geometry_file(file_path: str) -> ee.Geometry:
    gdf = gpd.read_file(file_path)
    return geemap.gdf_to_ee(gdf=gdf).geometry()


def db_to_linear(band_img: ee.Image, band_name: str) -> ee.Image:
    return ee.Image(10).pow(band_img.select(band_name).divide(10)).rename(band_name + '_lin')


def linear_to_db(band_img: ee.Image, out_name: str) -> ee.Image:
    return band_img.log10().multiply(10).rename(out_name)


def process_monthly_composite(monthly_collection: ee.ImageCollection) -> ee.Image:

    def add_linear_bands(img):
        vv_lin = db_to_linear(img, 'VV')
        vh_lin = db_to_linear(img, 'VH')
        return img.addBands([vv_lin, vh_lin])

    collection_with_linear = monthly_collection.map(add_linear_bands)

    # average in LINEAR space
    mean_linear = collection_with_linear.select(['VV_lin', 'VH_lin']).mean()
    
    # 2. Average the angle band (already in degrees, no conversion needed)
    mean_angle = collection_with_linear.select('angle').mean()

    # ratio in linear space
    ratio_linear = mean_linear.select('VV_lin').divide(mean_linear.select('VH_lin'))

    # convert everything back to dB for the model
    vv_db = linear_to_db(mean_linear.select('VV_lin'), 'VV')
    vh_db = linear_to_db(mean_linear.select('VH_lin'), 'VH')
    ratio_db = linear_to_db(ratio_linear, 'VV_VH_ratio_dB')

    # 3. Append the mean_angle band before returning
    return vv_db.addBands(vh_db).addBands(ratio_db).addBands(mean_angle)


def export_monthly_sentinel1(start_year: int, end_year: int, roi, export_folder: str):
    base_collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(roi)
        .filter(ee.Filter.eq('transmitterReceiverPolarisation', ['VV', 'VH']))
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
    )

    orbit_directions = ['ASCENDING', 'DESCENDING']
    task_count = 0

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            start_date = ee.Date.fromYMD(year, month, 1)
            end_date = start_date.advance(1, 'month')

            for orbit in orbit_directions:
                orbit_collection = (
                    base_collection
                    .filter(ee.Filter.eq('orbitProperties_pass', orbit))
                    .filterDate(start_date, end_date)
                )

                composite = process_monthly_composite(orbit_collection).clip(roi)

                orbit_tag = 'ASC' if orbit == 'ASCENDING' else 'DESC'
                file_name = f"S1_{year}_{month:02d}_{orbit_tag}"

                export_image = composite.select(BANDS_TO_EXPORT).toFloat()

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
                    formatOptions={'cloudOptimized': True}
                )

                task.start()
                task_count += 1
                print(f"Submitted task [{task_count}]: {file_name}")

    print(f"\nAll {task_count} export tasks successfully submitted to Google Earth Engine.")


def main():
    hanoi_roi = get_geometry_file(GEOMETRY_FILE_PATH)

    export_monthly_sentinel1(
        start_year=2018,
        end_year=2025,
        roi=hanoi_roi,
        export_folder=EXPORT_FOLDER
    )


if __name__ == "__main__":
    main()