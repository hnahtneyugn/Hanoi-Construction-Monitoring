import rasterio
from rasterio.warp import transform
import pandas as pd
import os
import glob

reference_points = [
    {"name": "flower_1","lat": 21.152231, "lon": 105.838576, "label": "agri"},
    {"name": "flower_2","lat": 21.151980, "lon": 105.838954, "label": "agri"},
    {"name": "thach_that_1", "lat": 21.073934, "lon": 105.562430, "label": "agri"},
    {"name": "thach_that_2", "lat": 21.074714, "lon": 105.562107, "label": "agri"},
    {"name": "phuc_thinh_1", "lat": 21.146763, "lon": 105.841395, "label": "agri"},
    {"name": "thuong_tin_1", "lat": 20.871243, "lon": 105.855330, "label": "agri"},
    {"name": "gia_lam_1", "lat": 21.0300, "lon": 105.9500, "label": "agri"},
    {"name": "gia_lam_2", "lat": 21.016732, "lon": 105.959614, "label": "agri"},
    {"name": "hat_mon_1", "lat": 21.076773, "lon": 105.603260, "label": "agri"},
    {"name": "tay_phuong_1", "lat": 21.042130, "lon": 105.593764, "label": "agri"},
    {"name": "construction_site_1","lat": 21.024429, "lon": 105.820193, "label": "construction"},
    {"name": "construction_site_2","lat": 20.9950, "lon": 105.8100, "label": "construction"},
    {"name": "construction_site_3","lat": 21.023495, "lon": 105.819549, "label": "construction"},
    {"name": "construction_site_4","lat": 21.026033, "lon": 105.819933, "label": "construction"},
    {"name": "construction_site_5","lat": 21.022401, "lon": 105.822225, "label": "construction"},
    {"name": "construction_site_6","lat": 21.020990, "lon": 105.825360, "label": "construction"},
    {"name": "construction_site_7","lat": 21.009464, "lon": 105.824765, "label": "construction"},
    {"name": "construction_site_8","lat": 20.998203, "lon": 105.803906, "label": "construction"},
    {"name": "construction_site_9","lat": 20.997109, "lon": 105.801738, "label": "construction"},
    {"name": "construction_site_10","lat": 20.982924, "lon": 105.788734, "label": "construction"}
]

CSV_PATH = "../../hanoi_assets/sar_threshold_calibration.csv"
SAR_DIR = "../../data/sentinel1_fused"

def sample_data(sar_files: list) -> list:
    lons = [p["lon"] for p in reference_points]
    lats = [p["lat"] for p in reference_points]
    xs, ys = transform("EPSG:4326", "EPSG:32648", lons, lats)  # reproject lon/lat -> raster CRS

    for p, x, y in zip(reference_points, xs, ys):
        p["x"] = x
        p["y"] = y

    records = []
    for f in sar_files:
        month_label = os.path.splitext(os.path.basename(f))[0]
        with rasterio.open(f) as src:
            coords = [(p["x"], p["y"]) for p in reference_points]  # use reprojected coords now
            samples = src.sample(coords, indexes=1)
            for point, val in zip(reference_points, samples):
                records.append({
                    "month": month_label,
                    "point": point["name"],
                    "label": point["label"],
                    "vv_db": val[0]
                })

    return records

def write_result(records: list, csv_path: str) -> pd.DataFrame:
    df = pd.DataFrame(records)
    print(df["vv_db"].isna().sum(), "out of", len(df), "samples are NaN")  # sanity check (should print 0)
    df.to_csv(csv_path, index=False)

    return df

def summarize(df: pd.DataFrame) -> None:
    summary = df.groupby("label")["vv_db"].describe(percentiles=[0.1, 0.5, 0.9])
    print(summary)

# Check volatility (month-to-month stability) per point.
def check_volatility(df: pd.DataFrame) -> None:
    volatility = df.groupby(["point", "label"])["vv_db"].std().reset_index()
    volatility.columns = ["point", "label", "vv_std_across_months"]
    print(volatility.groupby("label")["vv_std_across_months"].describe())

def main():
    sar_files = sorted(glob.glob(os.path.join(SAR_DIR, "*.tif")))  # expects one file per month
    records = sample_data(sar_files=sar_files)
    df = write_result(records=records, csv_path=CSV_PATH)

    summarize(df=df)
    check_volatility(df=df)

if __name__ == "__main__":
    main()