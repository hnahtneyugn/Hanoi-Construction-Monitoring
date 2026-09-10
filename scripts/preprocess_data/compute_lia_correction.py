import os
import re
import numpy as np
import rasterio

DEM_TIF = "../../data/copernicus_dem/Hanoi_DEM_10m.tif"
SENTINEL1_RAW_DIR = "../../data/sentinel1"
TARGET_DIR = "../../data/sentinel1_lia_corrected"

VV_BAND = 1
VH_BAND = 2
ANGLE_BAND = 4

REFERENCE_ANGLE_DEG = 40.0

FILENAME_RE = re.compile(r"S1_(\d{4})_(\d{2})_(ASC|DESC)\.tif$")

def load_dem(dem_path: str):
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float64)
        transform = src.transform
        pixel_size_x = transform.a
        pixel_size_y = -transform.e  # e is negative for north-up rasters
    return dem, pixel_size_x, pixel_size_y


def compute_slope_aspect(dem: np.ndarray, px: float, py: float):
    """
    Simple central-difference slope/aspect on the 10 m grid.
    dem is assumed already on the same grid/CRS as the S1 rasters
    """
    dzdy, dzdx = np.gradient(dem, py, px)  # note: np.gradient(f, dy, dx) -> (d/drow, d/dcol)

    slope_rad = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))
    slope_deg = np.degrees(slope_rad)

    # aspect: compass bearing (0=N, 90=E, clockwise), downslope direction
    # math convention atan2(dx, -dy) gives bearing from north for north-up grid
    aspect_deg = np.degrees(np.arctan2(dzdx, -dzdy))
    aspect_deg = (450.0 - aspect_deg) % 360.0  # flip to compass, downslope-facing

    return slope_deg, aspect_deg


def estimate_look_azimuth(angle_band: np.ndarray, px: float, py: float):
    """
    Approximate the SAR range/look azimuth from the spatial gradient of the
    incidence angle band itself (angle increases from near-range to
    far-range across the swath) — avoids needing exact platform heading
    metadata, which GEE doesn't expose per-scene.
    """
    dady, dadx = np.gradient(angle_band, py, px)
    azimuth_deg = np.degrees(np.arctan2(dadx, -dady)) % 360.0
    return azimuth_deg


def compute_lia_deg(slope_deg, aspect_deg, incidence_deg, look_azimuth_deg):
    slope = np.radians(slope_deg)
    aspect = np.radians(aspect_deg)
    theta = np.radians(incidence_deg)
    alpha = np.radians(look_azimuth_deg)

    cos_lia = (
        np.cos(slope) * np.cos(theta)
        + np.sin(slope) * np.sin(theta) * np.cos(aspect - alpha)
    )
    cos_lia = np.clip(cos_lia, -1.0, 1.0)
    lia_deg = np.degrees(np.arccos(cos_lia))
    return lia_deg


def correct_backscatter_db(sigma0_db: np.ndarray, lia_deg: np.ndarray, ref_deg: float):
    sigma0_linear = 10.0 ** (sigma0_db / 10.0)
    lia_rad = np.radians(lia_deg)
    ref_rad = np.radians(ref_deg)

    with np.errstate(invalid="ignore", divide="ignore"):
        corrected_linear = sigma0_linear * (np.cos(ref_rad) / np.cos(lia_rad))

    corrected_db = 10.0 * np.log10(corrected_linear)
    return corrected_db.astype(np.float32)


def process_file(s1_path: str, dem: np.ndarray, slope_deg: np.ndarray,
                  aspect_deg: np.ndarray, px: float, py: float, out_path: str):
    with rasterio.open(s1_path) as src:
        profile = src.profile
        vv_db = src.read(VV_BAND).astype(np.float64)
        vh_db = src.read(VH_BAND).astype(np.float64)
        incidence_deg = src.read(ANGLE_BAND).astype(np.float64)

    if incidence_deg.shape != dem.shape:
        raise ValueError(
            f"Grid mismatch: S1 file {s1_path} shape {incidence_deg.shape} "
            f"!= DEM shape {dem.shape}. Reproject/resample first."
        )

    look_azimuth_deg = estimate_look_azimuth(incidence_deg, px, py)
    lia_deg = compute_lia_deg(slope_deg, aspect_deg, incidence_deg, look_azimuth_deg)

    # mask out near-grazing / shadow-prone geometry where the correction
    # factor is unstable (LIA close to 90 deg)
    unstable = lia_deg >= 85

    vv_corrected = correct_backscatter_db(vv_db, lia_deg, REFERENCE_ANGLE_DEG)
    vh_corrected = correct_backscatter_db(vh_db, lia_deg, REFERENCE_ANGLE_DEG)
    vv_corrected[unstable] = np.nan
    vh_corrected[unstable] = np.nan

    profile.update(count=3, dtype="float32", nodata=np.nan)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(vv_corrected, 1)
        dst.write(vh_corrected, 2)
        dst.write(incidence_deg.astype(np.float32), 3)  # passthrough, useful downstream
        dst.set_band_description(1, "VV_lia_corrected")
        dst.set_band_description(2, "VH_lia_corrected")
        dst.set_band_description(3, "incidence_angle_deg")

    n_unstable = int(unstable.sum())
    print(f"LIA range: {np.nanmin(lia_deg):.1f}-{np.nanmax(lia_deg):.1f} deg | "
          f"Masked (>=85 deg): {n_unstable:,} px")


def main():
    os.makedirs(TARGET_DIR, exist_ok=True)

    dem, px, py = load_dem(DEM_TIF)
    slope_deg, aspect_deg = compute_slope_aspect(dem, px, py)
    print(f"Slope: mean {np.nanmean(slope_deg):.2f} deg, max {np.nanmax(slope_deg):.2f} deg")

    files = sorted(f for f in os.listdir(SENTINEL1_RAW_DIR) if f.endswith(".tif"))
    print(f"Found {len(files)} per-orbit raw S1 files.")

    for filename in files:
        match = FILENAME_RE.match(filename)
        if not match:
            print(f"Skipping unrecognized filename: {filename}")
            continue

        year, month, orbit = match.groups()
        in_path = os.path.join(SENTINEL1_RAW_DIR, filename)
        out_name = f"S1_{year}_{month}_{orbit}_corrected.tif"
        out_path = os.path.join(TARGET_DIR, out_name)

        print(f"Correcting {filename} ...")
        process_file(in_path, dem, slope_deg, aspect_deg, px, py, out_path)
        print(f"Saved to {out_path}")

    print("Done")


if __name__ == "__main__":
    main()