import os
import glob
import rasterio
import numpy as np

BASE_DIR = "../../data/open_buildings_temporal_v1_cleaned"
GBA_HEIGHT_TIF = "../../data/gba/gba_height_hanoi.tif"
TARGET_DIR = "../../data/open_buildings_classified"

HEIGHT_BAND = 2
PRESENCE_BAND = 3

CLASS2_HEIGHT_THRESHOLD = 30.0

NODATA_VAL = 0
CLASS1_VAL = 1
CLASS2_VAL = 2

def classify_year(cleaned_tif: str, gba_height: np.ndarray, out_path: str):
    with rasterio.open(cleaned_tif) as src:
        profile = src.profile
        ob_height = src.read(HEIGHT_BAND).astype(np.float32)
        presence = src.read(PRESENCE_BAND).astype(np.float32)

    is_building_pixel = ~np.isnan(presence) & (presence > 0)

    has_gba = ~np.isnan(gba_height)
    final_height = np.where(has_gba, gba_height, ob_height)

    classified = np.full(presence.shape, NODATA_VAL, dtype=np.float32)
    classified[is_building_pixel] = CLASS1_VAL
    classified[is_building_pixel & (final_height >= CLASS2_HEIGHT_THRESHOLD)] = CLASS2_VAL

    height_out = np.where(is_building_pixel, final_height, np.nan).astype(np.float32)

    profile.update(count=2, dtype="float32", nodata=np.nan)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(classified, 1)
        dst.write(height_out, 2)
        dst.set_band_description(1, "building_class")
        dst.set_band_description(2, "final_height")

    total = int(is_building_pixel.sum())
    class2 = int((classified == CLASS2_VAL).sum())
    class1 = total - class2
    used_gba = int((is_building_pixel & has_gba).sum())
    print(f"Building pixels: {total:,} | used GBA height: {used_gba:,} ({used_gba/max(total,1):.1%}) | "
          f"Class 1: {class1:,} ({class1/max(total,1):.1%}) | Class 2: {class2:,} ({class2/max(total,1):.1%})")


def main():
    os.makedirs(TARGET_DIR, exist_ok=True)

    with rasterio.open(GBA_HEIGHT_TIF) as src:
        gba_height = src.read(1).astype(np.float32)

    files = sorted(glob.glob(os.path.join(BASE_DIR, "*.tif")))
    print(f"Found {len(files)} cleaned Open Buildings files.")

    for cleaned_tif in files:
        basename = os.path.basename(cleaned_tif)
        print(f"Processing {basename}...")
        out_path = os.path.join(TARGET_DIR, basename.replace("_cleaned.tif", "_classified.tif"))
        classify_year(cleaned_tif, gba_height, out_path)
        print(f"Saved to {out_path}")

    print("Done")

if __name__ == "__main__":
    main()