import glob
import os
import rasterio

RASTER_DIRS = [
    "../../data/sentinel1_stacked",
    "../../data/sentinel2_processed",
    "../../data/final_labels",
]

PATCH_SIZE = 128


def describe_tiling(path: str):
    with rasterio.open(path) as src:
        block_h, block_w = src.block_shapes[0]
        return {
            "tiled": bool(src.profile.get("tiled", False)),
            "block_h": block_h,
            "block_w": block_w,
            "width": src.width,
            "compress": src.profile.get("compress"),
            "dtype": src.dtypes[0],
        }


def read_amplification(info: dict):
    rows = max(info["block_h"], PATCH_SIZE)
    cols = max(info["block_w"], PATCH_SIZE)
    return rows * cols / (PATCH_SIZE * PATCH_SIZE)


def main():
    for directory in RASTER_DIRS:
        paths = sorted(glob.glob(os.path.join(directory, "*.tif")))

        if not paths:
            print(f"{directory}: no rasters found")
            continue

        info = describe_tiling(paths[0])
        amplification = read_amplification(info)

        print(f"{directory}: {len(paths)} files, sample {os.path.basename(paths[0])}")
        print(f"tiled={info['tiled']} block={info['block_h']}x{info['block_w']} "
              f"compress={info['compress']} dtype={info['dtype']}")
        print(f"A {PATCH_SIZE}x{PATCH_SIZE} window costs {amplification:.1f}x its own pixels to decode")

        if not info["tiled"] or info["block_w"] >= info["width"]:
            print("Striped, retile this directory before training")
        elif amplification > 4.0:
            print("Tiled but blocks are large relative to the patch, retiling would still help")
        else:
            print("Fine as is")


if __name__ == "__main__":
    main()
