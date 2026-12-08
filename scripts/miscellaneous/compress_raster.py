import os
import glob
import numpy as np
import rasterio

from rasterio.io import MemoryFile
from rasterio.shutil import copy as rio_copy

SOURCE_ROOT = "data/sentinel2_inference"
TARGET_ROOT = "data/sentinel2_inference_compressed"
ZSTD_LEVEL = 9
DEFLATE_LEVEL = 9
BLOCK_SIZE = 512
FLOAT_PREDICTOR = 3
INT_PREDICTOR = 2
FLOAT_DTYPES = ("float16", "float32", "float64")
DELETE_SOURCE = False


def codec_available(name: str) -> bool:
    profile = {"driver": "GTiff", "width": 16, "height": 16, "count": 1,
               "dtype": "float32", "compress": name}
    try:
        with MemoryFile() as memfile:
            with memfile.open(**profile) as dst:
                dst.write(np.zeros((16, 16), dtype=np.float32), 1)
    except Exception as exc:
        print(f"codec:{name}:unavailable:{exc}")
        return False
    return True


def select_codec() -> tuple:
    if codec_available("ZSTD"):
        return "ZSTD", {"zstd_level": ZSTD_LEVEL}
    return "DEFLATE", {"zlevel": DEFLATE_LEVEL}


def pick_predictor(dtype: str) -> int:
    if dtype in FLOAT_DTYPES:
        return FLOAT_PREDICTOR
    return INT_PREDICTOR


def creation_options(dtype: str, codec: str, level: dict) -> dict:
    options = {
        "driver": "GTiff",
        "compress": codec,
        "predictor": pick_predictor(dtype),
        "tiled": True,
        "blockxsize": BLOCK_SIZE,
        "blockysize": BLOCK_SIZE,
        "bigtiff": "IF_SAFER",
        "num_threads": "ALL_CPUS",
    }
    options.update(level)
    return options


def arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype.kind == "f":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def verify_identical(src_path: str, dst_path: str) -> bool:
    with rasterio.open(src_path) as src, rasterio.open(dst_path) as dst:
        if src.count != dst.count or src.shape != dst.shape:
            return False
        if src.transform != dst.transform or src.crs != dst.crs:
            return False
        if src.dtypes != dst.dtypes or src.descriptions != dst.descriptions:
            return False
        if src.nodatavals != dst.nodatavals:
            return False
        for band in range(1, src.count + 1):
            if not arrays_equal(src.read(band), dst.read(band)):
                return False
    return True


def compress_one(src_path: str, dst_path: str, codec: str, level: dict) -> tuple:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with rasterio.open(src_path) as src:
        dtype = src.dtypes[0]
    rio_copy(src_path, dst_path, **creation_options(dtype, codec, level))
    if not verify_identical(src_path, dst_path):
        os.remove(dst_path)
        raise RuntimeError(f"mismatch:{src_path}")
    return os.path.getsize(src_path), os.path.getsize(dst_path)


def main():
    codec, level = select_codec()
    print(f"codec:{codec}")
    paths = sorted(glob.glob(os.path.join(SOURCE_ROOT, "**", "*.tif"), recursive=True))
    print(f"found:{len(paths)}")
    total_src, total_dst = 0, 0
    for src_path in paths:
        relative = os.path.relpath(src_path, SOURCE_ROOT)
        dst_path = os.path.join(TARGET_ROOT, relative)
        if os.path.exists(dst_path):
            print(f"skip:{relative}")
            continue
        src_size, dst_size = compress_one(src_path, dst_path, codec, level)
        total_src += src_size
        total_dst += dst_size
        print(f"{relative}:{src_size / 1e6:.1f}MB:{dst_size / 1e6:.1f}MB:{src_size / dst_size:.2f}x")
        if DELETE_SOURCE:
            os.remove(src_path)
    if total_src:
        print(f"total:{total_src / 1e9:.1f}GB:{total_dst / 1e9:.1f}GB:{total_src / total_dst:.2f}x")
    print("done")


if __name__ == "__main__":
    main()