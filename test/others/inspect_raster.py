import os
import argparse
import numpy as np
import rasterio

from rasterio.windows import Window

STRIPE_ROWS = 512
UNIQUE_LIMIT = 32
INTEGER_KINDS = ("i", "u")


def stripes(height):
    for row in range(0, height, STRIPE_ROWS):
        yield row, min(STRIPE_ROWS, height - row)


def clean(values, nodata):
    finite = values[np.isfinite(values)]
    if nodata is None or not np.isfinite(nodata):
        return finite
    return finite[finite != nodata]


def accumulate_band(src, band, nodata):
    minimum = np.inf
    maximum = -np.inf
    total = 0.0
    count = 0
    valid = 0
    invalid = 0
    uniques = set()
    overflowed = False
    for row, rows in stripes(src.height):
        window = Window(0, row, src.width, rows)
        raw = src.read(band, window=window).astype(np.float64)
        values = clean(raw, nodata)
        invalid += raw.size - values.size
        valid += values.size
        if values.size == 0:
            continue
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
        total += float(values.sum())
        count += values.size
        if not overflowed:
            uniques.update(np.unique(values).tolist())
            if len(uniques) > UNIQUE_LIMIT:
                overflowed = True
                uniques = set()
    mean = total / count if count else float("nan")
    return {
        "min": minimum if count else float("nan"),
        "max": maximum if count else float("nan"),
        "mean": mean,
        "valid": valid,
        "invalid": invalid,
        "uniques": sorted(uniques) if not overflowed else None,
    }


def report_profile(src, path):
    print(f"path={path}")
    print(f"driver={src.driver}_crs={src.crs}_width={src.width}_height={src.height}_bands={src.count}")
    print(f"dtypes={src.dtypes}_nodata={src.nodata}")
    print(f"transform_origin=({src.transform.c},{src.transform.f})_pixel=({src.transform.a},{-src.transform.e})")


def report_band(index, description, dtype, stats):
    name = description if description else "unnamed"
    print(
        f"band{index}_name={name}_dtype={dtype}_"
        f"min={stats['min']:.6g}_max={stats['max']:.6g}_mean={stats['mean']:.6g}_"
        f"valid={stats['valid']:,}_invalid={stats['invalid']:,}"
    )
    if stats["uniques"] is not None:
        formatted = ",".join(f"{value:g}" for value in stats["uniques"])
        print(f"band{index}_unique={formatted}")


def inspect(path):
    with rasterio.open(path) as src:
        report_profile(src, path)
        for index in range(1, src.count + 1):
            stats = accumulate_band(src, index, src.nodata)
            report_band(index, src.descriptions[index - 1], src.dtypes[index - 1], stats)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    return parser.parse_args()


def main():
    for path in parse_args().paths:
        if not os.path.exists(path):
            print(f"missing={path}")
            continue
        inspect(path)


if __name__ == "__main__":
    main()