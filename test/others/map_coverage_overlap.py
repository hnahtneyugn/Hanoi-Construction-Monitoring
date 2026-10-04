import argparse
import os
import sys

import numpy as np
import pandas as pd
import rasterio

from rasterio.windows import Window

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "data"))
LABEL_DIR = os.path.join(DATA_DIR, "final_labels")
S1_DIR = os.path.join(DATA_DIR, "sentinel1_stacked")
PHASE3_DIR = os.path.join(DATA_DIR, "phase3")
LABEL_PATTERN = "label_{year}.tif"
S1_PATTERN = "S1_stacked_{year}_{month:02d}.tif"
LABEL_BAND_CLASS = 1
BAND_VV_ASC = 1
BAND_VH_ASC = 2
BAND_VV_DESC = 3
BAND_VH_DESC = 4
YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
LABEL_MONTH = 12
STRIPE_ROWS = 1024
CODE_NEITHER = 0
CODE_BOTH = 1
CODE_S1_ONLY = 2
CODE_LABEL_ONLY = 3
OVERLAP_CSV = "coverage_overlap.csv"
ORBIT_CSV = "coverage_orbit.csv"
MAP_PATTERN = "coverage_overlap_{year}.tif"


def parse_args():
    p = argparse.ArgumentParser(description="S1 versus label valid-pixel overlap")
    p.add_argument("--years", type=int, nargs="+", default=YEARS)
    p.add_argument("--roi-raster", default=None,
                   help="raster whose nonzero band 1 defines the ROI; "
                        "without it the ROI falls back to the label union, "
                        "which makes s1_only zero by construction")
    p.add_argument("--s1-rule", choices=["both", "any"], default="both",
                   help="both: VV_asc and VV_desc must be finite, matching a plain "
                        "linear mean; any: either orbit suffices, matching a nanmean")
    p.add_argument("--write-map", action="store_true",
                   help="also write a per-year categorical overlap raster")
    p.add_argument("--stripe-rows", type=int, default=STRIPE_ROWS)
    p.add_argument("--out-dir", default=PHASE3_DIR)
    return p.parse_args()


def label_path(year):
    return os.path.join(LABEL_DIR, LABEL_PATTERN.format(year=year))


def s1_path(year, month):
    return os.path.join(S1_DIR, S1_PATTERN.format(year=year, month=month))


def require(path):
    if not os.path.exists(path):
        print("missing:" + path)
        sys.exit(1)
    return path


def iter_stripes(height, width, stripe_rows):
    for row_off in range(0, height, stripe_rows):
        rows = min(stripe_rows, height - row_off)
        yield Window(0, row_off, width, rows)


def read_label_valid(src, window):
    # band 1 only, and never masked=True: nodata=0 is dataset-wide in rasterio,
    # correct for band 1 where 0 is outside-ROI but wrong for band 2
    band = src.read(LABEL_BAND_CLASS, window=window)
    return band != 0


def read_orbit_valid(src, window):
    vv_asc = src.read(BAND_VV_ASC, window=window)
    vv_desc = src.read(BAND_VV_DESC, window=window)
    return np.isfinite(vv_asc), np.isfinite(vv_desc)


def combine_orbits(asc_valid, desc_valid, rule):
    if rule == "both":
        return asc_valid & desc_valid
    return asc_valid | desc_valid


def read_roi(src, window):
    band = src.read(1, window=window)
    valid = band != 0
    if np.issubdtype(band.dtype, np.floating):
        valid &= np.isfinite(band)
    return valid


class MaskStats:
    """Pixel count plus centroid accumulators, carried across stripes."""

    def __init__(self):
        self.count = 0
        self.row_sum = 0.0
        self.col_sum = 0.0

    def add(self, mask, row_off):
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return
        self.count += int(rows.size)
        self.row_sum += float(rows.sum() + row_off * rows.size)
        self.col_sum += float(cols.sum())

    def centroid(self):
        if self.count == 0:
            return float("nan"), float("nan")
        return self.row_sum / self.count, self.col_sum / self.count


def open_roi_source(args, years):
    if args.roi_raster:
        return require(args.roi_raster), False
    print("warn:no--roi-rastergiven,ROIfallsbacktothelabelunionacross" + str(len(years)) + "years")
    print("warn:s1_onlyisthenzerobyconstructionandreproducesnothing")
    return None, True


def build_label_union(years, height, width, stripe_rows):
    union = np.zeros((height, width), dtype=bool)
    for year in years:
        with rasterio.open(require(label_path(year))) as src:
            for window in iter_stripes(height, width, stripe_rows):
                r0 = int(window.row_off)
                r1 = r0 + int(window.height)
                union[r0:r1, :] |= read_label_valid(src, window)
    return union


def overlap_for_year(year, roi_path, roi_union, args, profile):
    height = profile["height"]
    width = profile["width"]
    lbl = MaskStats()
    s1 = MaskStats()
    both = 0
    s1_only = 0
    label_only = 0
    roi_px = 0
    label_src = rasterio.open(require(label_path(year)))
    s1_src = rasterio.open(require(s1_path(year, LABEL_MONTH)))
    roi_src = rasterio.open(roi_path) if roi_path else None
    map_path = os.path.join(args.out_dir, MAP_PATTERN.format(year=year))
    map_dst = open_map(map_path, profile) if args.write_map else None
    try:
        for window in iter_stripes(height, width, args.stripe_rows):
            r0 = int(window.row_off)
            r1 = r0 + int(window.height)
            if roi_src is not None:
                roi = read_roi(roi_src, window)
            else:
                roi = roi_union[r0:r1, :]
            label_valid = read_label_valid(label_src, window) & roi
            asc_valid, desc_valid = read_orbit_valid(s1_src, window)
            s1_valid = combine_orbits(asc_valid, desc_valid, args.s1_rule) & roi
            both_mask = label_valid & s1_valid
            s1_only_mask = s1_valid & ~label_valid
            label_only_mask = label_valid & ~s1_valid
            roi_px += int(roi.sum())
            both += int(both_mask.sum())
            s1_only += int(s1_only_mask.sum())
            label_only += int(label_only_mask.sum())
            lbl.add(label_valid, r0)
            s1.add(s1_valid, r0)
            if map_dst is not None:
                codes = np.full(roi.shape, CODE_NEITHER, dtype=np.uint8)
                codes[both_mask] = CODE_BOTH
                codes[s1_only_mask] = CODE_S1_ONLY
                codes[label_only_mask] = CODE_LABEL_ONLY
                map_dst.write(codes, 1, window=window)
    finally:
        label_src.close()
        s1_src.close()
        if roi_src is not None:
            roi_src.close()
        if map_dst is not None:
            map_dst.set_band_description(1, "1=both,2=s1only,3=labelonly")
            map_dst.close()
            print("wrote:" + map_path)
    lbl_row, lbl_col = lbl.centroid()
    s1_row, s1_col = s1.centroid()
    return {
        "year": year,
        "roi_px": roi_px,
        "label_valid_px": lbl.count,
        "s1_valid_px": s1.count,
        "both_px": both,
        "s1_only_px": s1_only,
        "label_only_px": label_only,
        "label_centroid_row": lbl_row,
        "label_centroid_col": lbl_col,
        "s1_centroid_row": s1_row,
        "s1_centroid_col": s1_col,
        "centroid_d_row": s1_row - lbl_row,
        "centroid_d_col": s1_col - lbl_col,
    }


def open_map(path, profile):
    out = profile.copy()
    out.update(driver="GTiff", count=1, dtype="uint8", nodata=0,
               compress="LZW", tiled=True, blockxsize=256, blockysize=256)
    return rasterio.open(path, "w", **out)


def orbit_coverage(year, month, roi_path, roi_union, args, profile):
    path = s1_path(year, month)
    if not os.path.exists(path):
        return None
    height = profile["height"]
    width = profile["width"]
    both = 0
    asc_only = 0
    desc_only = 0
    neither = 0
    roi_px = 0
    s1_src = rasterio.open(path)
    roi_src = rasterio.open(roi_path) if roi_path else None
    try:
        for window in iter_stripes(height, width, args.stripe_rows):
            r0 = int(window.row_off)
            r1 = r0 + int(window.height)
            roi = read_roi(roi_src, window) if roi_src is not None else roi_union[r0:r1, :]
            asc_valid, desc_valid = read_orbit_valid(s1_src, window)
            asc_valid &= roi
            desc_valid &= roi
            roi_px += int(roi.sum())
            both += int((asc_valid & desc_valid).sum())
            asc_only += int((asc_valid & ~desc_valid).sum())
            desc_only += int((desc_valid & ~asc_valid).sum())
            neither += int((roi & ~asc_valid & ~desc_valid).sum())
    finally:
        s1_src.close()
        if roi_src is not None:
            roi_src.close()
    return {"year": year, "month": month, "roi_px": roi_px, "both_px": both,
            "asc_only_px": asc_only, "desc_only_px": desc_only, "neither_px": neither}


def report(rows):
    for r in rows:
        print("year=" + str(r["year"]))
        print("roi_px=" + str(r["roi_px"]))
        print("label_valid_px=" + str(r["label_valid_px"]))
        print("s1_valid_px=" + str(r["s1_valid_px"]))
        print("both_px=" + str(r["both_px"]))
        print("s1_only_px=" + str(r["s1_only_px"]))
        print("label_only_px=" + str(r["label_only_px"]))
        print("centroid_d_row_px=" + "{:.4f}".format(r["centroid_d_row"]))
        print("centroid_d_col_px=" + "{:.4f}".format(r["centroid_d_col"]))
        if abs(r["centroid_d_row"]) > 1.0 or abs(r["centroid_d_col"]) > 1.0:
            print("warn:centroidsdisagreebymorethanonepixel")
        if r["s1_only_px"] > 0:
            print("warn:S1carriesvaliddatawherethelabelshavenone")


def main():
    args = parse_args()
    years = sorted(args.years)
    os.makedirs(args.out_dir, exist_ok=True)
    with rasterio.open(require(label_path(years[-1]))) as ref:
        profile = ref.profile.copy()
        height = profile["height"]
        width = profile["width"]
    print("grid=" + str(width) + "x" + str(height))
    print("s1_rule=" + args.s1_rule)
    roi_path, fallback = open_roi_source(args, years)
    roi_union = build_label_union(years, height, width, args.stripe_rows) if fallback else None
    rows = [overlap_for_year(y, roi_path, roi_union, args, profile) for y in years]
    report(rows)
    out_csv = os.path.join(args.out_dir, OVERLAP_CSV)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("wrote:" + out_csv)
    orbit_rows = []
    for year in years:
        for month in range(1, 13):
            row = orbit_coverage(year, month, roi_path, roi_union, args, profile)
            if row is not None:
                orbit_rows.append(row)
    if orbit_rows:
        orbit_out = os.path.join(args.out_dir, ORBIT_CSV)
        pd.DataFrame(orbit_rows).to_csv(orbit_out, index=False)
        print("wrote:" + orbit_out)
        print("months_checked=" + str(len(orbit_rows)))


if __name__ == "__main__":
    main()
