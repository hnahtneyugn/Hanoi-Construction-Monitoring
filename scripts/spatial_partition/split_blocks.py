import os
import numpy as np
import rasterio
from rasterio.windows import Window, bounds as window_bounds
import geopandas as gpd
from shapely.geometry import box as shapely_box

REFERENCE_RASTER = "../../data/final_labels/label_2023.tif"
LABEL_RASTERS = [f"../../data/final_labels/label_{y}.tif" for y in range(2018, 2024)]
OUT_DIR = "../../data/phase3"

N_BLOCKS_Y = 15
N_BLOCKS_X = 15
FRAC_TRAIN, FRAC_VAL, FRAC_TEST = 0.70, 0.15, 0.15

MIN_BLOCK_VALID_FRAC = 0.05
STRATIFY = True
STRATIFY_ON = "class2"
N_STRATA = 5
BALANCE_MASS = True
SEED = 20260912

LABEL_BAND = 1
BUILT_CLASSES = (1, 2, 3)
HIGHRISE_CLASS = 2
NODATA = 0

SPLITS = ("train", "val", "test")
SPLIT_CODE = {"train": 1, "val": 2, "test": 3}
COLS = ["block_id", "block_row", "block_col", "row_off", "col_off", "height",
        "width", "n_px", "roi_px", "roi_frac", "built_px", "built_frac_of_roi",
        "class2_px", "stratum", "split"]


def block_edges(n_blocks, extent_px):
    return np.linspace(0, extent_px, n_blocks + 1).astype(int)


def block_windows(row_edges, col_edges):
    for bi in range(len(row_edges) - 1):
        for bj in range(len(col_edges) - 1):
            r0, r1 = row_edges[bi], row_edges[bi + 1]
            c0, c1 = col_edges[bj], col_edges[bj + 1]
            yield bi, bj, r0, r1, c0, c1


def split_quota(n):
    raw = np.array([FRAC_TRAIN, FRAC_VAL, FRAC_TEST]) * n
    base = np.floor(raw).astype(int)
    while base.sum() < n:
        base[np.argmax(raw - base)] += 1
    return dict(zip(SPLITS, base.astype(int).tolist()))


def scan_labels(shape, row_edges, col_edges, n_blocks):
    roi = np.zeros(shape, dtype=bool)
    class2_max = np.zeros(n_blocks, dtype=np.int64)
    built = None
    print("Scanning December labels")
    for path in LABEL_RASTERS:
        with rasterio.open(path) as src:
            lab = src.read(LABEL_BAND)
        valid = lab != NODATA
        roi |= valid
        c2 = lab == HIGHRISE_CLASS
        per_block = np.array([int(c2[r0:r1, c0:c1].sum())
                              for _, _, r0, r1, c0, c1 in block_windows(row_edges, col_edges)])
        class2_max = np.maximum(class2_max, per_block)
        built = np.isin(lab, BUILT_CLASSES)
        name = os.path.basename(path)
        print(f"{name}: {valid.mean() * 100:.2f}% valid, class 2 {int(c2.sum()):,} px")
    return roi, class2_max, built


def build_records(roi, built, class2_max, row_edges, col_edges):
    records = []
    for bi, bj, r0, r1, c0, c1 in block_windows(row_edges, col_edges):
        bid = bi * N_BLOCKS_X + bj
        n_px = (r1 - r0) * (c1 - c0)
        roi_px = int(roi[r0:r1, c0:c1].sum())
        built_px = int(built[r0:r1, c0:c1].sum())
        records.append({
            "block_id": bid,
            "block_row": bi,
            "block_col": bj,
            "row_off": int(r0),
            "col_off": int(c0),
            "height": int(r1 - r0),
            "width": int(c1 - c0),
            "n_px": int(n_px),
            "roi_px": roi_px,
            "roi_frac": roi_px / n_px,
            "built_px": built_px,
            "built_frac_of_roi": (built_px / roi_px) if roi_px else 0.0,
            "class2_px": int(class2_max[bid]),
        })
    return records


def assign_strata(retained, key):
    if not STRATIFY or len(retained) < N_STRATA * 4:
        if STRATIFY:
            print("Too few blocks to stratify, using plain random assignment")
        for r in retained:
            r["stratum"] = 0
        return
    vals = np.array([r[key] for r in retained], dtype=float)
    strata = np.empty(len(retained), dtype=int)
    for rank, idx in enumerate(np.argsort(vals, kind="stable")):
        strata[idx] = min(rank * N_STRATA // len(retained), N_STRATA - 1)
    for r, s in zip(retained, strata):
        r["stratum"] = int(s)
    prec = 0 if key == "class2_px" else 4
    print(f"Strata by {key}")
    for s in range(N_STRATA):
        v = vals[strata == s]
        print(f"Stratum {s}: n={len(v)}, range [{v.min():.{prec}f}, {v.max():.{prec}f}]")


def assign_splits(retained, key, rng):
    quota = {}
    for s in sorted({r["stratum"] for r in retained}):
        quota[s] = split_quota(len([r for r in retained if r["stratum"] == s]))
    if not BALANCE_MASS:
        for s, q in quota.items():
            group = [r for r in retained if r["stratum"] == s]
            labels = [sp for sp in SPLITS for _ in range(q[sp])]
            for pos, gi in enumerate(rng.permutation(len(group))):
                group[gi]["split"] = labels[pos]
        print("Allocation: random within stratum")
        return
    total = float(sum(r[key] for r in retained)) or 1.0
    target = dict(zip(SPLITS, (FRAC_TRAIN, FRAC_VAL, FRAC_TEST)))
    given = {sp: 0.0 for sp in SPLITS}
    jitter = rng.random(len(retained))
    order = sorted(range(len(retained)), key=lambda i: (-retained[i][key], jitter[i]))
    for i in order:
        r = retained[i]
        avail = [sp for sp in SPLITS if quota[r["stratum"]][sp] > 0]
        pick = max(avail, key=lambda sp: target[sp] * total - given[sp])
        r["split"] = pick
        given[pick] += float(r[key])
        quota[r["stratum"]][pick] -= 1

    print(f"Allocation: greedy mass-balanced on {key}, block counts fixed per stratum")


def report(retained):
    total_roi = sum(r["roi_px"] for r in retained)
    total_c2 = sum(r["class2_px"] for r in retained) or 1

    print("Assignment")
    print(f"{'split':<7}{'blocks':>7}{'block%':>8}{'roi px':>14}{'area%':>7}{'class2 px':>11}{'class2%':>9}")

    for sp in SPLITS:
        sel = [r for r in retained if r["split"] == sp]
        px = sum(r["roi_px"] for r in sel)
        c2 = sum(r["class2_px"] for r in sel)
        bpct = len(sel) / len(retained) * 100
        print(f"{sp:<7}{len(sel):>7}{bpct:>7.1f}%{px:>14,}{px / total_roi * 100:>6.1f}%{c2:>11,}{c2 / total_c2 * 100:>8.1f}%")

    print("Built-up fraction by split")

    for sp in SPLITS:
        v = np.array([r["built_frac_of_roi"] for r in retained if r["split"] == sp])
        print(f"{sp:<6} n={len(v)}, mean={v.mean():.4f}, median={np.median(v):.4f}, min={v.min():.4f}, max={v.max():.4f}")


def write_csv(records):
    path = os.path.join(OUT_DIR, "block_splits.csv")
    header = (f"# seed={SEED} grid={N_BLOCKS_Y}x{N_BLOCKS_X} stratify_on={STRATIFY_ON} "
              f"strata={N_STRATA} balance_mass={BALANCE_MASS} min_roi_frac={MIN_BLOCK_VALID_FRAC}")
    
    with open(path, "w") as f:
        f.write(header + "\n")
        f.write(",".join(COLS) + "\n")
        for r in records:
            f.write(",".join(str(r[c]) for c in COLS) + "\n")

    print(f"Wrote {path}")


def write_raster(records, shape, profile):
    grid = np.zeros(shape, dtype=np.uint8)
    for r in records:
        if r["split"] != "dropped":
            grid[r["row_off"]:r["row_off"] + r["height"],
                 r["col_off"]:r["col_off"] + r["width"]] = SPLIT_CODE[r["split"]]
    profile.update(count=1, dtype="uint8", nodata=0, compress="lzw")
    path = os.path.join(OUT_DIR, "block_grid.tif")

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(grid, 1)
        dst.update_tags(seed=str(SEED), legend="0=dropped 1=train 2=val 3=test")

    print(f"Wrote {path} (0=dropped 1=train 2=val 3=test)")


def write_geojson(records, transform, crs):
    geoms, attrs = [], []
    for r in records:
        win = Window(r["col_off"], r["row_off"], r["width"], r["height"])
        geoms.append(shapely_box(*window_bounds(win, transform)))
        attrs.append({c: r[c] for c in COLS})
    path = os.path.join(OUT_DIR, "block_splits.geojson")
    gpd.GeoDataFrame(attrs, geometry=geoms, crs=crs).to_file(path, driver="GeoJSON")
    
    print(f"Wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    with rasterio.open(REFERENCE_RASTER) as src:
        shape = (src.height, src.width)
        transform, crs, profile = src.transform, src.crs, src.profile.copy()
    height, width = shape
    px_m = abs(transform[0])

    row_edges = block_edges(N_BLOCKS_Y, height)
    col_edges = block_edges(N_BLOCKS_X, width)
    n_blocks = N_BLOCKS_Y * N_BLOCKS_X
    bh = int(np.median(np.diff(row_edges)))
    bw = int(np.median(np.diff(col_edges)))

    print(f"Grid: {height} x {width} px @ {px_m} m")
    print(f"Extent: {width * px_m / 1000:.2f} x {height * px_m / 1000:.2f} km")
    print(f"Blocks: {N_BLOCKS_Y} x {N_BLOCKS_X} = {n_blocks}, ~{bh} x {bw} px = {bh * px_m / 1000:.2f} x {bw * px_m / 1000:.2f} km")
    print(f"Seed: {SEED}, stratify: {STRATIFY} on {STRATIFY_ON}, strata: {N_STRATA}")

    roi, class2_max, built = scan_labels(shape, row_edges, col_edges, n_blocks)
    print(f"Union: {roi.mean() * 100:.2f}% in ROI ({int(roi.sum()):,} px)")
    print(f"Blocks containing class 2 in any year: {int((class2_max > 0).sum())} / {n_blocks}")

    records = build_records(roi, built, class2_max, row_edges, col_edges)
    retained = [r for r in records if r["roi_frac"] >= MIN_BLOCK_VALID_FRAC]
    for r in records:
        if r["roi_frac"] < MIN_BLOCK_VALID_FRAC:
            r["split"] = "dropped"
            r["stratum"] = -1
    print(f"Retained: {len(retained)} / {len(records)} blocks, dropped {len(records) - len(retained)}")

    if len(retained) < 30:
        print("Warning: few retained blocks, test metrics will be high-variance")

    key = "class2_px" if STRATIFY_ON == "class2" else "built_frac_of_roi"
    assign_strata(retained, key)
    assign_splits(retained, key, rng)
    report(retained)

    records.sort(key=lambda r: r["block_id"])
    write_csv(records)
    write_raster(records, shape, profile)
    write_geojson(records, transform, crs)


if __name__ == "__main__":
    main()