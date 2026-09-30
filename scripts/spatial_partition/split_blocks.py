import os
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.windows import Window, bounds as window_bounds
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
SPLIT_FRACTIONS = dict(zip(SPLITS, (FRAC_TRAIN, FRAC_VAL, FRAC_TEST)))
SPLIT_CODE = {"train": 1, "val": 2, "test": 3}

COLS = ["block_id", "block_row", "block_col", "row_off", "col_off", "height",
        "width", "n_px", "roi_px", "roi_frac", "built_px", "built_frac_of_roi",
        "class2_px", "stratum", "split"]


def block_edges(n_blocks: int, extent_px: int):
    return np.linspace(0, extent_px, n_blocks + 1).astype(int)


def block_windows(row_edges, col_edges):
    for bi in range(len(row_edges) - 1):
        for bj in range(len(col_edges) - 1):
            yield bi, bj, row_edges[bi], row_edges[bi + 1], col_edges[bj], col_edges[bj + 1]


def split_quota(n: int):
    raw = np.array([FRAC_TRAIN, FRAC_VAL, FRAC_TEST]) * n
    counts = np.floor(raw).astype(int)

    # Hand out the leftover blocks to whichever split was rounded down hardest
    while counts.sum() < n:
        counts[np.argmax(raw - counts)] += 1

    return dict(zip(SPLITS, counts.tolist()))


def scan_labels(shape, row_edges, col_edges):
    roi = np.zeros(shape, dtype=bool)
    class2_max = np.zeros(N_BLOCKS_Y * N_BLOCKS_X, dtype=np.int64)
    built = None

    print("Scanning December labels...")

    for path in LABEL_RASTERS:
        with rasterio.open(path) as src:
            lab = src.read(LABEL_BAND)

        valid = lab != NODATA
        roi |= valid
        built = np.isin(lab, BUILT_CLASSES)

        highrise = lab == HIGHRISE_CLASS
        per_block = np.array([int(highrise[r0:r1, c0:c1].sum())
                              for _, _, r0, r1, c0, c1 in block_windows(row_edges, col_edges)])
        class2_max = np.maximum(class2_max, per_block)

        print(f"{os.path.basename(path)}: {valid.mean() * 100:.2f}% valid, class 2 {int(highrise.sum()):,} px")

    return roi, class2_max, built


def build_records(roi, built, class2_max, row_edges, col_edges):
    records = []

    for bi, bj, r0, r1, c0, c1 in block_windows(row_edges, col_edges):
        block_id = bi * N_BLOCKS_X + bj
        n_px = (r1 - r0) * (c1 - c0)
        roi_px = int(roi[r0:r1, c0:c1].sum())
        built_px = int(built[r0:r1, c0:c1].sum())

        records.append({
            "block_id": block_id,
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
            "built_frac_of_roi": built_px / roi_px if roi_px else 0.0,
            "class2_px": int(class2_max[block_id]),
        })

    return records


def assign_strata(retained: list, key: str):
    if not STRATIFY or len(retained) < N_STRATA * 4:
        if STRATIFY:
            print("Too few blocks to stratify, using plain random assignment")
        for r in retained:
            r["stratum"] = 0
        return

    values = np.array([r[key] for r in retained], dtype=float)
    order = np.argsort(values, kind="stable")

    for rank, idx in enumerate(order):
        retained[idx]["stratum"] = min(rank * N_STRATA // len(retained), N_STRATA - 1)

    decimals = 0 if key == "class2_px" else 4
    print(f"Strata by {key}")

    for s in range(N_STRATA):
        in_stratum = values[[r["stratum"] == s for r in retained]]
        print(f"Stratum {s}: {len(in_stratum)} blocks, range {in_stratum.min():.{decimals}f} to {in_stratum.max():.{decimals}f}")


def assign_splits(retained: list, key: str, rng):
    quota = {}
    for s in sorted({r["stratum"] for r in retained}):
        quota[s] = split_quota(sum(1 for r in retained if r["stratum"] == s))

    if not BALANCE_MASS:
        for s, q in quota.items():
            group = [r for r in retained if r["stratum"] == s]
            labels = [sp for sp in SPLITS for _ in range(q[sp])]
            for position, i in enumerate(rng.permutation(len(group))):
                group[i]["split"] = labels[position]
        print("Allocation: random within stratum")
        return

    total_mass = float(sum(r[key] for r in retained)) or 1.0
    given = {sp: 0.0 for sp in SPLITS}

    # Heaviest blocks first, so the biggest imbalances are placed while every
    # split still has room. Jitter only breaks ties between equal blocks.
    jitter = rng.random(len(retained))
    order = sorted(range(len(retained)), key=lambda i: (-retained[i][key], jitter[i]))

    for i in order:
        record = retained[i]
        available = [sp for sp in SPLITS if quota[record["stratum"]][sp] > 0]
        chosen = max(available, key=lambda sp: SPLIT_FRACTIONS[sp] * total_mass - given[sp])
        record["split"] = chosen
        given[chosen] += float(record[key])
        quota[record["stratum"]][chosen] -= 1

    print(f"Allocation: greedy mass-balanced on {key}, block counts fixed per stratum")


def report(retained: list):
    total_roi = sum(r["roi_px"] for r in retained)
    total_class2 = sum(r["class2_px"] for r in retained) or 1

    for sp in SPLITS:
        selected = [r for r in retained if r["split"] == sp]
        roi_px = sum(r["roi_px"] for r in selected)
        class2_px = sum(r["class2_px"] for r in selected)
        built = np.array([r["built_frac_of_roi"] for r in selected])

        print(f"{sp}: {len(selected)} blocks ({len(selected) / len(retained) * 100:.1f}%), "
              f"{roi_px:,} roi px ({roi_px / total_roi * 100:.1f}%), "
              f"{class2_px:,} class 2 px ({class2_px / total_class2 * 100:.1f}%)")
        print(f"{sp} built-up fraction: mean {built.mean():.4f}, median {np.median(built):.4f}, "
              f"min {built.min():.4f}, max {built.max():.4f}")


def write_csv(records: list):
    path = os.path.join(OUT_DIR, "block_splits.csv")
    header = (f"# seed={SEED} grid={N_BLOCKS_Y}x{N_BLOCKS_X} stratify_on={STRATIFY_ON} "
              f"strata={N_STRATA} balance_mass={BALANCE_MASS} min_roi_frac={MIN_BLOCK_VALID_FRAC}")

    with open(path, "w") as f:
        f.write(header + "\n")
        f.write(",".join(COLS) + "\n")
        for r in records:
            f.write(",".join(str(r[c]) for c in COLS) + "\n")

    print(f"Wrote {path}")


def write_raster(records: list, shape, profile: dict):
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


def write_geojson(records: list, transform, crs):
    geometries, attributes = [], []

    for r in records:
        window = Window(r["col_off"], r["row_off"], r["width"], r["height"])
        geometries.append(shapely_box(*window_bounds(window, transform)))
        attributes.append({c: r[c] for c in COLS})

    path = os.path.join(OUT_DIR, "block_splits.geojson")
    gpd.GeoDataFrame(attributes, geometry=geometries, crs=crs).to_file(path, driver="GeoJSON")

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
    block_h = int(np.median(np.diff(row_edges)))
    block_w = int(np.median(np.diff(col_edges)))

    print(f"Grid: {height} x {width} px at {px_m} m")
    print(f"Extent: {width * px_m / 1000:.2f} x {height * px_m / 1000:.2f} km")
    print(f"Blocks: {N_BLOCKS_Y} x {N_BLOCKS_X} = {N_BLOCKS_Y * N_BLOCKS_X}, "
          f"{block_h} x {block_w} px = {block_h * px_m / 1000:.2f} x {block_w * px_m / 1000:.2f} km")
    print(f"Seed {SEED}, stratify {STRATIFY} on {STRATIFY_ON}, {N_STRATA} strata")

    roi, class2_max, built = scan_labels(shape, row_edges, col_edges)
    print(f"Union: {roi.mean() * 100:.2f}% in ROI ({int(roi.sum()):,} px)")
    print(f"Blocks containing class 2 in any year: {int((class2_max > 0).sum())} / {N_BLOCKS_Y * N_BLOCKS_X}")

    records = build_records(roi, built, class2_max, row_edges, col_edges)
    retained = [r for r in records if r["roi_frac"] >= MIN_BLOCK_VALID_FRAC]

    for r in records:
        if r["roi_frac"] < MIN_BLOCK_VALID_FRAC:
            r["split"] = "dropped"
            r["stratum"] = -1

    print(f"Retained {len(retained)} of {len(records)} blocks, dropped {len(records) - len(retained)}")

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
