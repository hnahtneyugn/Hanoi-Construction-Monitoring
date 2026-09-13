import os
import numpy as np
import rasterio
from rasterio.windows import Window, bounds as window_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = "../../data/phase3"
PATCHES_CSV = os.path.join(OUT_DIR, "patches.csv")
LABEL_STATS_CSV = os.path.join(OUT_DIR, "patch_label_stats.csv")


CHECK_YEAR = 2023
S2_PATH = f"../../data/sentinel2_processed/S2_{CHECK_YEAR}_12_indices.tif"
S1_PATH = f"../../data/sentinel1_fused/S1_fused_{CHECK_YEAR}_12.tif"
LABEL_PATH = f"../../data/final_labels/label_{CHECK_YEAR}.tif"
FIG_PATH = os.path.join(OUT_DIR, "alignment_check.png")


PATCH_ID = None
PATCH_SIZE = 128
MAX_SHIFT = 8
MIN_CLASS_PX = 400
N_CANDIDATES = 30


NDVI_BAND = 1
VV_BAND = 1
LABEL_BAND = 1
VEG_CLASS = 5
BUILT_CLASSES = (1, 2)
CLASS_NAMES = {0: "nodata", 1: "Low-rise", 2: "High-rise", 3: "Road", 4: "Bare", 5: "Veg", 6: "Water"}


def read_csv(path):
    rows, header = [], None
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split(",")
            if header is None:
                header = parts
                continue
            if parts and parts[0]:
                rows.append(dict(zip(header, parts)))
    return rows


def pick_candidates():
    patches = {r["patch_id"]: r for r in read_csv(PATCHES_CSV)}
    scored = []
    for r in read_csv(LABEL_STATS_CSV):
        if int(r["year"]) != CHECK_YEAR or float(r["invalid_frac"]) > 0.0:
            continue
        p = patches.get(r["patch_id"])
        if p is None:
            continue
        built = float(r["built_frac"])
        scored.append((abs(built - 0.40), r["patch_id"], int(p["row_off"]), int(p["col_off"]), p["split"], built))
    scored.sort()
    return scored[:N_CANDIDATES]


def read_window(path, band, row_off, col_off, size, pad=0):
    win = Window(col_off - pad, row_off - pad, size + 2 * pad, size + 2 * pad)
    with rasterio.open(path) as src:
        arr = src.read(band, window=win)
        bnds = window_bounds(win, src.transform)
    return arr, bnds


def shift_score(ndvi_padded, veg, built):
    best, table = None, {}
    for dr in range(-MAX_SHIFT, MAX_SHIFT + 1):
        for dc in range(-MAX_SHIFT, MAX_SHIFT + 1):
            r0, c0 = MAX_SHIFT + dr, MAX_SHIFT + dc
            sub = ndvi_padded[r0:r0 + PATCH_SIZE, c0:c0 + PATCH_SIZE]
            if np.isnan(sub).any():
                continue
            score = float(sub[veg].mean() - sub[built].mean())
            table[(dr, dc)] = score
            if best is None or score > best[0]:
                best = (score, dr, dc)
    return best, table


def make_figure(ndvi, vv, label, patch_id, split):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    axes[0].imshow(ndvi, cmap="RdYlGn", vmin=-0.4, vmax=0.8)
    axes[0].set_title("S2 NDVI")
    axes[1].imshow(vv, cmap="gray")
    axes[1].set_title("S1 VV")
    axes[2].imshow(label, cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
    axes[2].set_title("Label")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{patch_id} ({split}), December {CHECK_YEAR}")
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=140)
    print(f"Wrote {FIG_PATH}")


def main():
    for p in (PATCHES_CSV, LABEL_STATS_CSV, S2_PATH, S1_PATH, LABEL_PATH):
        if not os.path.exists(p):
            raise SystemExit(f"Missing {p}")

    candidates = pick_candidates()
    if PATCH_ID is not None:
        candidates = [c for c in candidates if c[1] == PATCH_ID] or candidates
    if not candidates:
        raise SystemExit("No fully valid patches found for the check year")

    chosen = None
    for _, pid, row_off, col_off, split, built in candidates:
        if row_off < MAX_SHIFT or col_off < MAX_SHIFT:
            continue
        label, _ = read_window(LABEL_PATH, LABEL_BAND, row_off, col_off, PATCH_SIZE)
        veg = label == VEG_CLASS
        built_mask = np.isin(label, BUILT_CLASSES)
        if veg.sum() >= MIN_CLASS_PX and built_mask.sum() >= MIN_CLASS_PX:
            chosen = (pid, row_off, col_off, split, built, label, veg, built_mask)
            break
    if chosen is None:
        raise SystemExit(f"No candidate had {MIN_CLASS_PX}+ px of both vegetation and building")

    pid, row_off, col_off, split, built_frac, label, veg, built_mask = chosen
    print(f"Patch {pid} ({split}) at row {row_off}, col {col_off}, built_frac {built_frac:.3f}")
    print(f"Vegetation px {int(veg.sum()):,}, building px {int(built_mask.sum()):,}")

    ndvi, b_s2 = read_window(S2_PATH, NDVI_BAND, row_off, col_off, PATCH_SIZE)
    vv, b_s1 = read_window(S1_PATH, VV_BAND, row_off, col_off, PATCH_SIZE)
    _, b_lab = read_window(LABEL_PATH, LABEL_BAND, row_off, col_off, PATCH_SIZE)
    print(f"S2 window bounds {tuple(round(v, 2) for v in b_s2)}")
    print(f"S1 window bounds {tuple(round(v, 2) for v in b_s1)}")
    print(f"Label window bounds {tuple(round(v, 2) for v in b_lab)}")
    if b_s2 == b_s1 == b_lab:
        print("Bounds identical across all three modalities")
    else:
        raise SystemExit("Window bounds differ, the grids are not aligned")

    print("Class composition of this patch")
    for cls, name in CLASS_NAMES.items():
        n = int((label == cls).sum())
        if n:
            print(f"{name}: {n:,} px ({n / label.size * 100:.1f}%)")

    ndvi_pad, _ = read_window(S2_PATH, NDVI_BAND, row_off, col_off, PATCH_SIZE, pad=MAX_SHIFT)
    best, table = shift_score(ndvi_pad, veg, built_mask)
    if best is None:
        raise SystemExit("Padded window contains NaN, pick a patch further inside the ROI")

    score0 = table.get((0, 0))
    print(f"NDVI separation at zero shift: {score0:.4f}")
    print(f"Best separation {best[0]:.4f} at shift dr={best[1]}, dc={best[2]}")
    if best[1] == 0 and best[2] == 0:
        print("Alignment confirmed, no shift improves vegetation versus building contrast")
    else:
        print(f"Alignment suspect, a shift of {best[1]},{best[2]} px separates the classes better")
        print(f"Improvement over zero shift: {best[0] - score0:.4f}")

    ranked = sorted(table.items(), key=lambda kv: -kv[1])[:5]
    print("Top 5 shifts by separation")
    for (dr, dc), s in ranked:
        print(f"dr={dr:+d} dc={dc:+d} score={s:.4f}")

    make_figure(ndvi, vv, label, pid, split)
    print("Visual check: green areas in NDVI should coincide with the vegetation class in the label panel")


if __name__ == "__main__":
    main()