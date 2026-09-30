import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, bounds as window_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "../../data/phase3"
PATCHES_CSV = os.path.join(OUT_DIR, "patches.csv")
LABEL_STATS_CSV = os.path.join(OUT_DIR, "patch_label_stats.csv")
FIG_PATH = os.path.join(OUT_DIR, "alignment_check.png")

CHECK_YEAR = 2023
S2_PATH = f"../../data/sentinel2_processed/S2_{CHECK_YEAR}_12_indices.tif"
S1_PATH = f"../../data/sentinel1_stacked/S1_stacked_{CHECK_YEAR}_12.tif"
LABEL_PATH = f"../../data/final_labels/label_{CHECK_YEAR}.tif"

PATCH_ID = None
PATCH_SIZE = 128
MAX_SHIFT = 8
MIN_CLASS_PX = 400
N_CANDIDATES = 30
TARGET_BUILT_FRAC = 0.40

NDVI_BAND = 1
VV_BAND = 1
LABEL_BAND = 1
VEG_CLASS = 5
BUILT_CLASSES = (1, 2)
CLASS_NAMES = {0: "nodata", 1: "Low-rise", 2: "High-rise", 3: "Road", 4: "Bare", 5: "Veg", 6: "Water"}


def pick_candidates():
    patches = pd.read_csv(PATCHES_CSV, comment="#", dtype={"patch_id": str})
    stats = pd.read_csv(LABEL_STATS_CSV, comment="#", dtype={"patch_id": str})

    stats = stats[(stats["year"] == CHECK_YEAR) & (stats["invalid_frac"] == 0.0)]
    merged = stats.merge(patches, on="patch_id", how="inner")

    # Patches near a 40% built fraction hold enough of both classes for the
    # contrast test to mean anything.
    merged["distance"] = (merged["built_frac"] - TARGET_BUILT_FRAC).abs()

    return merged.sort_values("distance").head(N_CANDIDATES)


def read_window(path: str, band: int, row_off: int, col_off: int, size: int, pad: int = 0):
    window = Window(col_off - pad, row_off - pad, size + 2 * pad, size + 2 * pad)

    with rasterio.open(path) as src:
        return src.read(band, window=window), window_bounds(window, src.transform)


def choose_patch(candidates: pd.DataFrame):
    for patch in candidates.itertuples(index=False):
        if patch.row_off < MAX_SHIFT or patch.col_off < MAX_SHIFT:
            continue

        label, _ = read_window(LABEL_PATH, LABEL_BAND, patch.row_off, patch.col_off, PATCH_SIZE)
        veg = label == VEG_CLASS
        built = np.isin(label, BUILT_CLASSES)

        if veg.sum() >= MIN_CLASS_PX and built.sum() >= MIN_CLASS_PX:
            return patch, label, veg, built

    return None, None, None, None


def shift_scores(ndvi_padded, veg, built):
    scores = {}

    for dr in range(-MAX_SHIFT, MAX_SHIFT + 1):
        for dc in range(-MAX_SHIFT, MAX_SHIFT + 1):
            r0, c0 = MAX_SHIFT + dr, MAX_SHIFT + dc
            sub = ndvi_padded[r0:r0 + PATCH_SIZE, c0:c0 + PATCH_SIZE]

            if np.isnan(sub).any():
                continue

            scores[(dr, dc)] = float(sub[veg].mean() - sub[built].mean())

    return scores


def check_bounds(row_off: int, col_off: int):
    _, s2_bounds = read_window(S2_PATH, NDVI_BAND, row_off, col_off, PATCH_SIZE)
    _, s1_bounds = read_window(S1_PATH, VV_BAND, row_off, col_off, PATCH_SIZE)
    _, label_bounds = read_window(LABEL_PATH, LABEL_BAND, row_off, col_off, PATCH_SIZE)

    print(f"S2 window bounds {tuple(round(v, 2) for v in s2_bounds)}")
    print(f"S1 window bounds {tuple(round(v, 2) for v in s1_bounds)}")
    print(f"Label window bounds {tuple(round(v, 2) for v in label_bounds)}")

    if s2_bounds != s1_bounds or s1_bounds != label_bounds:
        raise SystemExit("Window bounds differ, the grids are not aligned")

    print("Bounds identical across all three modalities")


def report_composition(label):
    for cls, name in CLASS_NAMES.items():
        n = int((label == cls).sum())
        if n:
            print(f"{name}: {n:,} px ({n / label.size * 100:.1f}%)")


def report_shifts(scores: dict):
    zero = scores.get((0, 0))
    best_shift = max(scores, key=scores.get)
    best_score = scores[best_shift]

    print(f"NDVI separation at zero shift: {zero:.4f}")
    print(f"Best separation {best_score:.4f} at shift dr={best_shift[0]}, dc={best_shift[1]}")

    if best_shift == (0, 0):
        print("Alignment confirmed, no shift improves vegetation versus building contrast")
    else:
        print(f"Alignment suspect, shifting by {best_shift[0]},{best_shift[1]} px separates the classes better")
        print(f"Improvement over zero shift: {best_score - zero:.4f}")

    for shift, score in sorted(scores.items(), key=lambda kv: -kv[1])[:5]:
        print(f"dr={shift[0]:+d} dc={shift[1]:+d} score={score:.4f}")


def make_figure(ndvi, vv, label, patch_id: str, split: str):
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
    plt.close(fig)

    print(f"Wrote {FIG_PATH}")


def main():
    for path in (PATCHES_CSV, LABEL_STATS_CSV, S2_PATH, S1_PATH, LABEL_PATH):
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}")

    candidates = pick_candidates()

    if PATCH_ID is not None:
        selected = candidates[candidates["patch_id"] == PATCH_ID]
        candidates = selected if not selected.empty else candidates

    if candidates.empty:
        raise SystemExit("No fully valid patches found for the check year")

    patch, label, veg, built = choose_patch(candidates)

    if patch is None:
        raise SystemExit(f"No candidate had {MIN_CLASS_PX}+ px of both vegetation and building")

    print(f"Patch {patch.patch_id} ({patch.split}) at row {patch.row_off}, col {patch.col_off}, "
          f"built_frac {patch.built_frac:.3f}")
    print(f"Vegetation px {int(veg.sum()):,}, building px {int(built.sum()):,}")

    check_bounds(patch.row_off, patch.col_off)
    report_composition(label)

    ndvi, _ = read_window(S2_PATH, NDVI_BAND, patch.row_off, patch.col_off, PATCH_SIZE)
    vv, _ = read_window(S1_PATH, VV_BAND, patch.row_off, patch.col_off, PATCH_SIZE)
    ndvi_padded, _ = read_window(S2_PATH, NDVI_BAND, patch.row_off, patch.col_off, PATCH_SIZE, pad=MAX_SHIFT)

    scores = shift_scores(ndvi_padded, veg, built)

    if not scores:
        raise SystemExit("Padded window contains NaN, pick a patch further inside the ROI")

    report_shifts(scores)
    make_figure(ndvi, vv, label, patch.patch_id, patch.split)
    print("Visual check: green areas in NDVI should coincide with the vegetation class in the label panel")


if __name__ == "__main__":
    main()
