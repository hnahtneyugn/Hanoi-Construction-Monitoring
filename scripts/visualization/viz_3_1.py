import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm

S1_RAW_DIR = "../../data/sentinel1"
S2_INDEX_DIR = "../../data/sentinel2_processed"
OUT_PATH = "figures/fig_3_availability.png"
YEARS = list(range(2018, 2026))
MONTHS = list(range(1, 13))
CODE_NONE = 0
CODE_S1_ONE_ORBIT = 1
CODE_S1_BOTH = 2
CODE_BOTH_MODALITIES = 3
CATEGORY_COLOURS = ("#f2f2f2", "#fdd49e", "#a6bddb", "#2b5d8a")
CATEGORY_LABELS = (
    "no usable observation",
    "radar, one orbit",
    "radar, both orbits",
    "radar and optical",
)
MONTH_LABELS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def s1_orbit_count(year, month):
    count = 0
    for orbit in ("ASC", "DESC"):
        path = os.path.join(S1_RAW_DIR, f"S1_{year}_{month:02d}_{orbit}.tif")
        if os.path.exists(path):
            count += 1
    return count


def s2_present(year, month):
    path = os.path.join(S2_INDEX_DIR, f"S2_{year}_{month:02d}_indices.tif")
    return os.path.exists(path)


def classify(year, month):
    orbits = s1_orbit_count(year, month)
    if orbits == 0:
        return CODE_NONE
    if s2_present(year, month):
        return CODE_BOTH_MODALITIES
    return CODE_S1_BOTH if orbits == 2 else CODE_S1_ONE_ORBIT


def build_matrix():
    matrix = np.zeros((len(YEARS), len(MONTHS)), dtype=np.int16)
    for i, year in enumerate(YEARS):
        for j, month in enumerate(MONTHS):
            matrix[i, j] = classify(year, month)
    return matrix


def report(matrix):
    for code, label in enumerate(CATEGORY_LABELS):
        print(f"code={code}_label={label.replace(' ', '')}_months={int((matrix == code).sum())}")
    supervised = matrix[: len(range(2018, 2024))]
    print(f"supervised_window_both_modalities={int((supervised == CODE_BOTH_MODALITIES).sum())}")


def render(matrix):
    cmap = ListedColormap(CATEGORY_COLOURS)
    norm = BoundaryNorm(np.arange(-0.5, len(CATEGORY_COLOURS)), cmap.N)
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(MONTHS)), MONTH_LABELS)
    ax.set_yticks(np.arange(len(YEARS)), [str(y) for y in YEARS])
    ax.set_xticks(np.arange(-0.5, len(MONTHS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(YEARS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colour, edgecolor="#888888")
        for colour in CATEGORY_COLOURS
    ]
    ax.legend(handles, CATEGORY_LABELS, loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=2, frameon=False, fontsize=9)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    print(f"written={OUT_PATH}")


def main():
    matrix = build_matrix()
    report(matrix)
    render(matrix)


if __name__ == "__main__":
    main()