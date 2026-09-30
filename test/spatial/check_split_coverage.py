import os
import pandas as pd
import rasterio

BLOCK_GRID_TIF = "../../data/phase3/block_grid.tif"
LABEL_RASTERS = [f"../../data/final_labels/label_{y}.tif" for y in range(2018, 2024)]
OUT_DIR = "../../data/phase3"
OUT_CSV = os.path.join(OUT_DIR, "split_class_coverage.csv")

LABEL_BAND = 1
CLASS_NAMES = {
    1: "Low-rise",
    2: "High-rise",
    3: "Road",
    4: "Bare",
    5: "Vegetation",
    6: "Water",
}
SPLIT_NAMES = {1: "train", 2: "val", 3: "test"}


def count_year(path: str, masks: dict):
    year = int(os.path.basename(path).split("_")[1].split(".")[0])

    with rasterio.open(path) as src:
        lab = src.read(LABEL_BAND)

    rows = []

    for cls, name in CLASS_NAMES.items():
        in_class = lab == cls
        counts = {split: int((in_class & mask).sum()) for split, mask in masks.items()}
        total = sum(counts.values())

        rows.append({
            "year": year,
            "class_id": cls,
            "class_name": name,
            "train_px": counts["train"],
            "val_px": counts["val"],
            "test_px": counts["test"],
            "val_pct": counts["val"] / total * 100 if total else 0.0,
            "test_pct": counts["test"] / total * 100 if total else 0.0,
        })

        print(f"{year} {name}: train {counts['train']:,}, val {counts['val']:,} "
              f"({rows[-1]['val_pct']:.1f}%), test {counts['test']:,} ({rows[-1]['test_pct']:.1f}%)")

    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with rasterio.open(BLOCK_GRID_TIF) as src:
        grid = src.read(1)

    masks = {name: grid == code for code, name in SPLIT_NAMES.items()}
    rows = []

    for path in LABEL_RASTERS:
        rows.extend(count_year(path, masks))

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, float_format="%.4f")
    print(f"Wrote {OUT_CSV} ({len(rows):,} rows)")


if __name__ == "__main__":
    main()
