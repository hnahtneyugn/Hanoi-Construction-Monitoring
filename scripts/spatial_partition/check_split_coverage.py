import os
import rasterio

BLOCK_GRID_TIF = "../../data/phase3/block_grid.tif"
LABEL_RASTERS = [f"../../data/final_labels/label_{y}.tif" for y in range(2018, 2024)]
OUT_DIR = "../../data/phase3"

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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with rasterio.open(BLOCK_GRID_TIF) as src:
        grid = src.read(1)

    masks = {name: (grid == code) for code, name in SPLIT_NAMES.items()}
    rows = []

    for path in LABEL_RASTERS:
        year = os.path.basename(path).split("_")[1].split(".")[0]
        with rasterio.open(path) as src:
            lab = src.read(LABEL_BAND)
        print(f"Year {year}")
        print(f"{'class':<12}{'train':>14}{'val':>12}{'test':>12}"
              f"{'val%':>8}{'test%':>8}")
        for cls, cname in CLASS_NAMES.items():
            isc = lab == cls
            counts = {sp: int((isc & m).sum()) for sp, m in masks.items()}
            total = sum(counts.values())
            vpct = counts["val"] / total * 100 if total else 0.0
            tpct = counts["test"] / total * 100 if total else 0.0
            print(f"  {cname:<12}{counts['train']:>14,}{counts['val']:>12,}"
                  f"{counts['test']:>12,}{vpct:>7.1f}%{tpct:>7.1f}%")
            rows.append((year, cls, cname, counts["train"], counts["val"],
                         counts["test"], vpct, tpct))

    csv_path = os.path.join(OUT_DIR, "split_class_coverage.csv")
    with open(csv_path, "w") as f:
        f.write("year,class_id,class_name,train_px,val_px,test_px,val_pct,test_pct\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},"
                    f"{r[6]:.4f},{r[7]:.4f}\n")
    print(f"Wrote {csv_path}")

    print("Reading the result:")
    print("Healthy: val% and test% near 15% for every class, every year")
    print("Problem: test% below ~5% for Class 2, or a zero anywhere")


if __name__ == "__main__":
    main()
