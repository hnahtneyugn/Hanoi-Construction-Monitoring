import os
import pandas as pd

OUT_DIR = "../../data/phase3"
PATCHES_CSV = os.path.join(OUT_DIR, "patches.csv")
LABEL_STATS_CSV = os.path.join(OUT_DIR, "patch_label_stats.csv")

MAX_INVALID_FRAC = 0.30
PATCH_SIZE = 128
SPLITS = ("train", "val", "test")


def load_usable():
    patches = pd.read_csv(PATCHES_CSV, comment="#", dtype={"patch_id": str})
    stats = pd.read_csv(LABEL_STATS_CSV, comment="#", dtype={"patch_id": str})

    merged = stats.merge(patches[["patch_id", "split"]], on="patch_id", how="inner")

    return merged[merged["invalid_frac"] <= MAX_INVALID_FRAC]


def summarise(usable: pd.DataFrame):
    summary = usable.groupby(["year", "split"]).agg(
        usable=("patch_id", "size"),
        with_class2=("class2_frac", lambda s: int((s > 0).sum())),
        class2_px=("class2_frac", lambda s: s.sum() * PATCH_SIZE * PATCH_SIZE),
    ).reset_index()

    summary["pct_with_class2"] = summary["with_class2"] / summary["usable"] * 100

    return summary


def main():
    for path in (PATCHES_CSV, LABEL_STATS_CSV):
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}, run tile_patches.py first")

    usable = load_usable()
    summary = summarise(usable)

    print(f"Usable patches per split and year, invalid_frac at most {MAX_INVALID_FRAC}")

    for row in summary.itertuples(index=False):
        print(f"{row.year} {row.split}: {row.usable:,} usable, {row.with_class2:,} with class 2 "
              f"({row.pct_with_class2:.1f}%), {row.class2_px:,.0f} class 2 px")

    latest = summary["year"].max()
    test_latest = summary[(summary["year"] == latest) & (summary["split"] == "test")].iloc[0]

    print(f"Test patches containing class 2 in {latest}: {test_latest.with_class2}, "
          f"holding {test_latest.class2_px:,.0f} class 2 pixels")


if __name__ == "__main__":
    main()
