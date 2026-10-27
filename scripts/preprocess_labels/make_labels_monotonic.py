import os
import numpy as np
import rasterio

LABEL_DIR = "../../data/final_labels"
TARGET_DIR = "../../data/labels_monotonic"

LABEL_FILENAME = "label_{year}.tif"
YEARS = [2018, 2019, 2020, 2021, 2022, 2023]

CLASS_BAND = 1
BUILT_CLASSES = (1, 2)
ROAD_CLASS = 3
INVALID_CLASS = 0


def label_path(directory, year):
    return os.path.join(directory, LABEL_FILENAME.format(year=year))


def read_label(year):
    with rasterio.open(label_path(LABEL_DIR, year)) as src:
        classes = src.read(CLASS_BAND)
        profile = src.profile.copy()
    return classes, profile


def write_label(year, classes, profile):
    profile.update(count=1, dtype="uint8", nodata=INVALID_CLASS, compress="lzw")
    with rasterio.open(label_path(TARGET_DIR, year), "w", **profile) as dst:
        dst.write(classes.astype(np.uint8), CLASS_BAND)
        dst.set_band_description(CLASS_BAND, "Labels")


def apply_carry(classes, carried_class):
    """Restore pixels built in an earlier year, with the class they last held.

    Only pixels valid this year are carried, so cloud holes stay holes. Pixels
    already built this year keep their own class, so a genuine class change is
    preserved. Road is excluded so class 3 stays constant.
    """
    valid = classes != INVALID_CLASS
    already_built = np.isin(classes, BUILT_CLASSES)
    is_road = classes == ROAD_CLASS
    to_carry = (carried_class > 0) & valid & ~already_built & ~is_road

    updated = classes.copy()
    updated[to_carry] = carried_class[to_carry]

    suppressed_road = int(np.count_nonzero((carried_class > 0) & valid & is_road))
    downgraded = int(np.count_nonzero((carried_class == 2) & (classes == 1)))
    return updated, int(np.count_nonzero(to_carry)), suppressed_road, downgraded


def update_carried(carried_class, updated):
    built_now = np.isin(updated, BUILT_CLASSES)
    seen = np.where(built_now, updated, 0).astype(np.uint8)
    return np.maximum(carried_class, seen)


def main():
    os.makedirs(TARGET_DIR, exist_ok=True)
    carried_class = None

    for year in YEARS:
        classes, profile = read_label(year)

        if carried_class is None:
            updated = classes
            n_carried = 0
            n_road = 0
            n_down = 0
            carried_class = np.zeros(classes.shape, dtype=np.uint8)
        else:
            updated, n_carried, n_road, n_down = apply_carry(classes, carried_class)

        n_before = int(np.count_nonzero(np.isin(classes, BUILT_CLASSES)))
        n_after = int(np.count_nonzero(np.isin(updated, BUILT_CLASSES)))
        n_class2_before = int(np.count_nonzero(classes == 2))
        n_class2_after = int(np.count_nonzero(updated == 2))
        n_road_after = int(np.count_nonzero(updated == ROAD_CLASS))

        carried_class = update_carried(carried_class, updated)

        write_label(year, updated, profile)
        print(
            f"{year} built_before {n_before:,} carried {n_carried:,} "
            f"built_after {n_after:,} class2_before {n_class2_before:,} "
            f"class2_after {n_class2_after:,} road {n_road_after:,} "
            f"road_suppressed {n_road:,} downgraded_2to1 {n_down:,}"
        )

    print(f"Done, written to {TARGET_DIR}")


if __name__ == "__main__":
    main()