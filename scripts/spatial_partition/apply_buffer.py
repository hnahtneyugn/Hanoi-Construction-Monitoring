import os
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_cdt

OUT_DIR = "../../data/phase3"
BLOCK_GRID_TIF = os.path.join(OUT_DIR, "block_grid.tif")

BUFFER_PX = 100
PATCH_SIZE = 128

SPLIT_NAMES = {1: "train", 2: "val", 3: "test"}


def chessboard_distance_to(mask):
    return distance_transform_cdt(~mask, metric="chessboard")


def build_usable(grid, present: list):
    usable = np.zeros_like(grid, dtype=np.uint8)
    removed = np.zeros(grid.shape, dtype=bool)

    for code in present:
        own = grid == code
        other = np.isin(grid, [c for c in present if c != code])

        if other.any():
            keep = own & (chessboard_distance_to(other) > BUFFER_PX)
        else:
            keep = own

        usable[keep] = code
        removed |= own & ~keep

        n_own, n_keep = int(own.sum()), int(keep.sum())
        print(f"{SPLIT_NAMES[code]}: {n_own:,} px to {n_keep:,} px kept, "
              f"{(n_own - n_keep) / n_own * 100:.2f}% removed")

    return usable, removed


def verify(usable, present: list, px_m: float):
    all_separated = True

    for i, a in enumerate(present):
        for b in present[i + 1:]:
            mask_a, mask_b = usable == a, usable == b

            if not mask_a.any() or not mask_b.any():
                print(f"{SPLIT_NAMES[a]} vs {SPLIT_NAMES[b]}: one side empty, skipped")
                continue

            distances = chessboard_distance_to(mask_b)[mask_a]
            worst = int(distances.min())
            p1 = int(np.percentile(distances, 1))
            separated = worst > BUFFER_PX
            all_separated &= separated

            print(f"{SPLIT_NAMES[a]} vs {SPLIT_NAMES[b]}: worst {worst} px = {worst * px_m:.0f} m, "
                  f"p1 {p1} px = {p1 * px_m:.0f} m, {'ok' if separated else 'FAIL'}")

    return all_separated


def report_blocks(usable, present: list, px_m: float):
    for code in present:
        n = int((usable == code).sum())
        area = n * px_m * px_m / 1e6
        capacity = n // (PATCH_SIZE * PATCH_SIZE)
        print(f"{SPLIT_NAMES[code]}: {n:,} px = {area:.0f} km2, at most {capacity:,} patches "
              f"of {PATCH_SIZE} px assuming perfect packing")


def write_raster(path: str, data, profile: dict, legend: str, tags: dict = None):
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(legend=legend, **(tags or {}))

    print(f"Wrote {path} ({legend})")


def main():
    if not os.path.exists(BLOCK_GRID_TIF):
        raise SystemExit(f"Missing {BLOCK_GRID_TIF}, run split_blocks.py first")

    with rasterio.open(BLOCK_GRID_TIF) as src:
        grid = src.read(1)
        profile = src.profile.copy()
        px_m = abs(src.transform[0])

    print(f"Buffer: {BUFFER_PX} px = {BUFFER_PX * px_m:.0f} m")
    print(f"Patch: {PATCH_SIZE} px = {PATCH_SIZE * px_m / 1000:.2f} km")
    print(f"Buffer is {BUFFER_PX / PATCH_SIZE * 100:.1f}% of patch width")

    present = sorted(code for code in SPLIT_NAMES if (grid == code).any())
    if not present:
        raise SystemExit("block_grid.tif contains no assigned blocks")

    usable, removed = build_usable(grid, present)

    if not verify(usable, present, px_m):
        raise SystemExit("Measured separation does not exceed the buffer, do not proceed")

    print("All pairwise separations exceed the buffer")
    report_blocks(usable, present, px_m)

    profile.update(count=1, dtype="uint8", nodata=0, compress="lzw")
    write_raster(os.path.join(OUT_DIR, "usable_mask.tif"), usable, profile,
                 "0=unusable 1=train 2=val 3=test", {"buffer_px": str(BUFFER_PX)})

    qa = np.zeros(grid.shape, dtype=np.uint8)
    qa[usable > 0] = 1
    qa[removed] = 2
    write_raster(os.path.join(OUT_DIR, "buffer_qa.tif"), qa, profile,
                 "0=none 1=kept 2=removed_by_buffer")


if __name__ == "__main__":
    main()
