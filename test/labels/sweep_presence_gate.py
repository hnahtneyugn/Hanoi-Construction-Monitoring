import os
import numpy as np
import rasterio

from rasterio.windows import Window

BASE_DIR = "../../data/open_buildings_temporal_v1"
SENTINEL_DIR = "../../data/sentinel2_processed"

YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
MONTHS = [1, 2, 2, 1, 1, 2]

NDVI_BAND = 1
MNDWI_BAND = 2
HEIGHT_BAND = 2
PRESENCE_BAND = 3

VEG_THRESH = 0.5
WATER_THRESH = 0.1
TALL_THRESH = 30.0

STRIPE_ROWS = 512
N_BINS = 100
THRESHOLDS = np.round(np.arange(0.0, 1.0001, 0.05), 2)

SWEEP_PATH = "gate_sweep.csv"
HIST_PATH = "gate_presence_hist.csv"


def stripes(height):
    for row in range(0, height, STRIPE_ROWS):
        yield row, min(STRIPE_ROWS, height - row)


def accumulate_year(year, month):
    buildings_tif = os.path.join(BASE_DIR, f"OpenBuildingsV1_{year}.tif")
    indices_tif = os.path.join(SENTINEL_DIR, f"S2_{year}_{month:02d}_indices.tif")

    removed = np.zeros(THRESHOLDS.size, dtype=np.int64)
    removed_tall = np.zeros(THRESHOLDS.size, dtype=np.int64)
    hist = np.zeros(N_BINS, dtype=np.int64)
    n_building = 0
    n_gated_pop = 0

    with rasterio.open(buildings_tif) as src_bldg, rasterio.open(indices_tif) as src_idx:
        if src_bldg.shape != src_idx.shape:
            raise ValueError(f"shape_mismatch_buildings={src_bldg.shape}_s2={src_idx.shape}")
        height, width = src_bldg.shape

        for row, rows in stripes(height):
            window = Window(0, row, width, rows)
            presence = src_bldg.read(PRESENCE_BAND, window=window).astype(np.float32)
            bld_height = src_bldg.read(HEIGHT_BAND, window=window).astype(np.float32)
            ndvi = src_idx.read(NDVI_BAND, window=window).astype(np.float32)
            mndwi = src_idx.read(MNDWI_BAND, window=window).astype(np.float32)

            is_building = np.isfinite(presence) & (presence > 0)
            veg_or_water = (ndvi > VEG_THRESH) | (mndwi > WATER_THRESH)
            gated_pop = is_building & veg_or_water
            tall = np.isfinite(bld_height) & (bld_height >= TALL_THRESH)

            n_building += int(np.count_nonzero(is_building))
            n_gated_pop += int(np.count_nonzero(gated_pop))

            values = presence[gated_pop]
            if values.size:
                counts, _ = np.histogram(values, bins=N_BINS, range=(0.0, 1.0))
                hist += counts

            for i, threshold in enumerate(THRESHOLDS):
                hit = gated_pop & (presence < threshold)
                removed[i] += int(np.count_nonzero(hit))
                removed_tall[i] += int(np.count_nonzero(hit & tall))

    return n_building, n_gated_pop, removed, removed_tall, hist


def percentiles_from_hist(hist, wanted):
    total = hist.sum()
    if total == 0:
        return {q: float("nan") for q in wanted}
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    cumulative = np.cumsum(hist) / total
    out = {}
    for q in wanted:
        idx = int(np.searchsorted(cumulative, q / 100.0))
        idx = min(idx, N_BINS - 1)
        out[q] = float(edges[idx + 1])
    return out


def write_sweep(rows):
    with open(SWEEP_PATH, "w") as handle:
        handle.write("year,threshold,n_building,n_gated_pop,n_removed,n_removed_tall,n_retained,frac_removed\n")
        for row in rows:
            handle.write(",".join(str(value) for value in row) + "\n")


def write_hist(rows):
    with open(HIST_PATH, "w") as handle:
        handle.write("year,bin_low,bin_high,count\n")
        for row in rows:
            handle.write(",".join(str(value) for value in row) + "\n")


def main():
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    sweep_rows = []
    hist_rows = []

    for year, month in zip(YEARS, MONTHS):
        print(f"processing={year}-{month:02d}")
        n_building, n_gated_pop, removed, removed_tall, hist = accumulate_year(year, month)
        print(f"{year} building_px {n_building:,} gated_population {n_gated_pop:,}")

        quantiles = percentiles_from_hist(hist, [10, 25, 50, 75, 90])
        parts = " ".join(f"p{q}={quantiles[q]:.2f}" for q in sorted(quantiles))
        print(f"{year} presence_percentiles_in_gated_population {parts}")

        for i, threshold in enumerate(THRESHOLDS):
            retained = n_building - int(removed[i])
            frac = removed[i] / n_building if n_building else 0.0
            sweep_rows.append([
                year,
                f"{threshold:.2f}",
                n_building,
                n_gated_pop,
                int(removed[i]),
                int(removed_tall[i]),
                retained,
                round(frac, 6),
            ])
            print(
                f"{year} t={threshold:.2f} removed={int(removed[i]):,} "
                f"removed_tall={int(removed_tall[i]):,} retained={retained:,} frac={frac:.4f}"
            )

        for b in range(N_BINS):
            hist_rows.append([year, f"{edges[b]:.2f}", f"{edges[b + 1]:.2f}", int(hist[b])])

    write_sweep(sweep_rows)
    write_hist(hist_rows)
    print(f"written={SWEEP_PATH} and {HIST_PATH}")


if __name__ == "__main__":
    main()
