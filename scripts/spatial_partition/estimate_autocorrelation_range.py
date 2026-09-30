import os
import numpy as np
import rasterio
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL_PATTERN = "../../data/final_labels/label_{y}.tif"
OUT_DIR = "../../data/phase3"

BUILT_YEARS = [2019, 2021, 2022, 2023]
CHANGE_PAIR = (2019, 2023)

LABEL_BAND = 1
BUILT_CLASSES = (1, 2, 3)
NODATA = 0

# Log-spaced lags, so the short end where the rise happens is well resolved
# without wasting effort at 10 km.
LAG_MIN_PX = 1
LAG_MAX_PX = 1000
N_LAGS = 40

N_DIRECTIONS = 8
SUBSAMPLE_STRIDE = 6
MIN_PAIRS = 20_000

SEED = 20260912

FIELDS = ("built", "change")


def load_built():
    stacks, valids, px_m = [], [], None

    for y in BUILT_YEARS:
        path = LABEL_PATTERN.format(y=y)
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}")

        with rasterio.open(path) as src:
            lab = src.read(LABEL_BAND)
            px_m = abs(src.transform[0])

        stacks.append(np.isin(lab, BUILT_CLASSES).astype(np.float32))
        valids.append(lab != NODATA)

    # Averaging across years reduces per-year label noise without smoothing
    # spatially, which would corrupt the variogram.
    return np.mean(stacks, axis=0), np.logical_and.reduce(valids), px_m


def load_change():
    arrays, valids, px_m = [], [], None

    for y in CHANGE_PAIR:
        path = LABEL_PATTERN.format(y=y)
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}")

        with rasterio.open(path) as src:
            lab = src.read(LABEL_BAND)
            px_m = abs(src.transform[0])

        arrays.append(np.isin(lab, BUILT_CLASSES))
        valids.append(lab != NODATA)

    # New built-up only. Losses are demolition, a different process with
    # different spatial structure, and mixing them would blur the variogram.
    field = (~arrays[0] & arrays[1]).astype(np.float32)

    return field, valids[0] & valids[1], px_m


def load_field(field: str):
    if field == "built":
        return load_built()
    if field == "change":
        return load_change()
    raise ValueError(f"Unknown field {field}")


def empirical_variogram(z, valid, lags_px, rng):
    stride = SUBSAMPLE_STRIDE
    gammas, counts = [], []

    for lag in lags_px:
        total, n_pairs = 0.0, 0

        # A random phase per lag stops consecutive lags sampling the same few
        # axes, which would alias against Hanoi's street grid orientation.
        phase = rng.uniform(0, 2 * np.pi)

        for k in range(N_DIRECTIONS):
            angle = phase + k * np.pi / N_DIRECTIONS
            dr = int(round(lag * np.sin(angle)))
            dc = int(round(lag * np.cos(angle)))

            if dr == 0 and dc == 0:
                continue

            r0, r1 = max(0, -dr), z.shape[0] - max(0, dr)
            c0, c1 = max(0, -dc), z.shape[1] - max(0, dc)

            if r1 - r0 < 2 or c1 - c0 < 2:
                continue

            a = z[r0:r1:stride, c0:c1:stride]
            b = z[r0 + dr:r1 + dr:stride, c0 + dc:c1 + dc:stride]
            both = valid[r0:r1:stride, c0:c1:stride] & valid[r0 + dr:r1 + dr:stride, c0 + dc:c1 + dc:stride]

            if not both.any():
                continue

            diff = a[both] - b[both]
            total += float(np.dot(diff, diff))
            n_pairs += int(both.sum())

        gammas.append(0.5 * total / n_pairs if n_pairs else np.nan)
        counts.append(n_pairs)

    return np.array(gammas), np.array(counts)


def exponential_model(h, nugget, sill, range_m):
    return nugget + (sill - nugget) * (1.0 - np.exp(-3.0 * h / range_m))


def spherical_model(h, nugget, sill, range_m):
    out = np.empty_like(h, dtype=float)
    inside = h < range_m
    r = h[inside] / range_m
    out[inside] = nugget + (sill - nugget) * (1.5 * r - 0.5 * r ** 3)
    out[~inside] = sill
    return out


def fit_range(lag_m, gamma, counts):
    usable = np.isfinite(gamma) & (counts >= MIN_PAIRS)

    if usable.sum() < 6:
        return {}

    x, y = lag_m[usable], gamma[usable]
    sill = float(np.nanmax(y))
    start = [max(y.min(), 1e-6), sill, float(np.median(x))]
    bounds = ([0, 0, x.min()], [sill * 2 + 1e-9, sill * 4 + 1e-9, x.max() * 5])

    fits = {}
    for name, model in (("exponential", exponential_model), ("spherical", spherical_model)):
        try:
            params, _ = curve_fit(model, x, y, p0=start, bounds=bounds, maxfev=20000)
            residual = y - model(x, *params)
            ss_res = float(np.dot(residual, residual))
            ss_tot = float(np.dot(y - y.mean(), y - y.mean()))
            fits[name] = {
                "nugget": float(params[0]),
                "sill": float(params[1]),
                "range_m": float(params[2]),
                "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            }
        except Exception as e:
            fits[name] = {"error": str(e)}

    return fits


def empirical_range(lag_m, gamma, counts, fraction=0.95):
    usable = np.isfinite(gamma) & (counts >= MIN_PAIRS)

    if usable.sum() < 3:
        return None

    x, y = lag_m[usable], gamma[usable]
    plateau = float(np.median(y[-max(3, len(y) // 5):]))
    reached = np.where(y >= fraction * plateau)[0]

    return float(x[reached[0]]) if len(reached) else None


def write_variogram_csv(field: str, px_m: float, lags_px, lag_m, gamma, counts):
    path = os.path.join(OUT_DIR, f"variogram_{field}.csv")

    with open(path, "w") as f:
        f.write(f"# field={field} px_m={px_m} stride={SUBSAMPLE_STRIDE} "
                f"dirs={N_DIRECTIONS} seed={SEED}\n")
        f.write("lag_px,lag_m,gamma,n_pairs\n")
        for lp, lm, g, c in zip(lags_px, lag_m, gamma, counts):
            f.write(f"{lp},{lm:.1f},{g:.8f},{c}\n")

    print(f"Wrote {path}")


def report_ranges(field: str, fits: dict, empirical: float):
    for name, fit in fits.items():
        if "error" in fit:
            print(f"{field} {name}: fit failed ({fit['error'][:50]})")
        else:
            print(f"{field} {name}: range {fit['range_m']:.0f} m, nugget {fit['nugget']:.5f}, "
                  f"sill {fit['sill']:.5f}, R2 {fit['r2']:.4f}")

    if empirical is not None:
        print(f"{field} empirical: range {empirical:.0f} m, first lag at 95% of the observed plateau")


def recommend_buffer(results: dict):
    candidates = []

    for field, r in results.items():
        for name, fit in r["fits"].items():
            if "range_m" in fit:
                candidates.append(fit["range_m"])
        if r["empirical"] is not None:
            candidates.append(r["empirical"])

    if not candidates:
        print("No usable range estimate, inspect variogram_*.csv by hand")
        return

    px_m = results["built"]["px_m"]
    chosen_m = max(candidates)
    chosen_px = int(np.ceil(chosen_m / px_m))

    print(f"Largest range across fields and models: {chosen_m:.0f} m = {chosen_px} px")
    print(f"Buffer should be at least {chosen_px} px, per Roberts et al. 2017")
    print(f"A 15x15 grid gives ~5.5 km blocks, {5500 / chosen_m:.1f} times the range")

    for patch_size in (128, 256):
        needed = patch_size + 2 * chosen_px
        print(f"Patch {patch_size} px needs at least {needed} px = {needed * px_m / 1000:.2f} km of block")


def plot_variograms(results: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, (field, r) in zip(axes, results.items()):
        usable = r["counts"] >= MIN_PAIRS
        ax.plot(r["lag_m"][usable], r["gamma"][usable], "o-", ms=3, lw=1)

        for name, fit in r["fits"].items():
            if "range_m" in fit:
                ax.axvline(fit["range_m"], ls="--", lw=1, label=f"{name} range {fit['range_m']:.0f} m")

        ax.set_xscale("log")
        ax.set_xlabel("lag distance (m)")
        ax.set_ylabel("semivariance")
        ax.set_title(field)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "variogram.png")
    fig.savefig(path, dpi=150)

    print(f"Wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    lags_px = np.unique(
        np.round(np.logspace(np.log10(LAG_MIN_PX), np.log10(LAG_MAX_PX), N_LAGS))
    ).astype(int)

    results = {}

    for field in FIELDS:
        z, valid, px_m = load_field(field)

        print(f"Field {field}: {int(valid.sum()):,} valid px "
              f"({valid.sum() / valid.size * 100:.2f}% of raster), mean {float(z[valid].mean()):.5f}")
        print(f"Lags: {lags_px[0]} to {lags_px[-1]} px = {lags_px[0] * px_m:.0f} to {lags_px[-1] * px_m:.0f} m, "
              f"{len(lags_px)} bins, {N_DIRECTIONS} directions, stride {SUBSAMPLE_STRIDE}")
        print(f"Computing {field} variogram...")

        gamma, counts = empirical_variogram(z, valid, lags_px, rng)
        lag_m = lags_px * px_m

        write_variogram_csv(field, px_m, lags_px, lag_m, gamma, counts)

        fits = fit_range(lag_m, gamma, counts)
        empirical = empirical_range(lag_m, gamma, counts)
        report_ranges(field, fits, empirical)

        results[field] = {
            "fits": fits,
            "empirical": empirical,
            "lag_m": lag_m,
            "gamma": gamma,
            "counts": counts,
            "px_m": px_m,
        }

    recommend_buffer(results)
    plot_variograms(results)


if __name__ == "__main__":
    main()
