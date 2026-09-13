import os
import numpy as np
import rasterio

try:
    from scipy.optimize import curve_fit
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
LABEL_PATTERN = "../../data/final_labels/label_{y}.tif"
OUT_DIR = "../../data/phase3"

# Years used for the BUILT field. Avoid 2018 and 2020: 12th_Sep.md records them
# at 55.87% and 62.39% background vs the 51.43% geometric baseline, i.e. heavy
# December cloud. Cloud holes are themselves spatially clustered and would
# contaminate the variogram with a cloud-shaped autocorrelation signal rather
# than an urban-fabric one.
BUILT_YEARS = [2019, 2021, 2022, 2023]

# Year pair for the CHANGE field. Both must be clean years (see above).
CHANGE_PAIR = (2019, 2023)

LABEL_BAND = 1
BUILT_CLASSES = (1, 2, 3)   # low-rise, high-rise, road
NODATA = 0                  # 12th_Sep.md: 0 = background/invalid

# Lags, in pixels. Log-spaced so the short end (where the rise happens) is
# well resolved without wasting effort at 10 km.
LAG_MIN_PX = 1
LAG_MAX_PX = 1000           # 10 km at 10 m/px
N_LAGS = 40

N_DIRECTIONS = 8            # directions averaged per lag (omnidirectional)
SUBSAMPLE_STRIDE = 6        # take every Nth pixel; controls speed vs precision
MIN_PAIRS = 20_000          # below this a lag estimate is reported but flagged

SEED = 20260912


def load_field(field):
    """Return (values float32, valid bool) for the requested field."""
    if field == "built":
        stacks, valids = [], []
        for y in BUILT_YEARS:
            path = LABEL_PATTERN.format(y=y)
            if not os.path.exists(path):
                raise SystemExit(f"Missing {path}")
            with rasterio.open(path) as src:
                lab = src.read(LABEL_BAND)
                px_m = abs(src.transform[0])
            stacks.append(np.isin(lab, BUILT_CLASSES).astype(np.float32))
            valids.append(lab != NODATA)
        # Average across years: reduces per-year label noise (6th_Sep.md
        # documents year-to-year height flicker near the 30 m threshold)
        # without smoothing spatially, which would corrupt the variogram.
        valid = np.logical_and.reduce(valids)
        z = np.mean(stacks, axis=0)
        return z, valid, px_m

    if field == "change":
        ya, yb = CHANGE_PAIR
        arrs, valids = [], []
        for y in (ya, yb):
            path = LABEL_PATTERN.format(y=y)
            if not os.path.exists(path):
                raise SystemExit(f"Missing {path}")
            with rasterio.open(path) as src:
                lab = src.read(LABEL_BAND)
                px_m = abs(src.transform[0])
            arrs.append(np.isin(lab, BUILT_CLASSES))
            valids.append(lab != NODATA)
        valid = valids[0] & valids[1]
        # new built-up only (0 -> 1). Losses are demolition, a different
        # process with different spatial structure; mixing them would blur
        # the variogram.
        z = (~arrs[0] & arrs[1]).astype(np.float32)
        return z, valid, px_m

    raise ValueError(field)


def empirical_variogram(z, valid, lags_px, rng):
    """Omnidirectional semivariogram by random-direction pixel shifts."""
    s = SUBSAMPLE_STRIDE
    gammas, counts = [], []

    for h in lags_px:
        num, den = 0.0, 0
        # Evenly spread directions, with a random phase offset so consecutive
        # lags do not all sample the same handful of axes (which would alias
        # against Hanoi's street grid orientation).
        phase = rng.uniform(0, 2 * np.pi)
        for k in range(N_DIRECTIONS):
            ang = phase + k * np.pi / N_DIRECTIONS   # 0..pi; +pi is the same pair
            dr = int(round(h * np.sin(ang)))
            dc = int(round(h * np.cos(ang)))
            if dr == 0 and dc == 0:
                continue

            # Overlapping slices for the shifted comparison
            r0a, r1a = max(0, -dr), z.shape[0] - max(0, dr)
            c0a, c1a = max(0, -dc), z.shape[1] - max(0, dc)
            if r1a - r0a < 2 or c1a - c0a < 2:
                continue

            a = z[r0a:r1a:s, c0a:c1a:s]
            va = valid[r0a:r1a:s, c0a:c1a:s]
            b = z[r0a + dr:r1a + dr:s, c0a + dc:c1a + dc:s]
            vb = valid[r0a + dr:r1a + dr:s, c0a + dc:c1a + dc:s]

            both = va & vb
            n = int(both.sum())
            if n == 0:
                continue
            d = a[both] - b[both]
            num += float(np.dot(d, d))
            den += n

        if den == 0:
            gammas.append(np.nan)
            counts.append(0)
        else:
            gammas.append(0.5 * num / den)
            counts.append(den)

    return np.array(gammas), np.array(counts)


def exponential_model(h, nugget, sill, rng_):
    """Practical range convention: gamma reaches ~95% of sill at h = rng_."""
    return nugget + (sill - nugget) * (1.0 - np.exp(-3.0 * h / rng_))


def spherical_model(h, nugget, sill, rng_):
    out = np.empty_like(h, dtype=float)
    inside = h < rng_
    r = h[inside] / rng_
    out[inside] = nugget + (sill - nugget) * (1.5 * r - 0.5 * r ** 3)
    out[~inside] = sill
    return out


def fit_range(lag_m, gamma, counts):
    """Returns dict of fitted ranges in metres, or {} if fitting unavailable."""
    ok = np.isfinite(gamma) & (counts >= MIN_PAIRS)
    if ok.sum() < 6 or not HAVE_SCIPY:
        return {}
    x, y = lag_m[ok], gamma[ok]
    sill0 = float(np.nanmax(y))
    p0 = [max(y.min(), 1e-6), sill0, float(np.median(x))]
    bounds = ([0, 0, x.min()], [sill0 * 2 + 1e-9, sill0 * 4 + 1e-9, x.max() * 5])

    out = {}
    for name, fn in (("exponential", exponential_model),
                     ("spherical", spherical_model)):
        try:
            popt, _ = curve_fit(fn, x, y, p0=p0, bounds=bounds, maxfev=20000)
            resid = y - fn(x, *popt)
            ss_res = float(np.dot(resid, resid))
            ss_tot = float(np.dot(y - y.mean(), y - y.mean()))
            out[name] = {
                "nugget": float(popt[0]),
                "sill": float(popt[1]),
                "range_m": float(popt[2]),
                "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            }
        except Exception as e:
            out[name] = {"error": str(e)}
    return out


def empirical_range(lag_m, gamma, counts, frac=0.95):
    """Model-free fallback: first lag reaching `frac` of the observed plateau."""
    ok = np.isfinite(gamma) & (counts >= MIN_PAIRS)
    if ok.sum() < 3:
        return None
    x, y = lag_m[ok], gamma[ok]
    plateau = float(np.median(y[-max(3, len(y) // 5):]))  # mean of the tail
    hit = np.where(y >= frac * plateau)[0]
    return float(x[hit[0]]) if len(hit) else None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    lags_px = np.unique(
        np.round(np.logspace(np.log10(LAG_MIN_PX), np.log10(LAG_MAX_PX), N_LAGS))
    ).astype(int)

    results = {}
    for field in ("built", "change"):
        print("=" * 78)
        print(f"FIELD: {field}")
        print("=" * 78)
        z, valid, px_m = load_field(field)
        print(f"  valid pixels : {int(valid.sum()):,} "
              f"({valid.sum() / valid.size * 100:.2f}% of raster)")
        print(f"  field mean   : {float(z[valid].mean()):.5f}")
        if field == "change":
            print(f"  (that is the new-built-up rate between "
                  f"{CHANGE_PAIR[0]} and {CHANGE_PAIR[1]})")
        print(f"  pixel size   : {px_m} m")
        print(f"  lags         : {lags_px[0]}..{lags_px[-1]} px "
              f"({lags_px[0] * px_m:.0f}..{lags_px[-1] * px_m:.0f} m), "
              f"{len(lags_px)} bins, {N_DIRECTIONS} directions, "
              f"stride {SUBSAMPLE_STRIDE}")
        print("  computing...")

        gamma, counts = empirical_variogram(z, valid, lags_px, rng)
        lag_m = lags_px * px_m

        csv_path = os.path.join(OUT_DIR, f"variogram_{field}.csv")
        with open(csv_path, "w") as f:
            f.write(f"# field={field} px_m={px_m} stride={SUBSAMPLE_STRIDE} "
                    f"dirs={N_DIRECTIONS} seed={SEED}\n")
            f.write("lag_px,lag_m,gamma,n_pairs\n")
            for lp, lm, g, c in zip(lags_px, lag_m, gamma, counts):
                f.write(f"{lp},{lm:.1f},{g:.8f},{c}\n")
        print(f"  wrote {csv_path}")

        thin = [(lp, lm, g, c) for lp, lm, g, c in
                zip(lags_px, lag_m, gamma, counts)][::max(1, len(lags_px) // 12)]
        print(f"  {'lag_m':>9} {'gamma':>12} {'n_pairs':>14}")
        for lp, lm, g, c in thin:
            flag = "" if c >= MIN_PAIRS else "  (few pairs)"
            print(f"  {lm:>9.0f} {g:>12.6f} {c:>14,}{flag}")

        fits = fit_range(lag_m, gamma, counts)
        emp = empirical_range(lag_m, gamma, counts)
        print()
        print("  RANGE ESTIMATES")
        if not HAVE_SCIPY:
            print("    scipy unavailable -- model fitting skipped")
        for name, d in fits.items():
            if "error" in d:
                print(f"    {name:<12}: fit failed ({d['error'][:50]})")
            else:
                print(f"    {name:<12}: range = {d['range_m']:8.0f} m   "
                      f"(nugget {d['nugget']:.5f}, sill {d['sill']:.5f}, "
                      f"R2 {d['r2']:.4f})")
        if emp is not None:
            print(f"    {'empirical':<12}: range = {emp:8.0f} m   "
                  f"(first lag at 95% of observed plateau)")
        results[field] = {"fits": fits, "empirical": emp,
                          "lag_m": lag_m, "gamma": gamma,
                          "counts": counts, "px_m": px_m}
        print()

    # ------------------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------------------
    print("=" * 78)
    print("RECOMMENDATION")
    print("=" * 78)
    cands = []
    for field, r in results.items():
        for name, d in r["fits"].items():
            if "range_m" in d:
                cands.append((field, name, d["range_m"]))
        if r["empirical"] is not None:
            cands.append((field, "empirical", r["empirical"]))
    if not cands:
        print("No usable range estimate. Inspect variogram_*.csv by hand.")
        return

    px_m = results["built"]["px_m"]
    chosen_m = max(c[2] for c in cands)
    chosen_px = int(np.ceil(chosen_m / px_m))
    print(f"Largest estimated range across fields/models: {chosen_m:.0f} m "
          f"({chosen_px} px)")
    print()
    print(f"  BUFFER_PX  >= {chosen_px}   "
          f"(Roberts et al. 2017: buffer ~ autocorrelation range)")
    print(f"  Roadmap currently specifies BUFFER_PX = 3 ({3 * px_m:.0f} m), "
          f"which is {chosen_m / (3 * px_m):.0f}x too small if this holds.")
    print()
    print(f"  Block size should be SUBSTANTIALLY larger than {chosen_m:.0f} m.")
    print(f"  A 15x15 grid over Hanoi gives ~5.5 km blocks "
          f"(= {5500 / chosen_m:.1f}x the range).")
    print("    ratio >= 5  : 15x15 is defensible")
    print("    ratio 2-5   : defensible but tight -- say so in the write-up")
    print("    ratio < 2   : 15x15 is too fine; use a coarser grid (e.g. 8x8)")
    print()
    print("  Also check the buffer is affordable at your patch size:")
    for ps in (128, 256):
        need = ps + 2 * chosen_px
        print(f"    patch {ps:>3} px: needs >= {need} px "
              f"({need * px_m / 1000:.2f} km) of block per patch row/col")
    print()
    print("CAVEAT to carry into the methodology: this is the autocorrelation")
    print("range of the RAW LABEL FIELD, not of model residuals. Roberts et al.")
    print("specify residuals. Raw-field range is an overestimate, so this")
    print("buffer is conservative -- state it as an approximation.")

    if HAVE_MPL:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, (field, r) in zip(axes, results.items()):
            ok = r["counts"] >= MIN_PAIRS
            ax.plot(r["lag_m"][ok], r["gamma"][ok], "o-", ms=3, lw=1)
            for name, d in r["fits"].items():
                if "range_m" in d:
                    ax.axvline(d["range_m"], ls="--", lw=1,
                               label=f"{name} range {d['range_m']:.0f} m")
            ax.set_xscale("log")
            ax.set_xlabel("lag distance (m)")
            ax.set_ylabel("semivariance")
            ax.set_title(f"{field}")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        p = os.path.join(OUT_DIR, "variogram.png")
        fig.savefig(p, dpi=150)
        print(f"\nWrote {p}")
    else:
        print("\nmatplotlib unavailable -- plot skipped (CSVs still written).")


if __name__ == "__main__":
    main()
