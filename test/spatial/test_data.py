import os
from collections import defaultdict

OUT_DIR = "../../data/phase3"
PATCHES_CSV = os.path.join(OUT_DIR, "patches.csv")
LABEL_STATS_CSV = os.path.join(OUT_DIR, "patch_label_stats.csv")

MAX_INVALID_FRAC = 0.30
SPLITS = ("train", "val", "test")


def read_csv(path):
    rows, header = [], None
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split(",")
            if header is None:
                header = parts
                continue
            if parts and parts[0]:
                rows.append(dict(zip(header, parts)))
    return rows


def main():
    for p in (PATCHES_CSV, LABEL_STATS_CSV):
        if not os.path.exists(p):
            raise SystemExit(f"Missing {p}, run tile_patches.py first")

    split_of = {r["patch_id"]: r["split"] for r in read_csv(PATCHES_CSV)}
    stats = read_csv(LABEL_STATS_CSV)

    usable = defaultdict(int)
    with_c2 = defaultdict(int)
    c2_mass = defaultdict(float)
    years = set()

    for r in stats:
        sp = split_of.get(r["patch_id"])
        if sp is None:
            continue
        year = int(r["year"])
        years.add(year)
        if float(r["invalid_frac"]) > MAX_INVALID_FRAC:
            continue
        c2 = float(r["class2_frac"])
        usable[(sp, year)] += 1
        c2_mass[(sp, year)] += c2
        if c2 > 0:
            with_c2[(sp, year)] += 1

    print(f"Usable patches per split and year, invalid_frac <= {MAX_INVALID_FRAC}")
    print(f"{'year':<6}{'split':<7}{'usable':>8}{'with class2':>13}{'pct':>8}{'class2 px':>11}")
    for year in sorted(years):
        for sp in SPLITS:
            n, k = usable[(sp, year)], with_c2[(sp, year)]
            pct = k / n * 100 if n else 0.0
            px = c2_mass[(sp, year)] * 128 * 128
            print(f"{year:<6}{sp:<7}{n:>8}{k:>13}{pct:>7.1f}%{px:>11,.0f}")

    print("Verdict for the latest year")
    latest = max(years)
    k = with_c2[("test", latest)]
    px = c2_mass[("test", latest)] * 128 * 128
    print(f"Test patches containing class 2 in {latest}: {k}, holding {px:,.0f} class 2 pixels")
    if k >= 25:
        print("Thin but reportable, report class-wise IoU with error bars across seeds")
    elif k >= 15:
        print("Borderline, report pixel IoU alongside object-level detection rate")
    else:
        print("Too few, do not report class 2 pixel IoU as a headline metric")


if __name__ == "__main__":
    main()