"""
Chapter 5 figures, from metrics.json files and CSVs already on disk.

CPU only. No GPU, no checkpoints needed for the first five figures.

Two arm comparisons use a validated colour blind safe pair plus line style, so
they survive greyscale printing. Class wise comparisons are faceted into small
multiples rather than six colours in one axes, because six mutually adjacent
land cover categories cannot be made colour blind separable; that was tested
against six candidate palettes and all of them fail.

Bare land is #B07A1E rather than the original #CCB373, which had 1.99 to 1
contrast against white paper and was close to invisible in print.

Missing inputs are skipped with a message rather than failing the run. Edit
RUN_MAP to match the real run directory names before the first use.
"""

import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ARM_COLORS = {"supervised": "#0072B2", "proposed": "#D55E00"}
ARM_STYLES = {"supervised": "-", "proposed": "--"}
CLASS_NAMES = ["low_rise", "high_rise", "road", "bare_or_fallow", "vegetation", "water"]
CLASS_COLORS = ["#D9594D", "#8C1A73", "#737373", "#B07A1E", "#40994D", "#3373CC"]

RUN_MAP = {
    "seeds": {
        "supervised": ["supervised_only_seed0", "supervised_only_seed1", "supervised_only_seed2"],
        "proposed": ["proposed_extra_seed0", "proposed_extra_seed1", "proposed_extra_seed2"],
    },
    "fractions": {
        "supervised": {
            10: ["supervised_frac10_seed0", "supervised_frac10_s7_seed0"],
            40: ["supervised_frac40_seed0"],
            100: ["supervised_only_seed0"],
        },
        "proposed": {
            10: ["proposed_frac10_seed0", "proposed_frac10_s7_seed0"],
            40: ["proposed_frac40_seed0"],
            100: ["proposed_extra_seed0"],
        },
    },
    "effect_size": {
        "remove_optical": "s1_only_seed0",
        "labels_10pct": "supervised_frac10_seed0",
        "remove_radar": "s2_only_seed0",
        "lambda_0p1": "proposed_lam0p1_seed0",
        "quarter_params": "supervised_half_seed0",
        "labels_40pct": "supervised_frac40_seed0",
        "consistency_0p01": "proposed_extra_seed0",
    },
    "reference": "supervised_only_seed0",
}

METRIC_KEYS = [f"iou_class{i + 1}" for i in range(6)]
FIGSIZE_WIDE = (7.0, 4.0)
FIGSIZE_FACET = (9.0, 5.5)
DPI = 200


def load_metrics(runs_dir, name):
    for candidate in ("eval_test/metrics.json", "metrics.json"):
        path = os.path.join(runs_dir, name, candidate)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    print(f"missing_metrics={name}")
    return None


def mean_sd(values):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return np.nan, np.nan
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def style_axes(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)
    ax.grid(True, axis="y", color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"wrote={path}")


def fig_seed_spread(runs_dir, out_dir):
    data = {}
    for arm, names in RUN_MAP["seeds"].items():
        rows = [r for r in (load_metrics(runs_dir, n) for n in names) if r]
        if not rows:
            return
        data[arm] = rows
    metrics = ["miou", "change_f1"] + METRIC_KEYS
    labels = ["mIoU", "change F1"] + CLASS_NAMES
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    width = 0.36
    for i, (arm, rows) in enumerate(data.items()):
        means, sds = [], []
        for key in metrics:
            m, s = mean_sd([r.get(key) for r in rows])
            means.append(m)
            sds.append(s)
        ax.bar(x + (i - 0.5) * width, means, width * 0.92, yerr=sds, capsize=3,
               color=ARM_COLORS[arm], label=f"{arm} (n={len(rows)})",
               edgecolor="white", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    style_axes(ax, "", "score", "Seed spread, mean and standard deviation")
    ax.legend(fontsize=8, frameon=False)
    save(fig, out_dir, "fig_seed_spread.png")


def pooled_sd(runs_dir, key="miou"):
    sup = [load_metrics(runs_dir, n) for n in RUN_MAP["seeds"]["supervised"]]
    pro = [load_metrics(runs_dir, n) for n in RUN_MAP["seeds"]["proposed"]]
    _, sd_s = mean_sd([r.get(key) for r in sup if r])
    _, sd_p = mean_sd([r.get(key) for r in pro if r])
    if not sd_s or not sd_p or np.isnan(sd_s) or np.isnan(sd_p):
        return None
    return float(np.sqrt((sd_s ** 2 + sd_p ** 2) / 2))


def fig_effect_size(runs_dir, out_dir):
    ref = load_metrics(runs_dir, RUN_MAP["reference"])
    pooled = pooled_sd(runs_dir)
    if not ref or not pooled:
        print("missing_reference_or_pooled_sd")
        return
    rows = []
    for label, name in RUN_MAP["effect_size"].items():
        m = load_metrics(runs_dir, name)
        if not m:
            continue
        delta = m["miou"] - ref["miou"]
        rows.append((label, delta, abs(delta) / pooled))
    if not rows:
        return
    rows.sort(key=lambda r: r[2])
    names = [r[0] for r in rows]
    mult = [r[2] for r in rows]
    colors = ["#0072B2" if m >= 2 else "#999999" for m in mult]
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    ax.barh(np.arange(len(rows)), mult, 0.65, color=colors, edgecolor="white", linewidth=1.0)
    ax.axvline(2.0, color="#D55E00", linewidth=1.5, linestyle="--")
    ax.text(2.1, -0.6, "detectability, 2 sd", fontsize=8, color="#D55E00")
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(names, fontsize=8)
    for i, (_, delta, m) in enumerate(rows):
        ax.text(m + 0.4, i, f"{delta:+.4f}", va="center", fontsize=7, color="0.3")
    style_axes(ax, f"absolute delta mIoU in units of pooled sd ({pooled:.4f})", "",
               "Effect size of every comparison")
    ax.grid(True, axis="x", color="0.9", linewidth=0.6)
    save(fig, out_dir, "fig_effect_size.png")


def fig_label_fraction(runs_dir, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)
    for key, ax, title in (("change_f1", axes[0], "change F1"),
                           ("miou", axes[1], "mIoU, six classes")):
        for arm, by_frac in RUN_MAP["fractions"].items():
            xs, ys, los, his = [], [], [], []
            for frac in sorted(by_frac):
                vals = [load_metrics(runs_dir, n) for n in by_frac[frac]]
                vals = [v[key] for v in vals if v]
                if not vals:
                    continue
                xs.append(frac)
                ys.append(float(np.mean(vals)))
                los.append(float(np.min(vals)))
                his.append(float(np.max(vals)))
            if not xs:
                continue
            ax.plot(xs, ys, ARM_STYLES[arm], color=ARM_COLORS[arm], linewidth=2.0,
                    marker="o", markersize=6, label=arm)
            ax.fill_between(xs, los, his, color=ARM_COLORS[arm], alpha=0.18, linewidth=0)
        style_axes(ax, "labelled blocks, percent", title)
        ax.set_xscale("log")
        ax.set_xticks([10, 40, 100])
        ax.set_xticklabels(["10", "40", "100"])
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Performance against labelled fraction, band is the draw range", fontsize=10)
    save(fig, out_dir, "fig_label_fraction.png")


def fig_class_fraction_facets(runs_dir, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE_FACET, sharex=True)
    for ci, name in enumerate(CLASS_NAMES):
        ax = axes[ci // 3][ci % 3]
        key = f"iou_class{ci + 1}"
        for arm, by_frac in RUN_MAP["fractions"].items():
            xs, ys = [], []
            for frac in sorted(by_frac):
                vals = [load_metrics(runs_dir, n) for n in by_frac[frac]]
                vals = [v[key] for v in vals if v]
                if not vals:
                    continue
                xs.append(frac)
                ys.append(float(np.mean(vals)))
            if xs:
                ax.plot(xs, ys, ARM_STYLES[arm], color=ARM_COLORS[arm],
                        linewidth=1.8, marker="o", markersize=5, label=arm)
        ax.set_title(name, fontsize=9, color=CLASS_COLORS[ci])
        ax.set_xscale("log")
        ax.set_xticks([10, 40, 100])
        ax.set_xticklabels(["10", "40", "100"])
        ax.set_ylim(-0.03, 1.0)
        style_axes(ax, "labelled percent" if ci >= 3 else "", "IoU" if ci % 3 == 0 else "")
        if ci == 0:
            ax.legend(fontsize=7, frameon=False)
        if name == "high_rise":
            ax.annotate("zero at 10 percent,\ntwo draws", xy=(10, 0.0),
                        xytext=(14, 0.25), fontsize=6.5, color="0.3",
                        arrowprops=dict(arrowstyle="->", color="0.5", linewidth=0.8))
    fig.suptitle("Class wise IoU against labelled fraction", fontsize=10)
    save(fig, out_dir, "fig_class_fraction_facets.png")


def fig_class_prevalence(prevalence_csv, out_dir):
    if not prevalence_csv or not os.path.exists(prevalence_csv):
        print(f"missing={prevalence_csv}")
        return
    df = pd.read_csv(prevalence_csv)
    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE_FACET, sharex=True)
    for ci, name in enumerate(CLASS_NAMES):
        ax = axes[ci // 3][ci % 3]
        sub = df[df["class"] == ci + 1].sort_values("year")
        if sub.empty:
            continue
        ax.plot(sub["year"], sub["pixels"], "-", color=CLASS_COLORS[ci],
                linewidth=2.0, marker="o", markersize=5)
        ax.set_title(name, fontsize=9, color=CLASS_COLORS[ci])
        style_axes(ax, "year" if ci >= 3 else "", "pixels" if ci % 3 == 0 else "")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle("Reference label class prevalence per December", fontsize=10)
    save(fig, out_dir, "fig_class_prevalence.png")


def fig_gate_sweep(gate_csv, out_dir):
    if not gate_csv or not os.path.exists(gate_csv):
        print(f"missing={gate_csv}")
        return
    df = pd.read_csv(gate_csv)
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    for year, g in df.groupby("year"):
        g = g.sort_values("threshold")
        ax.plot(g["threshold"], g["n_retained"], "-", linewidth=1.6, label=str(year))
    ax.axvline(0.25, color="#D55E00", linewidth=1.5, linestyle="--")
    ax.text(0.27, ax.get_ylim()[0], "chosen, 0.25", fontsize=8, color="#D55E00")
    style_axes(ax, "building_presence threshold", "retained building pixels",
               "Sensitivity of the cleaning gate to the presence threshold")
    ax.legend(fontsize=7, frameon=False, ncol=3)
    save(fig, out_dir, "fig_gate_sweep.png")


def fig_area_series(area_csv, out_dir):
    if not area_csv or not os.path.exists(area_csv):
        print(f"missing={area_csv}")
        return
    df = pd.read_csv(area_csv)
    pivot = df.pivot_table(index="year", columns="class", values="pred_frac", aggfunc="sum")
    pivot = pivot.reindex(columns=[c for c in CLASS_NAMES if c in pivot.columns])
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    bottom = np.zeros(len(pivot))
    for name in pivot.columns:
        values = pivot[name].to_numpy()
        ax.fill_between(pivot.index, bottom, bottom + values, label=name,
                        color=CLASS_COLORS[CLASS_NAMES.index(name)],
                        linewidth=1.2, edgecolor="white")
        bottom = bottom + values
    style_axes(ax, "year", "fraction of valid pixels",
               "Predicted land cover composition, fraction of valid pixels")
    ax.legend(fontsize=8, frameon=False, ncol=3)
    save(fig, out_dir, "fig_area_series.png")


def fig_cluster_sizes(cluster_csv, out_dir):
    if not cluster_csv or not os.path.exists(cluster_csv):
        print(f"missing={cluster_csv}")
        return
    df = pd.read_csv(cluster_csv)
    df = df[df["scope"] == "full"]
    if df.empty:
        print("no_full_scope_rows")
        return
    df["transition"] = df["year_1"].astype(str) + "to" + df["year_2"].astype(str)
    pivot = df.pivot_table(index="transition", columns="size_bin",
                           values="total_m2", aggfunc="sum").fillna(0.0)
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    bottom = np.zeros(len(pivot))
    shades = ["#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]
    for i, col in enumerate(pivot.columns):
        values = pivot[col].to_numpy() / 1e6
        ax.bar(pivot.index, values, 0.62, bottom=bottom, label=col,
               color=shades[i % len(shades)], edgecolor="white", linewidth=1.0)
        bottom = bottom + values
    style_axes(ax, "", "new construction, km squared",
               "New construction area by cluster size")
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(axis="x", labelrotation=30)
    save(fig, out_dir, "fig_cluster_sizes.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--prevalence-csv", default=None)
    parser.add_argument("--gate-csv", default=None)
    parser.add_argument("--area-csv", default=None)
    parser.add_argument("--cluster-csv", default=None)
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"runs_dir={args.runs_dir}_out={args.out}")

    fig_seed_spread(args.runs_dir, args.out)
    fig_effect_size(args.runs_dir, args.out)
    fig_label_fraction(args.runs_dir, args.out)
    fig_class_fraction_facets(args.runs_dir, args.out)
    fig_class_prevalence(args.prevalence_csv, args.out)
    fig_gate_sweep(args.gate_csv, args.out)
    fig_area_series(args.area_csv, args.out)
    fig_cluster_sizes(args.cluster_csv, args.out)
    print("done")


if __name__ == "__main__":
    main()
