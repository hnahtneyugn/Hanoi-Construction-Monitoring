import argparse
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path



LOSS_KEYS = ["train_total", "train_sem", "train_change", "train_cons"]
METRIC_GROUPS = [
    ["val_miou", "val_oa", "val_kappa"],
    ["val_change_f1", "val_change_iou", "val_change_precision", "val_change_recall"],
]


def read_history(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    history = {}
    for key in rows[0]:
        values = []
        for row in rows:
            try:
                values.append(float(row[key]))
            except (TypeError, ValueError):
                values.append(float("nan"))
        history[key] = values
    return history


def plot_run(history, out_path, title=None):
    class_keys = sorted(k for k in history if k.startswith("val_iou_class"))
    panels = [("loss", [k for k in LOSS_KEYS if k in history])]
    for group in METRIC_GROUPS:
        present = [k for k in group if k in history]
        if present:
            panels.append(("metric", present))
    if class_keys:
        panels.append(("class_iou", class_keys))

    epochs = history.get("epoch", list(range(len(next(iter(history.values()))))))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), squeeze=False)
    for ax, (kind, keys) in zip(axes[0], panels):
        for key in keys:
            ax.plot(epochs, history[key], label=key.replace("val_", "").replace("train_", ""))
        ax.set_xlabel("epoch")
        ax.set_ylabel(kind)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_comparison(runs, out_path, metric="val_miou"):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, history in runs.items():
        if metric in history:
            ax.plot(history.get("epoch"), history[metric], label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", required=True)
    parser.add_argument("--metric", default="val_miou")
    parser.add_argument("--compare", default=None)
    args = parser.parse_args()

    runs = {}
    for run_dir in args.run:
        run_dir = Path(run_dir)
        history_path = run_dir / "history.csv"
        if not history_path.exists():
            print(f"missing_history={history_path}")
            continue
        history = read_history(history_path)
        runs[run_dir.name] = history
        out_path = run_dir / "history.png"
        plot_run(history, out_path, title=run_dir.name)
        print(f"wrote={out_path}")

    if args.compare and len(runs) > 1:
        plot_comparison(runs, args.compare, args.metric)
        print(f"wrote={args.compare}")


if __name__ == "__main__":
    main()
