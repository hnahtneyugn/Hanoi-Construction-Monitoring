import csv
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt



CLASS_NAMES = ["low_rise", "high_rise", "road", "bare_or_fallow", "vegetation", "water"]
CLASS_COLORS = np.array(
    [
        [0.85, 0.35, 0.30],
        [0.55, 0.10, 0.45],
        [0.45, 0.45, 0.45],
        [0.80, 0.70, 0.45],
        [0.25, 0.60, 0.30],
        [0.20, 0.45, 0.80],
    ]
)
IGNORE_COLOR = np.array([0.0, 0.0, 0.0])

COMPOSITES = {
    "s2": ((2, 0, 1), ("NDBI", "NDVI", "MNDWI")),
    "s1": ((0, 1, 2), ("VV_asc", "VH_asc", "VV_desc")),
}

CHANGE_LEGEND = [
    ("true_positive", [1.0, 1.0, 1.0]),
    ("true_negative", [0.0, 0.0, 0.0]),
    ("false_positive", [0.0, 1.0, 0.0]),
    ("false_negative", [1.0, 0.0, 1.0]),
    ("ignored", [0.35, 0.35, 0.35]),
]


def stretch(channel, low=2, high=98):
    finite = channel[np.isfinite(channel)]
    if finite.size == 0:
        return np.zeros_like(channel)
    lo, hi = np.percentile(finite, [low, high])
    if hi - lo < 1e-9:
        return np.zeros_like(channel)
    return np.clip((channel - lo) / (hi - lo), 0, 1)


def composite(array, modality):
    if modality not in COMPOSITES:
        raise KeyError(f"unknown_modality={modality}")
    order, _ = COMPOSITES[modality]
    if array.shape[0] <= max(order):
        raise ValueError(f"too_few_channels_modality={modality}_shape={array.shape}")
    return np.stack([stretch(array[i]) for i in order], axis=-1)


def colourise_semantic(label, ignore_index):
    out = np.zeros(label.shape + (3,), dtype=np.float32)
    for i in range(len(CLASS_COLORS)):
        out[label == i] = CLASS_COLORS[i]
    out[label == ignore_index] = IGNORE_COLOR
    return out


def colourise_change(target, prediction, ignore_index):
    out = np.zeros(target.shape + (3,), dtype=np.float32)
    valid = target != ignore_index
    tp = valid & (target == 1) & (prediction == 1)
    tn = valid & (target == 0) & (prediction == 0)
    fp = valid & (target == 0) & (prediction == 1)
    fn = valid & (target == 1) & (prediction == 0)
    out[tp] = [1.0, 1.0, 1.0]
    out[tn] = [0.0, 0.0, 0.0]
    out[fp] = [0.0, 1.0, 0.0]
    out[fn] = [1.0, 0.0, 1.0]
    out[~valid] = [0.35, 0.35, 0.35]
    return out


def pick_sample_indices(dataset, n):
    """One sample per patch_id, preferring high class 2 content and the widest year gap."""
    best = {}
    for i, (patch_id, y1, y2) in enumerate(dataset.samples):
        row = dataset.index.stats_of.get((patch_id, y2))
        score = float(getattr(row, "class2_frac", 0.0) or 0.0) if row else 0.0
        candidate = (score, y2 - y1, i)
        current = best.get(patch_id)
        if current is None or candidate[:2] > current[:2]:
            best[patch_id] = candidate

    ranked = sorted(best.values(), key=lambda x: (-x[0], -x[1]))
    if len(ranked) <= n:
        return [i for _, _, i in ranked]

    n_top = max(n // 2, 1)
    top = [i for _, _, i in ranked[:n_top]]
    rest = ranked[n_top:]
    step = max(len(rest) // max(n - n_top, 1), 1)
    spread = [i for _, _, i in rest[::step]][: n - n_top]
    return top + spread


@torch.no_grad()
def qualitative_grid(model, dataset, indices, cfg, device, head, path, modality=None, title=None):
    ignore = cfg["data"]["label_ignore_index"]
    modalities = cfg["model"]["modalities"]
    if modality is None:
        modality = "s2" if "s2" in modalities else modalities[0]
    if modality not in modalities:
        raise ValueError(f"modality_not_used_by_model={modality}")
    was_training = model.training
    model.eval()

    rows = []
    for idx in indices:
        sample = dataset[idx]
        batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v) for k, v in sample.items()}
        out = model(batch)
        panels = []

        panels.append((f"{modality}_t1", composite(sample[f"{modality}_t1"].numpy(), modality)))
        panels.append((f"{modality}_t2", composite(sample[f"{modality}_t2"].numpy(), modality)))
        panels.append(("label_t1", colourise_semantic(sample["sem_t1"].numpy(), ignore)))
        panels.append(("label_t2", colourise_semantic(sample["sem_t2"].numpy(), ignore)))

        for tag in ("t1", "t2"):
            key = f"sem_{head}_{tag}"
            if key in out:
                pred = out[key].argmax(dim=1)[0].cpu().numpy()
                panels.append((f"pred_{tag}", colourise_semantic(pred, ignore)))

        if "change" in out:
            target = sample["change"].numpy()
            change_pred = (torch.sigmoid(out["change"].squeeze(1))[0].cpu().numpy() >= 0.5).astype(np.int64)
            panels.append(("change_gt", colourise_change(target, target, ignore)))
            panels.append(("change_err", colourise_change(target, change_pred, ignore)))

        rows.append((dataset.samples[idx], panels))

    n_rows = len(rows)
    n_cols = max(len(p) for _, p in rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.2 * n_cols, 2.4 * n_rows), squeeze=False)
    for r, (meta, panels) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c < len(panels):
                name, image = panels[c]
                ax.imshow(image)
                if r == 0:
                    ax.set_title(name, fontsize=8)
            else:
                ax.axis("off")
        axes[r][0].set_ylabel(f"{meta[0]}\n{meta[1]}to{meta[2]}", fontsize=6)

    _, band_names = COMPOSITES[modality]
    subtitle = f"{modality} as RGB: {', '.join(band_names)}"
    if title:
        fig.suptitle(f"{title}\n{subtitle}", fontsize=10)
    else:
        fig.suptitle(subtitle, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    if was_training:
        model.train()


def save_confusion_matrix(matrix, path_csv, path_png=None, normalise=True):
    n = matrix.shape[0]
    names = CLASS_NAMES[:n]
    with open(path_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_pred"] + names)
        for i, name in enumerate(names):
            writer.writerow([name] + list(matrix[i]))
    if path_png is None:
        return
    display = matrix.astype(np.float64)
    if normalise:
        display = display / np.maximum(display.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.1 * n + 2, 1.1 * n + 1.5))
    im = ax.imshow(display, cmap="magma", vmin=0, vmax=display.max())
    ax.set_xticks(range(n), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), names, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("reference")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{display[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if display[i, j] < display.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path_png, dpi=120)
    plt.close(fig)


def class_legend(path):
    fig, ax = plt.subplots(figsize=(3, 2))
    for i, name in enumerate(CLASS_NAMES):
        ax.add_patch(plt.Rectangle((0, i), 1, 0.8, color=CLASS_COLORS[i]))
        ax.text(1.2, i + 0.4, f"{i + 1}_{name}", va="center", fontsize=8)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, len(CLASS_NAMES))
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def change_legend(path):
    fig, ax = plt.subplots(figsize=(3, 2))
    for i, (name, colour) in enumerate(CHANGE_LEGEND):
        ax.add_patch(plt.Rectangle((0, i), 1, 0.8, color=colour, ec="0.6", lw=0.5))
        ax.text(1.2, i + 0.4, name, va="center", fontsize=8)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, len(CHANGE_LEGEND))
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)