import matplotlib
import csv
import matplotlib.pyplot as plt
import numpy as np
import torch

matplotlib.use("Agg")


CLASS_NAMES = ["low_rise", "high_rise", "road", "bare", "vegetation", "water"]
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


def stretch(channel, low=2, high=98):
    finite = channel[np.isfinite(channel)]
    if finite.size == 0:
        return np.zeros_like(channel)
    lo, hi = np.percentile(finite, [low, high])
    if hi - lo < 1e-9:
        return np.zeros_like(channel)
    return np.clip((channel - lo) / (hi - lo), 0, 1)


def false_colour(array, order=(2, 0, 1)):
    bands = [stretch(array[i]) for i in order]
    return np.stack(bands, axis=-1)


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
    total = len(dataset.samples)
    if total <= n:
        return list(range(total))
    stats = []
    for i, (patch_id, y1, y2) in enumerate(dataset.samples):
        row = dataset.index.stats_of.get((patch_id, y2))
        stats.append((float(getattr(row, "class2_frac", 0.0) or 0.0) if row else 0.0, i))
    stats.sort(reverse=True)
    top = [i for _, i in stats[: max(n // 2, 1)]]
    rest = [i for _, i in stats[max(n // 2, 1) :]]
    step = max(len(rest) // max(n - len(top), 1), 1)
    return top + rest[::step][: n - len(top)]


@torch.no_grad()
def qualitative_grid(model, dataset, indices, cfg, device, head, path, title=None):
    ignore = cfg["data"]["label_ignore_index"]
    modalities = cfg["model"]["modalities"]
    was_training = model.training
    model.eval()

    rows = []
    for idx in indices:
        sample = dataset[idx]
        batch = {k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v) for k, v in sample.items()}
        out = model(batch)
        panels = []

        if "s2" in modalities:
            panels.append(("s2_t1", false_colour(sample["s2_t1"].numpy())))
            panels.append(("s2_t2", false_colour(sample["s2_t2"].numpy())))
        else:
            panels.append(("s1_t1", np.repeat(stretch(sample["s1_t1"].numpy()[0])[..., None], 3, axis=-1)))
            panels.append(("s1_t2", np.repeat(stretch(sample["s1_t2"].numpy()[0])[..., None], 3, axis=-1)))

        panels.append(("label_t2", colourise_semantic(sample["sem_t2"].numpy(), ignore)))
        key = f"sem_{head}_t2"
        if key in out:
            pred = out[key].argmax(dim=1)[0].cpu().numpy()
            panels.append(("pred_t2", colourise_semantic(pred, ignore)))
        if "change" in out:
            target = sample["change"].numpy()
            change_pred = (torch.sigmoid(out["change"].squeeze(1))[0].cpu().numpy() >= 0.5).astype(np.int64)
            gt_vis = colourise_change(target, target, ignore)
            panels.append(("change_gt", gt_vis))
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
    if title:
        fig.suptitle(title, fontsize=10)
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
