import argparse
import csv
import os
import numpy as np
import torch

from src.models import build_model
from src.training.config import load_config, resolve_paths
from src.training.dataset import PatchIndex, RasterReader, remap_semantic
from src.training.train import primary_semantic_head

N_CLASSES = 6
CLASS_NAMES = ["low_rise", "high_rise", "road", "bare_or_fallow", "vegetation", "water"]
SPLIT = "test"
IGNORE = 255
OUT_NAME = "area_series.csv"


def load_checkpoint(model, path, device):
    blob = torch.load(path, map_location=device)
    state = blob
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(blob, dict) and key in blob:
            state = blob[key]
            break
    model.load_state_dict(state)
    return model


def build_inputs(reader, index, patch_id, year, month, modalities, device):
    inputs = {}
    for modality in modalities:
        read = reader.read_s1 if modality == "s1" else reader.read_s2
        array = read(index, patch_id, year, month)
        tensor = torch.from_numpy(array).unsqueeze(0).to(device)
        inputs[f"{modality}_t1"] = tensor
        inputs[f"{modality}_t2"] = tensor
    return inputs


def usable_patches(index, year, month, modalities):
    out = []
    for patch_id in index.patch_ids(SPLIT):
        if not index.label_ok(patch_id, year):
            continue
        if "s2" in modalities and not index.s2_ok(patch_id, year, month):
            continue
        if "s1" in modalities and not index.s1_ok(patch_id, year, month):
            continue
        out.append(patch_id)
    return out


def count_year(model, reader, index, cfg, year, device):
    month = cfg["data"]["label_month"]
    modalities = cfg["model"]["modalities"]
    key = f"sem_{primary_semantic_head(cfg)}_t1"
    label_px = np.zeros(N_CLASSES, dtype=np.int64)
    pred_px = np.zeros(N_CLASSES, dtype=np.int64)
    valid_px = 0
    patch_ids = usable_patches(index, year, month, modalities)
    for patch_id in patch_ids:
        label = reader.read_label(index, patch_id, year)
        target = remap_semantic(label, cfg)
        valid = target != IGNORE
        if not valid.any():
            continue
        inputs = build_inputs(reader, index, patch_id, year, month, modalities, device)
        with torch.no_grad():
            out = model(inputs)
        if key not in out:
            raise KeyError(f"missing_semantic_key={key}_available={sorted(out.keys())}")
        pred = out[key].argmax(dim=1).squeeze(0).cpu().numpy()
        for klass in range(N_CLASSES):
            label_px[klass] += int(np.count_nonzero((target == klass) & valid))
            pred_px[klass] += int(np.count_nonzero((pred == klass) & valid))
        valid_px += int(np.count_nonzero(valid))
    return label_px, pred_px, valid_px, len(patch_ids)


def resolve_out_path(checkpoint, override):
    if override:
        return override
    return os.path.join(os.path.dirname(os.path.abspath(checkpoint)), OUT_NAME)


def write_rows(rows, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "year", "class", "label_px", "pred_px",
            "label_frac", "pred_frac", "valid_px", "n_patches",
        ])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = resolve_out_path(args.checkpoint, args.out)
    print(f"device={device} head={primary_semantic_head(cfg)} out={out_path}")

    index = PatchIndex(cfg)
    reader = RasterReader(cfg)
    model = build_model(cfg).to(device)
    model = load_checkpoint(model, args.checkpoint, device)
    model.eval()

    rows = []
    for year in cfg["data"]["supervised_years"]:
        label_px, pred_px, valid_px, n_patches = count_year(
            model, reader, index, cfg, year, device
        )
        print(f"year={year} patches={n_patches} valid_px={valid_px}")
        for klass in range(N_CLASSES):
            label_frac = label_px[klass] / valid_px if valid_px else 0.0
            pred_frac = pred_px[klass] / valid_px if valid_px else 0.0
            rows.append([
                year,
                CLASS_NAMES[klass],
                int(label_px[klass]),
                int(pred_px[klass]),
                round(label_frac, 6),
                round(pred_frac, 6),
                valid_px,
                n_patches,
            ])
            print(
                f"year={year} class={CLASS_NAMES[klass]} "
                f"label_frac={label_frac:.6f} pred_frac={pred_frac:.6f}"
            )
    write_rows(rows, out_path)
    print(f"written={out_path}")


if __name__ == "__main__":
    main()