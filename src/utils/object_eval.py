"""
Object level detection rate for class 1 and class 2, on an existing checkpoint.

Standalone so that train.py and its evaluate() are untouched. No retraining.
Section 4.14 states a dual reporting rule for class 2, pixel IoU alongside an
object level detection rate at 50 percent footprint overlap, and this is the
second half of it.
"""

import argparse
import json
import torch

from pathlib import Path
from torch.utils.data import DataLoader

from src.models import build_model
from src.training.config import load_config, resolve_paths
from src.training.dataset import LabelledPairDataset, PatchIndex
from src.training.metrics import ObjectMeter
from src.training.train import primary_semantic_head, set_seed

TARGET_CLASSES = [0, 1]
MIN_OVERLAP = 0.5
LOG_EVERY = 20


@torch.no_grad()
def run(model, loader, cfg, device, head, target_classes, min_overlap):
    ignore = cfg["data"]["label_ignore_index"]
    meters = {k: ObjectMeter(k, ignore, min_overlap=min_overlap) for k in target_classes}
    model.eval()
    for step, batch in enumerate(loader):
        batch = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }
        out = model(batch)
        for tag in ("t1", "t2"):
            key = f"sem_{head}_{tag}"
            if key not in out:
                continue
            for meter in meters.values():
                meter.update(out[key], batch[f"sem_{tag}"])
        if step % LOG_EVERY == 0:
            print(f"step={step}")
    results = {}
    for meter in meters.values():
        results.update(meter.results())
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--min-overlap", type=float, default=MIN_OVERLAP)
    parser.add_argument("--classes", type=int, nargs="+", default=TARGET_CLASSES)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}_split={args.split}_overlap={args.min_overlap}")

    index = PatchIndex(cfg)
    dataset = LabelledPairDataset(cfg, index, args.split, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
    )
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    head = primary_semantic_head(cfg)

    results = run(model, loader, cfg, device, head, args.classes, args.min_overlap)
    print(json.dumps(results, indent=2))

    out_dir = Path(args.out) if args.out else Path(args.checkpoint).parent / f"object_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "object_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"wrote={out_dir}")


if __name__ == "__main__":
    main()
