import argparse
import json
import torch

from pathlib import Path
from torch.utils.data import DataLoader

from src.utils.visualization import change_legend, class_legend, pick_sample_indices, qualitative_grid, save_confusion_matrix
from src.training.config import load_config, resolve_paths
from src.training.dataset import LabelledPairDataset, PatchIndex
from src.models import build_model
from src.training.train import evaluate, primary_semantic_head, set_seed



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--head", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--viz-samples", type=int, default=8)
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    head = args.head if args.head else primary_semantic_head(cfg)
    results, confusion = evaluate(model, loader, cfg, device, head, return_matrix=True)
    print(json.dumps(results, indent=2))

    out_dir = Path(args.out) if args.out else Path(args.checkpoint).parent / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    save_confusion_matrix(confusion, out_dir / "confusion.csv", out_dir / "confusion.png")
    
    class_legend(out_dir / "class_legend.png")
    change_legend(out_dir / "change_legend.png")
    
    if args.viz_samples > 0:
        indices = pick_sample_indices(dataset, args.viz_samples)
        for modality in cfg["model"]["modalities"]:
            qualitative_grid(
                model, dataset, indices, cfg, device, head,
                out_dir / f"{args.split}_qualitative_{modality}.png",
                modality=modality,
                title=f"{cfg.get('name', 'run')}_{args.split}_{modality}",
            )

    print(f"wrote={out_dir}")


if __name__ == "__main__":
    main()
