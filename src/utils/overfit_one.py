import argparse
import torch

from src.training.train import move, set_seed, supervised_step
from src.training.config import load_config, resolve_paths
from src.training.losses import ChangeLoss, ConsistencyLoss, SemanticLoss
from src.training.dataset import LabelledPairDataset, PatchIndex

from src.models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    cfg["loss"]["lambda_consistency"] = 0.0
    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    index = PatchIndex(cfg)
    dataset = LabelledPairDataset(cfg, index, "train", augment=False)
    sample = dataset[args.index]
    batch = {
        k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in sample.items()
    }
    batch = move(batch, device)

    model = build_model(cfg).to(device)
    criteria = {
        "semantic": SemanticLoss(cfg).to(device),
        "change": ChangeLoss(cfg).to(device),
        "consistency": ConsistencyLoss(cfg).to(device),
    }
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for step in range(args.steps):
        optimiser.zero_grad(set_to_none=True)
        loss, _, parts = supervised_step(model, batch, criteria, cfg)
        loss.backward()
        optimiser.step()
        if step % 25 == 0:
            print(f"step={step}_loss={float(loss.detach()):.5f}_sem={parts['sem']:.5f}_change={parts['change']:.5f}")
    print(f"final_loss={float(loss.detach()):.5f}")


if __name__ == "__main__":
    main()
