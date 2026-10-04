import argparse
import csv
import json
import random
import time
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.models import build_model
from src.training.config import load_config, resolve_paths
from src.training.dataset import LabelledPairDataset, PatchIndex, UnlabelledPairDataset, assert_train_only, worker_init
from src.training.losses import ChangeLoss, ConsistencyLoss, SemanticLoss, both_valid_mask, compute_class_weights
from src.training.metrics import ChangeMeter, SemanticMeter
from src.utils.plot_history import plot_run, read_history
from src.utils.visualization import class_legend, pick_sample_indices, qualitative_grid, save_confusion_matrix


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move(batch, device):
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


def primary_semantic_head(cfg):
    heads = cfg["model"]["semantic_heads"]
    for candidate in ("fused", "s2", "s1"):
        if candidate in heads:
            return candidate
    return None


def build_loaders(cfg, index):
    tcfg = cfg["train"]
    train_set = LabelledPairDataset(
        cfg, index, "train", augment=True, epoch_length=cfg["sampling"]["samples_per_epoch"]
    )
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(train_set.sampler_weights(), dtype=torch.double),
        num_samples=len(train_set),
        replacement=True,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=tcfg["batch_size"],
        sampler=sampler,
        num_workers=tcfg["num_workers"],
        drop_last=True,
        pin_memory=True,
        worker_init_fn=worker_init
    )
    val_set = LabelledPairDataset(cfg, index, "val", augment=False)
    val_loader = DataLoader(
        val_set,
        batch_size=tcfg["batch_size"],
        shuffle=False,
        num_workers=tcfg["num_workers"],
        pin_memory=True,
        worker_init_fn=worker_init
    )
    unlabelled_loader = None
    if cfg["loss"]["lambda_consistency"] > 0:
        unlabelled_set = UnlabelledPairDataset(
            cfg, index, "train", epoch_length=cfg["sampling"]["unlabelled_samples_per_epoch"]
        )
        assert_train_only(unlabelled_set, index)
        unlabelled_loader = DataLoader(
            unlabelled_set,
            batch_size=tcfg["unlabelled_batch_size"],
            shuffle=True,
            num_workers=tcfg["num_workers"],
            drop_last=True,
            pin_memory=True,
            worker_init_fn=worker_init
        )
    return train_loader, val_loader, unlabelled_loader


def semantic_class_counts(cfg, index):
    stats_path = cfg["paths"]["phase3_dir"] / "class_prevalence.csv"
    n = cfg["data"]["n_classes"]
    if not stats_path.exists():
        return np.ones(n)
    counts = np.ones(n)
    with open(stats_path) as f:
        for row in csv.DictReader(f):
            key = next((k for k in row if k.lower().startswith("class")), None)
            val = next((k for k in row if k.lower().startswith("pixel") or k.lower() == "count"), None)
            if key is None or val is None:
                continue
            idx = int("".join(c for c in row[key] if c.isdigit())) - 1
            if 0 <= idx < n:
                counts[idx] = float(row[val])
    return counts


def supervised_step(model, batch, criteria, cfg):
    out = model(batch)
    sem_loss = torch.zeros((), device=batch["sem_t1"].device)
    n_heads = 0
    for head in cfg["model"]["semantic_heads"]:
        for tag in ("t1", "t2"):
            key = f"sem_{head}_{tag}"
            if key not in out:
                continue
            sem_loss = sem_loss + criteria["semantic"](out[key], batch[f"sem_{tag}"])
            n_heads += 1
    if n_heads:
        sem_loss = sem_loss / n_heads
    change_loss = torch.zeros((), device=sem_loss.device)
    if "change" in out:
        change_loss = criteria["change"](out["change"], batch["change"])
    stream_weight = cfg["loss"].get("stream_head_weight", 0.0)
    if stream_weight:
        stream_keys = [k for k in out if k.startswith("change_")]
        if stream_keys:
            stream_loss = sum(criteria["change"](out[k], batch["change"]) for k in stream_keys)
            change_loss = change_loss + stream_weight * stream_loss / len(stream_keys)
    total = cfg["loss"]["w_semantic"] * sem_loss + cfg["loss"]["w_change"] * change_loss
    return total, out, {"sem": float(sem_loss.detach()), "change": float(change_loss.detach())}


def consistency_step(model, batch, criteria, cfg):
    out = model(batch)
    loss = torch.zeros((), device=batch["s1_t1"].device)
    n = 0
    for tag in ("t1", "t2"):
        key_s1 = f"sem_s1_{tag}"
        key_s2 = f"sem_s2_{tag}"
        if key_s1 not in out or key_s2 not in out:
            continue
        mask = both_valid_mask(batch[f"s1_{tag}"], batch[f"s2_{tag}"])
        loss = loss + criteria["consistency"](out[key_s1], out[key_s2], mask)
        n += 1
    return loss / n if n else loss


@torch.no_grad()
def evaluate(model, loader, cfg, device, head, return_matrix=False):
    model.eval()
    sem_meter = SemanticMeter(cfg["data"]["n_classes"], cfg["data"]["label_ignore_index"])
    change_meter = ChangeMeter(cfg["data"]["label_ignore_index"])
    for batch in loader:
        batch = move(batch, device)
        out = model(batch)
        if head is not None:
            for tag in ("t1", "t2"):
                key = f"sem_{head}_{tag}"
                if key in out:
                    sem_meter.update(out[key], batch[f"sem_{tag}"])
        if "change" in out:
            change_meter.update(out["change"], batch["change"])
    results = sem_meter.results()
    results.update(change_meter.results())
    model.train()
    if return_matrix:
        return results, sem_meter.matrix
    return results


def build_optimiser(model, cfg):
    name = cfg["train"]["optimizer"]
    lr = cfg["train"]["lr"]
    weight_decay = cfg["train"]["weight_decay"]
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"unknown_optimizer={name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = resolve_paths(load_config(args.config))
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    set_seed(cfg["train"]["seed"])

    run_name = f"{cfg.get('name', 'run')}_seed{cfg['train']['seed']}"
    out_dir = Path(args.out) if args.out else cfg["paths"]["out_dir"] / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump({k: str(v) for k, v in cfg.items()}, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index = PatchIndex(cfg)
    train_loader, val_loader, unlabelled_loader = build_loaders(cfg, index)
    print(f"samples_train={len(train_loader.dataset.samples)}_val={len(val_loader.dataset.samples)}")

    weights = compute_class_weights(cfg, semantic_class_counts(cfg, index))
    model = build_model(cfg).to(device)
    criteria = {
        "semantic": SemanticLoss(cfg, weights).to(device),
        "change": ChangeLoss(cfg).to(device),
        "consistency": ConsistencyLoss(cfg).to(device),
    }
    optimiser = build_optimiser(model, cfg)
    scaler = torch.amp.GradScaler(device=device.type, enabled=cfg["train"]["amp"])
    head = primary_semantic_head(cfg)
    lam = cfg["loss"]["lambda_consistency"]
    metric_key = cfg["train"]["early_stopping_metric"]

    best = -np.inf
    patience = 0
    history = []
    vcfg = cfg["viz"]
    viz_dir = out_dir / "viz"
    viz_indices = []
    if vcfg["enabled"]:
        viz_dir.mkdir(exist_ok=True)
        viz_indices = pick_sample_indices(val_loader.dataset, vcfg["n_samples"])
        class_legend(viz_dir / "class_legend.png")
        print(f"viz_samples={len(viz_indices)}_dir={viz_dir}")

    for epoch in range(cfg["train"]["epochs"]):
        start = time.time()
        unlabelled_iter = iter(unlabelled_loader) if unlabelled_loader else None
        running = {"total": 0.0, "sem": 0.0, "change": 0.0, "cons": 0.0}
        steps = 0
        for step, batch in enumerate(train_loader):
            batch = move(batch, device)
            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                loss, _, parts = supervised_step(model, batch, criteria, cfg)
                cons_value = 0.0
                if unlabelled_iter is not None:
                    try:
                        ubatch = next(unlabelled_iter)
                    except StopIteration:
                        unlabelled_iter = iter(unlabelled_loader)
                        ubatch = next(unlabelled_iter)
                    ubatch = move(ubatch, device)
                    cons = consistency_step(model, ubatch, criteria, cfg)
                    loss = loss + lam * cons
                    cons_value = float(cons.detach())
            scaler.scale(loss).backward()
            if cfg["train"]["grad_clip"]:
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            scaler.step(optimiser)
            scaler.update()
            running["total"] += float(loss.detach())
            running["sem"] += parts["sem"]
            running["change"] += parts["change"]
            running["cons"] += cons_value
            steps += 1
            if cfg["train"]["log_every"] and step % cfg["train"]["log_every"] == 0:
                print(f"epoch={epoch}_step={step}_loss={float(loss.detach()):.4f}")

        metrics, confusion = evaluate(model, val_loader, cfg, device, head, return_matrix=True)
        row = {"epoch": epoch, "seconds": round(time.time() - start, 1)}
        row.update({f"train_{k}": v / max(steps, 1) for k, v in running.items()})
        row.update({f"val_{k}": v for k, v in metrics.items()})
        history.append(row)
        print(
            f"epoch={epoch}_trainloss={row['train_total']:.4f}"
            f"_valmiou={metrics['miou']:.4f}_valchangef1={metrics['change_f1']:.4f}"
        )

        score = metrics.get(metric_key)
        if score is None:
            raise KeyError(f"metric_not_found={metric_key}")
        improved = score > best
        if improved:
            best = score
            patience = 0
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "metrics": metrics},
                out_dir / "best.pt",
            )
            if vcfg["enabled"] and vcfg["confusion_matrix"]:
                save_confusion_matrix(
                    confusion, out_dir / "confusion_best.csv", viz_dir / "confusion_best.png"
                )
        else:
            patience += 1

        if vcfg["enabled"] and viz_indices:
            due = epoch % max(vcfg["every_n_epochs"], 1) == 0
            if improved if vcfg["on_best_only"] else (due or improved):
                tag = "best" if improved else f"epoch{epoch:03d}"
                qualitative_grid(
                    model,
                    val_loader.dataset,
                    viz_indices,
                    cfg,
                    device,
                    head,
                    viz_dir / f"val_{tag}.png",
                    title=f"{run_name}_epoch{epoch}_{metric_key}={score:.4f}",
                )

        with open(out_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        if vcfg["enabled"] and vcfg["history_plot"] and len(history) > 1:
            plot_run(read_history(out_dir / "history.csv"), viz_dir / "history.png", title=run_name)

        if patience >= cfg["train"]["early_stopping_patience"]:
            print(f"early_stop_epoch={epoch}_best_{metric_key}={best:.4f}")
            break

    print(f"done_best_{metric_key}={best:.4f}_dir={out_dir}")


if __name__ == "__main__":
    main()