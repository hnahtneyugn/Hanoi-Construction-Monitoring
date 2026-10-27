import torch
import torch.nn as nn
import torch.nn.functional as F


def power_jaccard(probs, targets_onehot, power=2.0, mask=None, eps=1e-6):
    if mask is not None:
        probs = probs * mask
        targets_onehot = targets_onehot * mask
    dims = (0, 2, 3)
    intersection = (probs * targets_onehot).sum(dims)
    denom = (probs.pow(power) + targets_onehot.pow(power)).sum(dims) - intersection
    return 1.0 - (intersection + eps) / (denom + eps)


class SemanticLoss(nn.Module):
    def __init__(self, cfg, class_weights=None):
        super().__init__()
        self.n_classes = cfg["data"]["n_classes"]
        self.ignore_index = cfg["data"]["label_ignore_index"]
        self.power = cfg["loss"]["power"]
        self.present_only = cfg["loss"].get("present_classes_only", True)
        self.register_buffer(
            "class_weights",
            torch.ones(self.n_classes) if class_weights is None else class_weights,
        )

    def forward(self, logits, target):
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        safe = torch.where(valid, target, torch.zeros_like(target))
        onehot = F.one_hot(safe, self.n_classes).permute(0, 3, 1, 2).float()
        probs = torch.softmax(logits, dim=1)
        mask = valid.unsqueeze(1).float()
        per_class = power_jaccard(probs, onehot, self.power, mask)
        weights = self.class_weights.to(per_class.device)
        if self.present_only:
            present = (onehot * mask).sum(dim=(0, 2, 3)) > 0
            weights = weights * present.float()
            if weights.sum() == 0:
                return logits.sum() * 0.0
        return (per_class * weights).sum() / weights.sum()


class ChangeLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ignore_index = cfg["data"]["label_ignore_index"]
        self.power = cfg["loss"]["power"]

    def forward(self, logits, target):
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        probs = torch.sigmoid(logits.squeeze(1))
        target = torch.where(valid, target, torch.zeros_like(target)).float()
        mask = valid.float()
        probs = probs * mask
        target = target * mask
        intersection = (probs * target).sum()
        denom = (probs.pow(self.power) + target.pow(self.power)).sum() - intersection
        return 1.0 - (intersection + 1e-6) / (denom + 1e-6)


class ConsistencyLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.power = cfg["loss"]["power"]
        self.present_only = cfg["loss"].get("present_classes_only", True)

    def forward(self, logits_a, logits_b, mask=None):
        probs_a = torch.softmax(logits_a, dim=1)
        probs_b = torch.softmax(logits_b, dim=1)
        if mask is not None and mask.sum() == 0:
            return logits_a.sum() * 0.0
        per_class = power_jaccard(probs_a, probs_b, self.power, mask)
        if not self.present_only:
            return per_class.mean()
        with torch.no_grad():
            n = probs_a.shape[1]
            keep = probs_a.new_zeros(n, dtype=torch.bool)
            for probs in (probs_a, probs_b):
                hit = F.one_hot(probs.argmax(dim=1), n).permute(0, 3, 1, 2).float()
                if mask is not None:
                    hit = hit * mask
                keep |= hit.sum(dim=(0, 2, 3)) > 0
        if not keep.any():
            return logits_a.sum() * 0.0
        return per_class[keep].mean()


def both_valid_mask(s1_batch, s2_batch):
    s1_valid = s1_batch[:, -2:].min(dim=1, keepdim=True).values
    s2_valid = s2_batch[:, -1:]
    return (s1_valid * s2_valid > 0).float()


def compute_class_weights(cfg, counts):
    mode = cfg["loss"]["class_weights"]
    floor = cfg["loss"]["class_weight_floor"]
    counts = torch.as_tensor(counts, dtype=torch.float64).clamp(min=1.0)
    freq = counts / counts.sum()
    if mode == "none":
        weights = torch.ones_like(freq)
    elif mode == "inverse":
        weights = 1.0 / freq
    elif mode == "mfb":
        weights = freq.median() / freq
    elif mode == "sqrt_mfb":
        weights = (freq.median() / freq).sqrt()
    else:
        raise ValueError(f"unknown_class_weights={mode}")
    weights = weights / weights.sum() * len(weights)
    return weights.clamp(min=floor).float()