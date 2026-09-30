import numpy as np
import torch

class SemanticMeter:
    def __init__(self, n_classes, ignore_index):
        self.n_classes = n_classes
        self.ignore_index = ignore_index
        self.matrix = np.zeros((n_classes, n_classes), dtype=np.int64)

    def update(self, logits, target):
        pred = logits.argmax(dim=1).flatten().cpu().numpy()
        gt = target.flatten().cpu().numpy()
        keep = gt != self.ignore_index
        pred, gt = pred[keep], gt[keep]
        idx = gt * self.n_classes + pred
        self.matrix += np.bincount(idx, minlength=self.n_classes**2).reshape(
            self.n_classes, self.n_classes
        )

    def iou(self):
        tp = np.diag(self.matrix).astype(np.float64)
        fp = self.matrix.sum(0) - tp
        fn = self.matrix.sum(1) - tp
        denom = tp + fp + fn
        return np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)

    def results(self):
        iou = self.iou()
        total = self.matrix.sum()
        tp = np.diag(self.matrix).sum()
        oa = tp / total if total else 0.0
        expected = (self.matrix.sum(0) * self.matrix.sum(1)).sum() / max(total**2, 1)
        kappa = (oa - expected) / (1 - expected) if expected < 1 else 0.0
        out = {"oa": float(oa), "kappa": float(kappa), "miou": float(np.nanmean(iou))}
        for i, v in enumerate(iou):
            out[f"iou_class{i + 1}"] = float(v)
        return out


class ChangeMeter:
    def __init__(self, ignore_index, threshold=0.5):
        self.ignore_index = ignore_index
        self.threshold = threshold
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, logits, target):
        prob = torch.sigmoid(logits.squeeze(1)).flatten().cpu().numpy()
        gt = target.flatten().cpu().numpy()
        keep = gt != self.ignore_index
        pred = (prob[keep] >= self.threshold).astype(np.int64)
        gt = gt[keep]
        self.tp += int(((pred == 1) & (gt == 1)).sum())
        self.fp += int(((pred == 1) & (gt == 0)).sum())
        self.fn += int(((pred == 0) & (gt == 1)).sum())
        self.tn += int(((pred == 0) & (gt == 0)).sum())

    def results(self):
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        iou = self.tp / max(self.tp + self.fp + self.fn, 1)
        return {
            "change_precision": float(precision),
            "change_recall": float(recall),
            "change_f1": float(f1),
            "change_iou": float(iou),
        }
