import numpy as np
import torch

from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as ndi_label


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


class ObjectMeter:
    """Object level detection rate for one class, at a minimum footprint overlap.

    Reference components are connected components of the ground truth mask for
    the target class. A reference component counts as detected when at least
    min_overlap of its pixels are predicted as the target class. The reverse
    direction gives object level precision. Objects are counted per timestamp,
    so a patch evaluated at t1 and t2 contributes twice.

    connectivity=1 is 4 connectivity, chosen because 8 connectivity merged
    central Hanoi into single components during the Phase 2 footprint work.
    """

    def __init__(self, target_class, ignore_index, min_overlap=0.5, connectivity=1):
        self.target_class = target_class
        self.ignore_index = ignore_index
        self.min_overlap = min_overlap
        self.structure = generate_binary_structure(2, connectivity)
        self.ref_total = 0
        self.ref_hit = 0
        self.pred_total = 0
        self.pred_hit = 0
        self.ref_pixels = 0

    def update(self, logits, target):
        pred = logits.argmax(dim=1).cpu().numpy()
        gt = target.cpu().numpy()
        for p, g in zip(pred, gt):
            valid = g != self.ignore_index
            gmask = (g == self.target_class) & valid
            pmask = (p == self.target_class) & valid
            ref_n, ref_hit, ref_px = self.score(gmask, pmask)
            pred_n, pred_hit, _ = self.score(pmask, gmask)
            self.ref_total += ref_n
            self.ref_hit += ref_hit
            self.ref_pixels += ref_px
            self.pred_total += pred_n
            self.pred_hit += pred_hit

    def score(self, source, other):
        labelled, n = ndi_label(source, structure=self.structure)
        if n == 0:
            return 0, 0, 0
        flat = labelled.ravel()
        sizes = np.bincount(flat, minlength=n + 1)[1:]
        hits = np.bincount(flat[other.ravel()], minlength=n + 1)[1:]
        fraction = hits / np.maximum(sizes, 1)
        return n, int((fraction >= self.min_overlap).sum()), int(sizes.sum())

    def results(self):
        recall = self.ref_hit / max(self.ref_total, 1)
        precision = self.pred_hit / max(self.pred_total, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        mean_size = self.ref_pixels / max(self.ref_total, 1)
        k = self.target_class + 1
        return {
            f"object_recall_class{k}": float(recall),
            f"object_precision_class{k}": float(precision),
            f"object_f1_class{k}": float(f1),
            f"object_n_reference_class{k}": int(self.ref_total),
            f"object_n_predicted_class{k}": int(self.pred_total),
            f"object_mean_reference_size_px_class{k}": float(mean_size),
        }
