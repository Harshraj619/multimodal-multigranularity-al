"""Evaluation metrics for ophthalmic diagnosis, calibration, segmentation, and AL curves."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def compute_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) using equal-width confidence bins."""
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if probs.ndim != 2 or len(targets) == 0:
        return float("nan")

    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_classification_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    num_classes: Optional[int] = None,
    n_bins: int = 15,
) -> Dict[str, float]:
    """Compute Macro-F1, AUROC (binary or macro-OvR), Accuracy, and ECE."""
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    preds = probs.argmax(axis=1)

    n_cls = num_classes or probs.shape[1]
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    acc = float((preds == targets).mean())
    ece = compute_ece(probs, targets, n_bins=n_bins)

    try:
        present = np.unique(targets)
        if len(present) < 2:
            auroc = float("nan")
        elif n_cls == 2:
            auroc = float(roc_auc_score(targets, probs[:, 1]))
        else:
            auroc = float(
                roc_auc_score(
                    targets,
                    probs,
                    multi_class="ovr",
                    average="macro",
                    labels=list(range(n_cls)),
                )
            )
    except Exception:
        auroc = float("nan")

    return {
        "macro_f1": macro_f1,
        "auroc": auroc,
        "accuracy": acc,
        "ece": ece,
    }


def compute_multiclass_dice(
    pred_logits: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 3,
    ignore_background: bool = True,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Mean Dice score for Optic Disc/Cup segmentation."""
    preds = pred_logits.argmax(axis=1)
    start_cls = 1 if ignore_background else 0
    scores = {}
    vals = []
    for c in range(start_cls, num_classes):
        p = (preds == c).astype(np.float64)
        t = (targets == c).astype(np.float64)
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        dice = float((2.0 * inter + eps) / (denom + eps))
        scores[f"dice_class_{c}"] = dice
        vals.append(dice)
    scores["mean_dice"] = float(np.mean(vals)) if vals else float("nan")
    return scores


def compute_aubc(budgets: Sequence[float], scores: Sequence[float], normalize: bool = True) -> float:
    """
    Area Under the Budget Curve (AUBC) via trapezoidal rule.
    If normalize=True, divides by total budget span so values lie on the metric scale [0, 1].
    """
    b = np.asarray(budgets, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if len(b) < 2:
        return float(s[0]) if len(s) == 1 else float("nan")
    order = np.argsort(b)
    b, s = b[order], s[order]
    area = float(np.trapezoid(s, b)) if hasattr(np, "trapezoid") else float(np.trapz(s, b))
    if normalize:
        span = b[-1] - b[0]
        return float(area / span) if span > 0 else float("nan")
    return area
