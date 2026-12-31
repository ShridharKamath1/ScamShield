"""Model evaluation utilities: metrics, curves, confusion matrix, and threshold trade-offs."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> List[Dict[str, float]]:
    if len(x) <= max_points:
        indices = np.arange(len(x))
    else:
        indices = np.unique(np.linspace(0, len(x) - 1, num=max_points, dtype=int))
    return [
        {"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)}
        for i in indices
    ]


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute comprehensive binary classification metrics at a given threshold."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2_score": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "false_negative_rate": round(float(fn / max(1, fn + tp)), 4),
        "false_positive_rate": round(float(fp / max(1, fp + tn)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support": {
            "total": int(len(y_true)),
            "spam": int(np.sum(y_true == 1)),
            "ham": int(np.sum(y_true == 0)),
        },
    }


def select_optimal_threshold(
    y_val: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.88,
) -> Dict[str, Any]:
    """Choose a recall-prioritizing decision threshold on the validation set.

    Searches candidate thresholds in [0.20, 0.75] and selects the threshold
    that maximizes F2-score (weighting recall 2x over precision) while keeping
    precision >= min_precision. Falls back to unconstrained best F2 if needed.
    """
    candidates = np.linspace(0.20, 0.75, 56)
    best_constrained: Dict[str, Any] | None = None
    best_unconstrained: Dict[str, Any] | None = None

    for thr in candidates:
        metrics = compute_binary_metrics(y_val, y_prob, float(thr))
        if best_unconstrained is None or metrics["f2_score"] > best_unconstrained["f2_score"]:
            best_unconstrained = metrics
        if metrics["precision"] >= min_precision:
            if best_constrained is None or (
                metrics["f2_score"] > best_constrained["f2_score"]
                or (
                    metrics["f2_score"] == best_constrained["f2_score"]
                    and metrics["f1_score"] > best_constrained["f1_score"]
                )
            ):
                best_constrained = metrics

    chosen = best_constrained or best_unconstrained
    assert chosen is not None
    return {
        "chosen_threshold": chosen["threshold"],
        "selection_strategy": (
            f"Maximized F2-score on validation split with precision >= {min_precision:.2f}"
            if best_constrained
            else "Maximized F2-score on validation split (unconstrained fallback)"
        ),
        "validation_metrics_at_threshold": chosen,
    }


def build_threshold_tradeoff_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: List[float] | None = None,
) -> List[Dict[str, Any]]:
    """Evaluate key metrics across a grid of probability thresholds."""
    if thresholds is None:
        thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80]
    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        m = compute_binary_metrics(y_true, y_prob, thr)
        rows.append(
            {
                "threshold": m["threshold"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "f2_score": m["f2_score"],
                "fn": m["confusion_matrix"]["fn"],
                "fp": m["confusion_matrix"]["fp"],
            }
        )
    return rows


def build_curve_points(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, List[Dict[str, float]]]:
    """Return downsampled ROC and Precision-Recall curve points for visualization."""
    if len(np.unique(y_true)) < 2:
        return {"roc_curve": [], "pr_curve": []}
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    return {
        "roc_curve": _downsample_curve(fpr, tpr, max_points=60),
        "pr_curve": _downsample_curve(recall[::-1], precision[::-1], max_points=60),
    }
