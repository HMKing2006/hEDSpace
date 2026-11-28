"""Evaluation metrics, threshold optimization, calibration, and prior recalibration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _average_precision_numpy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact step-wise average precision (PR-AUC) matching sklearn.metrics.average_precision_score."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]
    # Group ties at identical predicted scores
    distinct_idx = np.where(np.diff(p_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    precisions = tps / (tps + fps)
    recalls = tps / n_pos
    recalls_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - recalls_prev) * precisions))


def _roc_auc_numpy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U) handling ties via average ranks."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.empty_like(p_sorted, dtype=np.float64)
    i = 0
    n = p_sorted.size
    while i < n:
        j = i + 1
        while j < n and p_sorted[j] == p_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_ranks_sum = ranks[y[order] == 1].sum()
    return float((pos_ranks_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bayes_prior_recalibration(
    probs: np.ndarray | list[float],
    source_prior: float,
    target_prior: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Shift calibrated posterior probabilities from ``source_prior`` to ``target_prior``."""
    if not (0.0 < source_prior < 1.0) or not (0.0 < target_prior < 1.0):
        raise ValueError("source_prior and target_prior must lie strictly in (0, 1).")
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    odds_source = source_prior / (1.0 - source_prior)
    odds_target = target_prior / (1.0 - target_prior)
    ratio = odds_target / odds_source
    p_odds = p / (1.0 - p)
    recal_odds = p_odds * ratio
    return recal_odds / (1.0 + recal_odds)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute uniform-width Expected Calibration Error and per-bin summary."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = float(len(y))
    ece = 0.0
    bins: list[dict[str, float]] = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_pred = float(p[mask].mean())
        emp_rate = float(y[mask].mean())
        ece += (cnt / n) * abs(emp_rate - mean_pred)
        bins.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "mean_pred": mean_pred,
                "emp_rate": emp_rate,
            }
        )
    return float(ece), bins


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
) -> float:
    """Select decision threshold strictly on inner validation predictions."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.sum() == 0:
        return 0.5
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]
    distinct_idx = np.where(np.diff(p_sorted))[0]
    cand_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[cand_idxs]
    fps = (1 + cand_idxs) - tps
    fns = int(y.sum()) - tps

    if metric == "f1":
        denom = 2 * tps + fps + fns
        scores = np.where(denom > 0, (2.0 * tps) / np.maximum(denom, 1), 0.0)
    else:
        raise ValueError(f"Unsupported threshold metric: {metric!r}")

    best_pos = int(np.argmax(scores))
    return float(p_sorted[cand_idxs[best_pos]])


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    top_k_fracs: tuple[float, ...] = (0.005, 0.01, 0.05),
) -> dict[str, Any]:
    """Compute ranking, calibration, and thresholded metrics at real prevalence."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = int(y.size)
    n_pos = int(y.sum())

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        pr_auc = float(average_precision_score(y, p)) if n_pos > 0 else 0.0
        roc_auc = float(roc_auc_score(y, p)) if 0 < n_pos < n else float("nan")
    except ImportError:
        pr_auc = _average_precision_numpy(y, p)
        roc_auc = _roc_auc_numpy(y, p)

    brier = float(np.mean((p - y) ** 2))
    ece, _ = expected_calibration_error(y, p, n_bins=10)

    preds = (p >= threshold).astype(np.int64)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    out: dict[str, Any] = {
        "n_samples": n,
        "n_pos": n_pos,
        "prevalence": float(n_pos / n) if n > 0 else 0.0,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
        "ece": ece,
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
    }

    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    for frac in top_k_fracs:
        k = max(1, int(math.ceil(frac * n)))
        prec_k = float(y_sorted[:k].mean())
        label = f"precision_at_top_{frac * 100:g}pct".replace(".", "_")
        out[label] = prec_k

    return out


def summarize_outer_folds(fold_metrics: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate mean, std, and 95% normal CI across outer cross-validation folds."""
    if not fold_metrics:
        return {}
    skip_keys = {"outer_fold", "n_samples", "n_pos"}
    numeric_keys = [
        k
        for k, v in fold_metrics[0].items()
        if k not in skip_keys and isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    summary: dict[str, dict[str, float]] = {}
    for key in numeric_keys:
        vals = [
            float(m[key])
            for m in fold_metrics
            if key in m and m[key] is not None and not math.isnan(float(m[key]))
        ]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        half_ci = 1.96 * std / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
        summary[key] = {
            "mean": mean,
            "std": std,
            "ci95_low": mean - half_ci,
            "ci95_high": mean + half_ci,
            "n_folds": len(arr),
        }
    return summary
