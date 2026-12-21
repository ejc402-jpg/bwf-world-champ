"""Probabilistic evaluation metrics for match outcomes and knockout brackets."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import roc_auc_score


def _as_binary_and_probs(
    y_true: ArrayLike,
    p_pred: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(p_pred, dtype=np.float64).ravel()
    if y.shape != p.shape:
        raise ValueError(f"Shape mismatch: y_true {y.shape} vs p_pred {p.shape}")
    if y.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if np.any(np.isnan(y)) or np.any(np.isnan(p)):
        raise ValueError("y_true and p_pred must not contain NaNs.")
    return y, p


def log_loss_binary(
    y_true: ArrayLike,
    p_pred: ArrayLike,
    *,
    eps: float = 1e-12,
) -> float:
    """Binary cross-entropy (Log-Loss) with safe probability clipping at [eps, 1 - eps]."""
    y, p = _as_binary_and_probs(y_true, p_pred)
    p_clip = np.clip(p, eps, 1.0 - eps)
    loss = -(y * np.log(p_clip) + (1.0 - y) * np.log1p(-p_clip))
    return float(np.mean(loss))


def brier_score(y_true: ArrayLike, p_pred: ArrayLike) -> float:
    """Mean squared probability error (Brier score)."""
    y, p = _as_binary_and_probs(y_true, p_pred)
    return float(np.mean((p - y) ** 2))


def calibration_bins(
    y_true: ArrayLike,
    p_pred: ArrayLike,
    *,
    n_bins: int = 15,
) -> list[dict[str, float | int]]:
    """Compute equal-width calibration bin statistics for reliability diagrams."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    y, p = _as_binary_and_probs(y_true, p_pred)
    p_clip = np.clip(p, 0.0, 1.0)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Assign each probability to bin 0..n_bins-1, putting p == 1.0 in the last bin.
    bin_idx = np.minimum(np.floor(p_clip * n_bins).astype(np.int64), n_bins - 1)

    bins: list[dict[str, float | int]] = []
    for idx in range(n_bins):
        mask = bin_idx == idx
        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(p_clip[mask]))
            emp_rate = float(np.mean(y[mask]))
            gap = abs(mean_pred - emp_rate)
        else:
            mean_pred = float("nan")
            emp_rate = float("nan")
            gap = 0.0
        bins.append(
            {
                "bin_index": idx,
                "bin_lower": float(edges[idx]),
                "bin_upper": float(edges[idx + 1]),
                "count": count,
                "mean_pred": mean_pred,
                "empirical_rate": emp_rate,
                "abs_gap": gap,
            }
        )
    return bins


def expected_calibration_error(
    y_true: ArrayLike,
    p_pred: ArrayLike,
    *,
    n_bins: int = 15,
) -> float:
    """Weighted Expected Calibration Error (ECE) over equal-width probability bins."""
    y, p = _as_binary_and_probs(y_true, p_pred)
    bins = calibration_bins(y, p, n_bins=n_bins)
    n_total = float(y.size)
    ece = sum(
        (float(b["count"]) / n_total) * float(b["abs_gap"])
        for b in bins
        if int(b["count"]) > 0
    )
    return float(ece)


def roc_auc(y_true: ArrayLike, p_pred: ArrayLike) -> float:
    """Area under the ROC curve (returns NaN if only one class is present)."""
    y, p = _as_binary_and_probs(y_true, p_pred)
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def accuracy(y_true: ArrayLike, p_pred: ArrayLike) -> float:
    """Orientation-symmetric classification accuracy (ties at p == 0.5 receive 0.5 credit)."""
    y, p = _as_binary_and_probs(y_true, p_pred)
    correct = np.where(
        p == 0.5,
        0.5,
        ((p > 0.5) == (y == 1.0)).astype(np.float64),
    )
    return float(np.mean(correct))


def upset_metrics(
    y_true: ArrayLike,
    p_pred: ArrayLike,
    *,
    favorite_threshold: float = 0.60,
) -> dict[str, float | int]:
    """Compute upset rate, upset log-loss, and upset Brier score on favorite matches."""
    if not (0.5 <= favorite_threshold <= 1.0):
        raise ValueError(
            f"favorite_threshold must lie in [0.5, 1.0], got {favorite_threshold}"
        )
    y, p = _as_binary_and_probs(y_true, p_pred)
    fav_prob = np.maximum(p, 1.0 - p)
    has_favorite = fav_prob >= favorite_threshold
    n_fav = int(np.sum(has_favorite))
    if n_fav == 0:
        return {
            "favorite_threshold": float(favorite_threshold),
            "n_favorite_matches": 0,
            "n_upsets": 0,
            "upset_rate": float("nan"),
            "expected_upset_rate": float("nan"),
            "upset_log_loss": float("nan"),
            "upset_brier_score": float("nan"),
        }

    y_fav = y[has_favorite]
    p_fav = p[has_favorite]
    fav_is_a = p_fav >= 0.5
    fav_won = (fav_is_a & (y_fav == 1.0)) | ((~fav_is_a) & (y_fav == 0.0))
    is_upset = ~fav_won
    n_upsets = int(np.sum(is_upset))

    upset_rate = float(n_upsets / n_fav)
    expected_upset_rate = float(np.mean(1.0 - np.maximum(p_fav, 1.0 - p_fav)))
    if n_upsets > 0:
        upset_ll = log_loss_binary(y_fav[is_upset], p_fav[is_upset])
        upset_bs = brier_score(y_fav[is_upset], p_fav[is_upset])
    else:
        upset_ll = float("nan")
        upset_bs = float("nan")

    return {
        "favorite_threshold": float(favorite_threshold),
        "n_favorite_matches": n_fav,
        "n_upsets": n_upsets,
        "upset_rate": upset_rate,
        "expected_upset_rate": expected_upset_rate,
        "upset_log_loss": upset_ll,
        "upset_brier_score": upset_bs,
    }


def tournament_rps(
    pred_round_probs: ArrayLike,
    actual_round_index: int,
) -> float:
    """Rank Probability Score (RPS) for an ordered discrete tournament finish distribution.

    Parameters
    ----------
    pred_round_probs:
        1D array of probabilities over ordered finish categories ``0 .. K-1``
        (e.g., ``[R64, R32, R16, QF, SF, Runner-Up, Champion]``). Must sum to ~1.
    actual_round_index:
        Integer index ``0 <= actual_round_index < K`` of the player's actual finish.
    """
    probs = np.asarray(pred_round_probs, dtype=np.float64).ravel()
    k = probs.size
    if k < 2:
        raise ValueError(f"pred_round_probs must have at least 2 categories, got {k}")
    if np.any(np.isnan(probs)) or np.any(probs < -1e-9):
        raise ValueError("pred_round_probs must be non-negative and finite.")
    total = float(np.sum(probs))
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"pred_round_probs must sum to 1.0, got {total}")
    if not (0 <= actual_round_index < k):
        raise ValueError(
            f"actual_round_index must be in [0, {k - 1}], got {actual_round_index}"
        )

    probs = probs / total
    cum_pred = np.cumsum(probs)[:-1]
    cum_actual = (np.arange(k - 1) >= actual_round_index).astype(np.float64)
    return float(np.mean((cum_pred - cum_actual) ** 2))


def evaluate_predictions(
    y_true: ArrayLike,
    p_pred: ArrayLike,
    *,
    n_bins: int = 15,
    favorite_threshold: float = 0.60,
) -> dict[str, Any]:
    """Return a clean JSON-serializable summary of probabilistic classification metrics."""
    y, p = _as_binary_and_probs(y_true, p_pred)
    upset = upset_metrics(y, p, favorite_threshold=favorite_threshold)
    return {
        "n_matches": int(y.size),
        "log_loss": log_loss_binary(y, p),
        "brier_score": brier_score(y, p),
        "ece": expected_calibration_error(y, p, n_bins=n_bins),
        "roc_auc": roc_auc(y, p),
        "accuracy": accuracy(y, p),
        "n_favorite_matches": int(upset["n_favorite_matches"]),
        "n_upsets": int(upset["n_upsets"]),
        "upset_rate": float(upset["upset_rate"]),
        "expected_upset_rate": float(upset["expected_upset_rate"]),
        "upset_log_loss": float(upset["upset_log_loss"]),
        "upset_brier_score": float(upset["upset_brier_score"]),
    }
