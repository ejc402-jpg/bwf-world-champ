"""Tier 0 (BWF Rank Logistic), Sun & Zhang External Elo, and Tier 1 (Sequential Elo) models."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit

from bwf_world_champ.config import (
    DATA_PROCESSED_DIR,
    INTERNAL_VAL_YEARS,
    METRICS_DIR,
    WC_2025_TOURNAMENT_ID,
    get_tier_weight,
)
from bwf_world_champ.evaluation.metrics import evaluate_predictions, log_loss_binary

DEFAULT_RANK_TAIL: float = 500.0
DEFAULT_RANK_C_GRID: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 75.0, 150.0)
DEFAULT_ELO_K_GRID: tuple[float, ...] = (
    16.0,
    24.0,
    32.0,
    48.0,
    64.0,
    80.0,
    96.0,
    112.0,
    128.0,
    160.0,
)
ELO_INIT_RATING: float = 1500.0
ELO_SCALE: float = 400.0


def _fit_zero_intercept_logistic(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    l2_reg: float = 1e-6,
) -> NDArray[np.float64]:
    """Fit zero-intercept logistic regression via L-BFGS-B (guarantees exact antisymmetry)."""
    n_samples, n_features = x.shape
    w0 = np.zeros(n_features, dtype=np.float64)

    def loss_and_grad(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        logits = x @ w
        # Numerically stable softplus(logits) - y * logits
        loss_vec = np.logaddexp(0.0, logits) - y * logits
        loss = float(np.mean(loss_vec) + 0.5 * l2_reg * np.dot(w, w))
        probs = expit(logits)
        grad = (x.T @ (probs - y)) / float(n_samples) + l2_reg * w
        return loss, np.asarray(grad, dtype=np.float64)

    result = minimize(
        loss_and_grad,
        w0,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Zero-intercept logistic optimization failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64)


def _rank_features(
    rank_a: ArrayLike,
    rank_b: ArrayLike,
    *,
    c: float,
    tail_rank: float = DEFAULT_RANK_TAIL,
) -> NDArray[np.float64]:
    """Build strictly antisymmetric rank features [z(r_A) - z(r_B), m_A - m_B]."""
    ra = np.asarray(rank_a, dtype=np.float64)
    rb = np.asarray(rank_b, dtype=np.float64)
    missing_a = np.isnan(ra) | (ra <= 0.0)
    missing_b = np.isnan(rb) | (rb <= 0.0)
    ra_imp = np.where(missing_a, tail_rank, ra)
    rb_imp = np.where(missing_b, tail_rank, rb)

    z_diff = (-np.log(ra_imp + c)) - (-np.log(rb_imp + c))
    m_diff = missing_a.astype(np.float64) - missing_b.astype(np.float64)
    return np.column_stack([z_diff, m_diff])


@dataclass(frozen=True)
class BwfRankBaseline:
    """Tier 0 — Antisymmetric zero-intercept BWF Official Ranking logistic model."""

    c: float
    tail_rank: float
    w_rank: float
    w_missing: float

    @classmethod
    def fit(
        cls,
        rank_a: ArrayLike,
        rank_b: ArrayLike,
        y: ArrayLike,
        *,
        c: float = 10.0,
        tail_rank: float = DEFAULT_RANK_TAIL,
        l2_reg: float = 1e-6,
    ) -> BwfRankBaseline:
        """Fit zero-intercept logistic weights for fixed offset ``c`` and ``tail_rank``."""
        x = _rank_features(rank_a, rank_b, c=c, tail_rank=tail_rank)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        w = _fit_zero_intercept_logistic(x, y_arr, l2_reg=l2_reg)
        return cls(
            c=float(c),
            tail_rank=float(tail_rank),
            w_rank=float(w[0]),
            w_missing=float(w[1]),
        )

    def predict_proba(self, rank_a: ArrayLike, rank_b: ArrayLike) -> NDArray[np.float64]:
        """Predict P(A beats B) preserving exact orientation symmetry."""
        x = _rank_features(rank_a, rank_b, c=self.c, tail_rank=self.tail_rank)
        w = np.array([self.w_rank, self.w_missing], dtype=np.float64)
        return np.asarray(expit(x @ w), dtype=np.float64)

    def predict_pair(self, rank_a: float | None, rank_b: float | None) -> float:
        """Predict scalar P(A beats B) for a single matchup."""
        ra = float("nan") if rank_a is None else float(rank_a)
        rb = float("nan") if rank_b is None else float(rank_b)
        return float(self.predict_proba([ra], [rb])[0])


def tune_bwf_rank_baseline(
    train_df: pd.DataFrame,
    *,
    c_grid: tuple[float, ...] = DEFAULT_RANK_C_GRID,
    tail_rank: float = DEFAULT_RANK_TAIL,
    internal_val_years: tuple[int, int] = INTERNAL_VAL_YEARS,
) -> tuple[BwfRankBaseline, list[dict[str, float]]]:
    """Tune offset ``c`` on 2022-2023 internal val Log-Loss, then refit on full train split."""
    years = pd.to_datetime(train_df["start_date"]).dt.year
    val_mask = years.isin(internal_val_years)
    fit_mask = years < min(internal_val_years)

    fit_sub = train_df.loc[fit_mask]
    val_sub = train_df.loc[val_mask]
    if len(fit_sub) == 0 or len(val_sub) == 0:
        raise ValueError("Training DataFrame lacks rows for internal validation split.")

    tuning_log: list[dict[str, float]] = []
    best_c = c_grid[0]
    best_ll = float("inf")

    for c_val in c_grid:
        candidate = BwfRankBaseline.fit(
            fit_sub["rank_a"],
            fit_sub["rank_b"],
            fit_sub["y"],
            c=c_val,
            tail_rank=tail_rank,
        )
        p_val = candidate.predict_proba(val_sub["rank_a"], val_sub["rank_b"])
        ll = log_loss_binary(val_sub["y"], p_val)
        tuning_log.append(
            {
                "c": float(c_val),
                "internal_val_log_loss": ll,
                "w_rank": candidate.w_rank,
                "w_missing": candidate.w_missing,
            }
        )
        if ll < best_ll:
            best_ll = ll
            best_c = c_val

    # Freeze best_c and refit weights strictly on the full train split (2006-2023)
    final_model = BwfRankBaseline.fit(
        train_df["rank_a"],
        train_df["rank_b"],
        train_df["y"],
        c=best_c,
        tail_rank=tail_rank,
    )
    return final_model, tuning_log


def predict_external_elo_standard(
    ext_elo_a: ArrayLike,
    ext_elo_b: ArrayLike,
    *,
    scale: float = ELO_SCALE,
) -> NDArray[np.float64]:
    """Standard Elo win probability from Sun & Zhang pre-match Elo ratings."""
    diff = np.asarray(ext_elo_a, dtype=np.float64) - np.asarray(ext_elo_b, dtype=np.float64)
    return np.asarray(expit(diff * (math.log(10.0) / scale)), dtype=np.float64)


def fit_external_elo_scale(
    ext_elo_a: ArrayLike,
    ext_elo_b: ArrayLike,
    y: ArrayLike,
) -> float:
    """Fit a zero-intercept logistic slope on 2024 val, returning the calibrated Elo scale."""
    diff = (
        np.asarray(ext_elo_a, dtype=np.float64) - np.asarray(ext_elo_b, dtype=np.float64)
    ).reshape(-1, 1)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    w = _fit_zero_intercept_logistic(diff, y_arr, l2_reg=1e-10)
    slope = float(w[0])
    if slope <= 0.0:
        raise RuntimeError(f"Calibrated external Elo slope must be positive, got {slope}")
    return float(math.log(10.0) / slope)


@dataclass(frozen=True)
class SequentialEloResult:
    """Outputs of a chronological Tier 1 Sequential Elo pass."""

    p_pred: NDArray[np.float64]
    pre_elo_a: NDArray[np.float64]
    pre_elo_b: NDArray[np.float64]
    final_ratings: dict[int, float]
    base_k: float
    use_tier_weights: bool
    init_rating: float = ELO_INIT_RATING
    scale: float = ELO_SCALE

    def predict_pair(self, player_a_id: int, player_b_id: int) -> float:
        """Predict P(player_a beats player_b) from final ratings."""
        ra = self.final_ratings.get(int(player_a_id), self.init_rating)
        rb = self.final_ratings.get(int(player_b_id), self.init_rating)
        return float(expit((ra - rb) * (math.log(10.0) / self.scale)))


def run_sequential_elo(
    df: pd.DataFrame,
    *,
    base_k: float = 32.0,
    use_tier_weights: bool = False,
    init_rating: float = ELO_INIT_RATING,
    scale: float = ELO_SCALE,
) -> SequentialEloResult:
    """Run a strict chronological pre-match sequential Elo pass over ``df``.

    Every prediction ``p_pred[t]`` uses strictly matches ``0 .. t-1`` (zero leakage),
    and the Elo update is strictly invariant to canonical A/B player orientation.
    """
    n = len(df)
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return SequentialEloResult(
            p_pred=empty,
            pre_elo_a=empty,
            pre_elo_b=empty,
            final_ratings={},
            base_k=float(base_k),
            use_tier_weights=bool(use_tier_weights),
            init_rating=float(init_rating),
            scale=float(scale),
        )

    player_a_ids = df["player_a_id"].to_numpy(dtype=np.int64)
    player_b_ids = df["player_b_id"].to_numpy(dtype=np.int64)
    y_arr = df["y"].to_numpy(dtype=np.float64)

    # Compact integer indexing for fast pure-Python sequential loop
    unique_ids = np.unique(np.concatenate([player_a_ids, player_b_ids]))
    idx_a = np.searchsorted(unique_ids, player_a_ids)
    idx_b = np.searchsorted(unique_ids, player_b_ids)

    if use_tier_weights and "ranking_level" in df.columns:
        tier_weights = np.array(
            [get_tier_weight(lvl) for lvl in df["ranking_level"].tolist()],
            dtype=np.float64,
        )
        k_arr = base_k * tier_weights
    else:
        k_arr = np.full(n, float(base_k), dtype=np.float64)

    ratings = np.full(unique_ids.size, float(init_rating), dtype=np.float64)
    p_pred = np.empty(n, dtype=np.float64)
    pre_elo_a = np.empty(n, dtype=np.float64)
    pre_elo_b = np.empty(n, dtype=np.float64)

    ln10_over_scale = math.log(10.0) / float(scale)

    for i in range(n):
        ia = int(idx_a[i])
        ib = int(idx_b[i])
        ra = float(ratings[ia])
        rb = float(ratings[ib])
        pre_elo_a[i] = ra
        pre_elo_b[i] = rb

        diff = (ra - rb) * ln10_over_scale
        if diff >= 0.0:
            ez = math.exp(-diff)
            p_i = 1.0 / (1.0 + ez)
        else:
            ez = math.exp(diff)
            p_i = ez / (1.0 + ez)
        p_pred[i] = p_i

        delta = float(k_arr[i]) * (float(y_arr[i]) - p_i)
        ratings[ia] = ra + delta
        ratings[ib] = rb - delta

    final_ratings = {int(pid): float(ratings[idx]) for idx, pid in enumerate(unique_ids)}
    return SequentialEloResult(
        p_pred=p_pred,
        pre_elo_a=pre_elo_a,
        pre_elo_b=pre_elo_b,
        final_ratings=final_ratings,
        base_k=float(base_k),
        use_tier_weights=bool(use_tier_weights),
        init_rating=float(init_rating),
        scale=float(scale),
    )


def tune_sequential_elo(
    train_df: pd.DataFrame,
    *,
    k_grid: tuple[float, ...] = DEFAULT_ELO_K_GRID,
    init_rating: float = ELO_INIT_RATING,
    scale: float = ELO_SCALE,
    internal_val_years: tuple[int, int] = INTERNAL_VAL_YEARS,
) -> tuple[float, bool, list[dict[str, Any]]]:
    """Tune Sequential Elo ``base_k`` and tier weighting strictly on 2022-2023 Log-Loss."""
    years = pd.to_datetime(train_df["start_date"]).dt.year
    val_mask = years.isin(internal_val_years).to_numpy()
    if not np.any(val_mask):
        raise ValueError("train_df contains no rows in internal_val_years.")

    y_val = train_df.loc[val_mask, "y"].to_numpy(dtype=np.float64)
    tuning_records: list[dict[str, Any]] = []
    best_k = k_grid[0]
    best_tier_weighted = False
    best_ll = float("inf")

    for use_tier_weights in (False, True):
        for k_val in k_grid:
            res = run_sequential_elo(
                train_df,
                base_k=k_val,
                use_tier_weights=use_tier_weights,
                init_rating=init_rating,
                scale=scale,
            )
            ll = log_loss_binary(y_val, res.p_pred[val_mask])
            tuning_records.append(
                {
                    "base_k": float(k_val),
                    "use_tier_weights": bool(use_tier_weights),
                    "internal_val_log_loss": ll,
                }
            )
            if ll < best_ll:
                best_ll = ll
                best_k = k_val
                best_tier_weighted = use_tier_weights

    return float(best_k), bool(best_tier_weighted), tuning_records


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict JSON serialization."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _evaluate_slices(df: pd.DataFrame, p_pred: NDArray[np.float64]) -> dict[str, Any]:
    """Evaluate predictions on 2024 val (all & elite), 2025 test (all & elite), and 2025 WC."""
    val_mask = (df["split"] == "val").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()
    elite_mask = df["is_elite"].to_numpy(dtype=bool)
    wc_mask = (df["tournament_id"] == WC_2025_TOURNAMENT_ID).to_numpy()

    y = df["y"].to_numpy(dtype=np.float64)
    slices = {
        "val_2024_all": val_mask,
        "val_2024_elite": val_mask & elite_mask,
        "test_2025_all": test_mask,
        "test_2025_elite": test_mask & elite_mask,
        "wc_2025_paris": wc_mask,
    }
    return {
        name: evaluate_predictions(y[mask], p_pred[mask])
        for name, mask in slices.items()
        if np.any(mask)
    }


def run_baselines_benchmark(
    processed_dir: Path = DATA_PROCESSED_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    """Fit/tune Tier 0, Sun & Zhang External Elo, and Tier 1 Sequential Elo; save JSON report."""
    df = pd.read_parquet(processed_dir / "ms_matches.parquet")
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True)
    val_df = df.loc[df["split"] == "val"].reset_index(drop=True)

    # 1. Tier 0 — Official BWF Rank Logistic
    tier0_model, tier0_tuning = tune_bwf_rank_baseline(train_df)
    p_tier0 = tier0_model.predict_proba(df["rank_a"], df["rank_b"])

    # 2. Sun & Zhang External Elo (Standard 400 scale + 2024-calibrated scale)
    p_ext_std = predict_external_elo_standard(df["ext_elo_a"], df["ext_elo_b"], scale=ELO_SCALE)
    cal_scale_2024 = fit_external_elo_scale(val_df["ext_elo_a"], val_df["ext_elo_b"], val_df["y"])
    p_ext_cal = predict_external_elo_standard(
        df["ext_elo_a"], df["ext_elo_b"], scale=cal_scale_2024
    )

    # 3. Tier 1 — Sequential Match-Outcome Elo (tuned strictly on 2022-2023 internal val)
    best_k, best_tier_weighted, tier1_tuning = tune_sequential_elo(train_df)
    tier1_res = run_sequential_elo(
        df,
        base_k=best_k,
        use_tier_weights=best_tier_weighted,
    )

    # Also record the best constant-K and best tier-weighted-K summary for transparency
    const_records = [r for r in tier1_tuning if not r["use_tier_weights"]]
    weighted_records = [r for r in tier1_tuning if r["use_tier_weights"]]
    best_const = min(const_records, key=lambda r: float(r["internal_val_log_loss"]))
    best_weighted = min(weighted_records, key=lambda r: float(r["internal_val_log_loss"]))

    report: dict[str, Any] = {
        "protocol": {
            "train_split": "2006-2023 (internal hyperparameter tuning on 2022-2023)",
            "val_calibration_split": "2024",
            "test_holdout_split": "2025",
            "wc_2025_tournament_id": WC_2025_TOURNAMENT_ID,
        },
        "tier0_bwf_rank": {
            "hyperparameters": {
                "c": tier0_model.c,
                "tail_rank": tier0_model.tail_rank,
                "w_rank": tier0_model.w_rank,
                "w_missing": tier0_model.w_missing,
            },
            "internal_val_tuning": tier0_tuning,
            "metrics": _evaluate_slices(df, p_tier0),
        },
        "external_sun_zhang_elo_standard": {
            "hyperparameters": {"scale": ELO_SCALE},
            "metrics": _evaluate_slices(df, p_ext_std),
        },
        "external_sun_zhang_elo_calibrated_2024": {
            "hyperparameters": {"calibrated_scale_2024": cal_scale_2024},
            "metrics": _evaluate_slices(df, p_ext_cal),
        },
        "tier1_sequential_elo": {
            "hyperparameters": {
                "base_k": tier1_res.base_k,
                "use_tier_weights": tier1_res.use_tier_weights,
                "init_rating": tier1_res.init_rating,
                "scale": tier1_res.scale,
                "best_constant_k_internal_val": best_const,
                "best_tier_weighted_k_internal_val": best_weighted,
            },
            "internal_val_tuning": tier1_tuning,
            "metrics": _evaluate_slices(df, tier1_res.p_pred),
        },
    }

    clean_report: dict[str, Any] = _sanitize_json(report)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "baselines_2025.json"
    out_path.write_text(
        json.dumps(clean_report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return clean_report
