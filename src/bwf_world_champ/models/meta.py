"""Tier 3 — Pre-Match Context & Exact Markov-Coupled Meta-Model + Full Pipeline Persistence."""

from __future__ import annotations

import json
import math
import pickle
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from bwf_world_champ.config import (
    DATA_PROCESSED_DIR,
    INTERNAL_VAL_YEARS,
    METRICS_DIR,
    MODELS_DIR,
    SCORING_3X21,
    WC_2025_TOURNAMENT_ID,
)
from bwf_world_champ.evaluation.metrics import (
    calibration_bins,
    evaluate_predictions,
    log_loss_binary,
)
from bwf_world_champ.models.baselines import (
    ELO_SCALE,
    BwfRankBaseline,
    fit_external_elo_scale,
    predict_external_elo_standard,
    run_sequential_elo,
    tune_bwf_rank_baseline,
    tune_sequential_elo,
)
from bwf_world_champ.models.markov import (
    MatchDistribution,
    d_game_win_prob_dp_vec,
    game_win_prob_vec,
    match_outcome_probs,
    match_win_prob,
    match_win_prob_vec,
)
from bwf_world_champ.models.state_space import (
    PlayerState,
    StateSpaceParams,
    StateSpaceResult,
    apply_inactivity_drift,
    run_state_space,
    tune_state_space_and_ablation,
)

FEATURE_NAMES: tuple[str, ...] = (
    "z_skill",
    "mu_diff",
    "recent_point_share_diff",
    "h2h_shrunk_diff",
    "fatigue_7d_diff",
    "rest_log_diff",
    "age_diff",
    "home_adv_diff",
)

DEFAULT_EMA_DECAY: float = 0.85
DEFAULT_KAPPA_H2H_GRID: tuple[float, ...] = (2.0, 4.0, 8.0)
DEFAULT_L2_GRID: tuple[float, ...] = (1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2)
DEFAULT_WARMUP_START_YEAR: int = 2008
PRE_WC2025_CUTOFF_DATE: str = "2025-08-24"
_Z_90_CI: float = 1.6448536269514722

KEY_TRAJECTORY_PLAYERS: tuple[str, ...] = (
    "LIN Dan",
    "LEE Chong Wei",
    "CHEN Long",
    "Kento MOMOTA",
    "Viktor AXELSEN",
    "SHI Yu Qi",
    "Kunlavut VITIDSARN",
    "Anders ANTONSEN",
    "Alex LANIER",
    "Victor LAI",
)


@dataclass(frozen=True)
class PlayerContextState:
    """Strictly pre-match / snapshot contextual state for a single player."""

    player_id: int
    ema_point_share: float = 0.50
    last_match_ordinal: int | None = None
    recent_matches_7d: tuple[tuple[int, float], ...] = ()
    age_years: float | None = None
    association: str | None = None
    latest_rank: float | None = None
    n_matches: int = 0


@dataclass(frozen=True)
class MatchupContext:
    """Contextual metadata for a head-to-head prediction."""

    match_ordinal_day: int | None = None
    h2h_wins_a: int = 0
    h2h_wins_b: int = 0
    is_home_a: bool = False
    is_home_b: bool = False
    age_a: float | None = None
    age_b: float | None = None
    fatigue_points_7d_a: float | None = None
    fatigue_points_7d_b: float | None = None


@dataclass(frozen=True)
class MatchupPrediction:
    """Full probabilistic head-to-head output under a given BWF scoring rule."""

    p_win: float
    p_rally: float
    p_win_ci_low: float
    p_win_ci_high: float
    distribution: MatchDistribution
    cold_start_tag: str
    scoring: tuple[int, int]
    feature_vector: dict[str, float]


@dataclass(frozen=True)
class FeatureExtractionResult:
    """Outputs of sequential leak-free pre-match feature extraction."""

    x: NDArray[np.float64]
    feature_names: tuple[str, ...]
    ema_decay: float
    kappa_h2h: float
    player_contexts: dict[int, PlayerContextState]
    h2h_records: dict[tuple[int, int], tuple[int, int]]


def _days_since_epoch(dates: pd.Series) -> NDArray[np.int64]:
    return np.asarray(pd.to_datetime(dates).to_numpy(dtype="datetime64[D]"), dtype=np.int64)


def extract_prematch_features(
    df: pd.DataFrame,
    state_res: StateSpaceResult,
    *,
    ema_decay: float = DEFAULT_EMA_DECAY,
    kappa_h2h: float = 4.0,
) -> FeatureExtractionResult:
    """Extract strictly leak-free antisymmetric pre-match features for every row in ``df``.

    Every row ``i`` uses ONLY information from matches strictly preceding ``i`` and
    Tier 2 pre-match beliefs ``(mu_pre, sigma_pre)``. Swapping player A and player B
    negates every feature column identically: ``X(B, A) == -X(A, B)``.
    """
    n = len(df)
    n_feat = len(FEATURE_NAMES)
    if n == 0:
        return FeatureExtractionResult(
            x=np.zeros((0, n_feat), dtype=np.float64),
            feature_names=FEATURE_NAMES,
            ema_decay=float(ema_decay),
            kappa_h2h=float(kappa_h2h),
            player_contexts={},
            h2h_records={},
        )

    if len(state_res.mu_a_pre) != n:
        raise ValueError(
            f"StateSpaceResult length ({len(state_res.mu_a_pre)}) != DataFrame length ({n})"
        )

    pa_list = df["player_a_id"].to_numpy(dtype=np.int64).tolist()
    pb_list = df["player_b_id"].to_numpy(dtype=np.int64).tolist()
    y_list = df["y"].to_numpy(dtype=np.int64).tolist()
    ps_a_list = (
        df["point_share_a"].to_numpy(dtype=np.float64).tolist()
        if "point_share_a" in df.columns
        else [0.55 if y == 1 else 0.45 for y in y_list]
    )
    tot_pts_list = (
        df["total_points"].to_numpy(dtype=np.float64).tolist()
        if "total_points" in df.columns
        else [80.0] * n
    )
    date_col = "match_date" if "match_date" in df.columns else "start_date"
    day_list = _days_since_epoch(df[date_col]).tolist()

    age_a_arr = (
        df["age_a"].to_numpy(dtype=np.float64)
        if "age_a" in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    age_b_arr = (
        df["age_b"].to_numpy(dtype=np.float64)
        if "age_b" in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    home_a_arr = (
        df["is_home_a"].to_numpy(dtype=np.float64)
        if "is_home_a" in df.columns
        else np.zeros(n, dtype=np.float64)
    )
    home_b_arr = (
        df["is_home_b"].to_numpy(dtype=np.float64)
        if "is_home_b" in df.columns
        else np.zeros(n, dtype=np.float64)
    )
    rank_a_list = (
        df["rank_a"].to_numpy(dtype=np.float64).tolist()
        if "rank_a" in df.columns
        else [float("nan")] * n
    )
    rank_b_list = (
        df["rank_b"].to_numpy(dtype=np.float64).tolist()
        if "rank_b" in df.columns
        else [float("nan")] * n
    )
    assoc_a_list = (
        df["association_a"].astype("object").tolist()
        if "association_a" in df.columns
        else [None] * n
    )
    assoc_b_list = (
        df["association_b"].astype("object").tolist()
        if "association_b" in df.columns
        else [None] * n
    )

    # Vectorized Tier 2 skill features & static context features
    beta = float(state_res.params.beta)
    beta2 = beta * beta
    mu_diff_raw = state_res.mu_a_pre - state_res.mu_b_pre
    denom = np.sqrt(beta2 + state_res.sigma_a_pre**2 + state_res.sigma_b_pre**2)
    z_skill_arr = mu_diff_raw / denom
    mu_diff_arr = mu_diff_raw / beta

    both_ages = np.isfinite(age_a_arr) & np.isfinite(age_b_arr)
    age_diff_arr = np.where(both_ages, (age_a_arr - age_b_arr) / 10.0, 0.0)
    home_diff_arr = home_a_arr - home_b_arr

    # Sequential pre-match dynamic features: EMA point share, shrunk H2H, 7d fatigue, rest
    ema_ps: dict[int, float] = {}
    last_day: dict[int, int] = {}
    fatigue_win: dict[int, deque[tuple[int, float]]] = {}
    fatigue_sum: dict[int, float] = {}
    h2h_wins: dict[tuple[int, int], list[int]] = {}  # (low_id, high_id) -> [low_wins, high_wins]
    n_matches_cnt: dict[int, int] = {}
    latest_age: dict[int, float] = {}
    latest_rank: dict[int, float] = {}
    latest_assoc: dict[int, str] = {}

    ps_diff_list = [0.0] * n
    h2h_diff_list = [0.0] * n
    fatigue_diff_list = [0.0] * n
    rest_diff_list = [0.0] * n

    log1p = math.log1p
    default_rest_log = log1p(365.0)
    one_minus_decay = 1.0 - float(ema_decay)
    decay = float(ema_decay)
    kappa = float(kappa_h2h)
    age_a_list = age_a_arr.tolist()
    age_b_list = age_b_arr.tolist()

    for i in range(n):
        pa = pa_list[i]
        pb = pb_list[i]
        day = day_list[i]

        # 1. Pre-match EMA point share
        ema_a = ema_ps.get(pa, 0.50)
        ema_b = ema_ps.get(pb, 0.50)
        ps_diff_list[i] = ema_a - ema_b

        # 2. Pre-match Empirical-Bayes shrunk H2H (strictly orientation-symmetric)
        if pa < pb:
            pair_key = (pa, pb)
            rec = h2h_wins.get(pair_key)
            if rec is not None:
                wa, wb = rec[0], rec[1]
                h2h_diff_list[i] = (wa - wb) / (wa + wb + kappa)
        else:
            pair_key = (pb, pa)
            rec = h2h_wins.get(pair_key)
            if rec is not None:
                wa, wb = rec[1], rec[0]
                h2h_diff_list[i] = (wa - wb) / (wa + wb + kappa)

        # 3. Pre-match 7-day cumulative points fatigue
        qa = fatigue_win.get(pa)
        if qa is not None:
            sa = fatigue_sum[pa]
            while qa and (day - qa[0][0]) > 7:
                _, old_pts = qa.popleft()
                sa -= old_pts
            if sa < 0.0:
                sa = 0.0
            fatigue_sum[pa] = sa
        else:
            sa = 0.0

        qb = fatigue_win.get(pb)
        if qb is not None:
            sb = fatigue_sum[pb]
            while qb and (day - qb[0][0]) > 7:
                _, old_pts = qb.popleft()
                sb -= old_pts
            if sb < 0.0:
                sb = 0.0
            fatigue_sum[pb] = sb
        else:
            sb = 0.0
        fatigue_diff_list[i] = log1p(sa) - log1p(sb)

        # 4. Pre-match log rest days (symmetric debutant default = log1p(365))
        la = last_day.get(pa)
        if la is None:
            ra_log = default_rest_log
        else:
            dt_a = day - la
            if dt_a < 0:
                dt_a = 0
            elif dt_a > 365:
                dt_a = 365
            ra_log = log1p(dt_a)

        lb = last_day.get(pb)
        if lb is None:
            rb_log = default_rest_log
        else:
            dt_b = day - lb
            if dt_b < 0:
                dt_b = 0
            elif dt_b > 365:
                dt_b = 365
            rb_log = log1p(dt_b)
        rest_diff_list[i] = ra_log - rb_log

        # --- POST-MATCH STATE UPDATES (strictly AFTER computing match i features) ---
        ps_a = ps_a_list[i]
        ema_ps[pa] = decay * ema_a + one_minus_decay * ps_a
        ema_ps[pb] = decay * ema_b + one_minus_decay * (1.0 - ps_a)

        y_i = y_list[i]
        rec = h2h_wins.get(pair_key)
        if rec is None:
            rec = [0, 0]
            h2h_wins[pair_key] = rec
        if pa < pb:
            if y_i == 1:
                rec[0] += 1
            else:
                rec[1] += 1
        else:
            if y_i == 1:
                rec[1] += 1
            else:
                rec[0] += 1

        pts_i = tot_pts_list[i]
        if qa is None:
            qa = deque()
            fatigue_win[pa] = qa
            fatigue_sum[pa] = 0.0
        qa.append((day, pts_i))
        fatigue_sum[pa] += pts_i

        if qb is None:
            qb = deque()
            fatigue_win[pb] = qb
            fatigue_sum[pb] = 0.0
        qb.append((day, pts_i))
        fatigue_sum[pb] += pts_i

        last_day[pa] = day
        last_day[pb] = day
        n_matches_cnt[pa] = n_matches_cnt.get(pa, 0) + 1
        n_matches_cnt[pb] = n_matches_cnt.get(pb, 0) + 1

        aa = age_a_list[i]
        if not math.isnan(aa):
            latest_age[pa] = aa
        ab = age_b_list[i]
        if not math.isnan(ab):
            latest_age[pb] = ab

        rka = rank_a_list[i]
        if not math.isnan(rka):
            latest_rank[pa] = rka
        rkb = rank_b_list[i]
        if not math.isnan(rkb):
            latest_rank[pb] = rkb

        asa = assoc_a_list[i]
        if isinstance(asa, str) and asa:
            latest_assoc[pa] = asa
        asb = assoc_b_list[i]
        if isinstance(asb, str) and asb:
            latest_assoc[pb] = asb

    x_mat = np.column_stack(
        [
            z_skill_arr,
            mu_diff_arr,
            np.asarray(ps_diff_list, dtype=np.float64),
            np.asarray(h2h_diff_list, dtype=np.float64),
            np.asarray(fatigue_diff_list, dtype=np.float64),
            np.asarray(rest_diff_list, dtype=np.float64),
            age_diff_arr,
            home_diff_arr,
        ]
    )

    all_pids = set(ema_ps.keys())
    player_contexts: dict[int, PlayerContextState] = {}
    for pid in all_pids:
        q = fatigue_win.get(pid)
        player_contexts[pid] = PlayerContextState(
            player_id=pid,
            ema_point_share=ema_ps[pid],
            last_match_ordinal=last_day.get(pid),
            recent_matches_7d=tuple(q) if q is not None else (),
            age_years=latest_age.get(pid),
            association=latest_assoc.get(pid),
            latest_rank=latest_rank.get(pid),
            n_matches=n_matches_cnt.get(pid, 0),
        )

    h2h_frozen = {k: (v[0], v[1]) for k, v in h2h_wins.items()}
    return FeatureExtractionResult(
        x=x_mat,
        feature_names=FEATURE_NAMES,
        ema_decay=float(ema_decay),
        kappa_h2h=float(kappa_h2h),
        player_contexts=player_contexts,
        h2h_records=h2h_frozen,
    )


def markov_nll_and_grad(
    w: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    l2_reg: float = 1e-3,
    scoring: tuple[int, int] = SCORING_3X21,
) -> tuple[float, NDArray[np.float64]]:
    """Exact L2-regularized match NLL and analytical gradient through the Markov chain.

    Uses the algebraic cancellation of M(p) = g^2(3 - 2g) and 1 - M(p) = (1-g)^2(1 + 2g)
    plus g(1 - p) == 1 - g(p) to avoid float64 saturation or division by M*(1 - M).
    """
    target, cap = scoring
    n_samples = float(x.shape[0])
    eta = x @ w
    # p = sigmoid(eta), q = sigmoid(-eta) computed stably
    p = expit(eta)
    q = expit(-eta)

    g = np.clip(game_win_prob_vec(p, target=target, cap=cap), 1e-15, 1.0)
    one_minus_g = np.clip(game_win_prob_vec(q, target=target, cap=cap), 1e-15, 1.0)
    dg_dp = d_game_win_prob_dp_vec(p, target=target, cap=cap)

    # Exact log M(p) and log(1 - M(p)) without 1 - M cancellation
    log_m = 2.0 * np.log(g) + np.log(np.maximum(3.0 - 2.0 * g, 1e-15))
    log_1_m = 2.0 * np.log(one_minus_g) + np.log(np.maximum(1.0 + 2.0 * g, 1e-15))

    nll_vec = -(y * log_m + (1.0 - y) * log_1_m)
    loss = float(np.mean(nll_vec) + 0.5 * l2_reg * float(np.dot(w, w)))

    # Exact cancelled derivative d(nll_i)/d(eta_i):
    #   y=1: -6 * (1 - g) * g'(p) / (g * (3 - 2g)) * p * q
    #   y=0: +6 * g * g'(p) / ((1 - g) * (1 + 2g)) * p * q
    d_nll_dg = np.where(
        y > 0.5,
        -6.0 * one_minus_g / np.maximum(g * (3.0 - 2.0 * g), 1e-15),
        6.0 * g / np.maximum(one_minus_g * (1.0 + 2.0 * g), 1e-15),
    )
    d_nll_d_eta = d_nll_dg * dg_dp * (p * q)
    grad = (x.T @ d_nll_d_eta) / n_samples + l2_reg * w
    return loss, np.asarray(grad, dtype=np.float64)


@dataclass(frozen=True)
class MarkovMetaModel:
    """Tier 3 — Zero-intercept antisymmetric rally-logit model coupled to BWF Markov DP."""

    weights_raw: NDArray[np.float64]
    weights_standardized: NDArray[np.float64]
    feature_scales: NDArray[np.float64]
    feature_names: tuple[str, ...]
    l2_reg: float
    kappa_h2h: float
    ema_decay: float
    temperature: float = 1.0
    state_space_params: StateSpaceParams = field(default_factory=StateSpaceParams)

    @classmethod
    def fit(
        cls,
        x_train: NDArray[np.float64],
        y_train: ArrayLike,
        *,
        l2_reg: float = 1e-3,
        kappa_h2h: float = 4.0,
        ema_decay: float = DEFAULT_EMA_DECAY,
        state_space_params: StateSpaceParams | None = None,
        scoring: tuple[int, int] = SCORING_3X21,
    ) -> MarkovMetaModel:
        """Fit zero-intercept Markov-coupled meta-model strictly on training rows."""
        ss_params = state_space_params if state_space_params is not None else StateSpaceParams()
        y_arr = np.asarray(y_train, dtype=np.float64).ravel()
        # Scale-only normalization (NO mean subtraction -> exact antisymmetry preserved!)
        scales = np.std(x_train, axis=0)
        scales = np.where(scales > 1e-9, scales, 1.0)
        x_scaled = x_train / scales

        w0 = np.zeros(x_train.shape[1], dtype=np.float64)
        # Sensible warm start on z_skill for fast L-BFGS-B convergence
        w0[0] = 0.25

        res = minimize(
            lambda w_vec: markov_nll_and_grad(
                w_vec, x_scaled, y_arr, l2_reg=l2_reg, scoring=scoring
            ),
            w0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(-4.0, 4.0)] * x_train.shape[1],
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 250},
        )
        if not res.success and res.fun > 0.693:
            raise RuntimeError(f"Tier 3 Markov-coupled optimization failed: {res.message}")

        w_std = np.asarray(res.x, dtype=np.float64)
        w_raw = w_std / scales
        return cls(
            weights_raw=w_raw,
            weights_standardized=w_std,
            feature_scales=scales,
            feature_names=FEATURE_NAMES,
            l2_reg=float(l2_reg),
            kappa_h2h=float(kappa_h2h),
            ema_decay=float(ema_decay),
            temperature=1.0,
            state_space_params=ss_params,
        )

    def with_temperature(self, temperature: float) -> MarkovMetaModel:
        """Return a copy of the model with an updated antisymmetric calibration temperature."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        return MarkovMetaModel(
            weights_raw=self.weights_raw.copy(),
            weights_standardized=self.weights_standardized.copy(),
            feature_scales=self.feature_scales.copy(),
            feature_names=self.feature_names,
            l2_reg=self.l2_reg,
            kappa_h2h=self.kappa_h2h,
            ema_decay=self.ema_decay,
            temperature=float(temperature),
            state_space_params=self.state_space_params,
        )

    def calibrate_temperature(
        self,
        x_val: NDArray[np.float64],
        y_val: ArrayLike,
        *,
        scoring: tuple[int, int] = SCORING_3X21,
    ) -> MarkovMetaModel:
        """Fit a single antisymmetric temperature T_cal > 0 strictly on 2024 validation."""
        y_arr = np.asarray(y_val, dtype=np.float64).ravel()
        raw_eta = x_val @ self.weights_raw
        target, cap = scoring

        def val_loss(temp: float) -> float:
            p_r = expit(raw_eta / temp)
            p_m = match_win_prob_vec(p_r, target=target, cap=cap)
            return log_loss_binary(y_arr, p_m)

        opt = minimize_scalar(val_loss, bounds=(0.35, 3.0), method="bounded")
        return self.with_temperature(float(opt.x))

    def predict_rally_logit(
        self,
        x: NDArray[np.float64],
        *,
        use_temperature: bool = True,
    ) -> NDArray[np.float64]:
        """Compute antisymmetric per-rally logit eta = (X @ w) / T_cal."""
        eta = x @ self.weights_raw
        if use_temperature:
            eta = eta / self.temperature
        return np.asarray(eta, dtype=np.float64)

    def predict_rally_proba(
        self,
        x: NDArray[np.float64],
        *,
        use_temperature: bool = True,
    ) -> NDArray[np.float64]:
        """Predict per-rally win probability p_rally = sigmoid(eta)."""
        return np.asarray(expit(self.predict_rally_logit(x, use_temperature=use_temperature)))

    def predict_match_proba(
        self,
        x: NDArray[np.float64],
        *,
        scoring: tuple[int, int] = SCORING_3X21,
        use_temperature: bool = True,
    ) -> NDArray[np.float64]:
        """Predict best-of-3 match win probability through exact Markov DP."""
        p_rally = self.predict_rally_proba(x, use_temperature=use_temperature)
        return match_win_prob_vec(p_rally, target=scoring[0], cap=scoring[1])

    def build_pair_features(
        self,
        state_a: PlayerState,
        state_b: PlayerState,
        ctx_a: PlayerContextState | None = None,
        ctx_b: PlayerContextState | None = None,
        context: MatchupContext | None = None,
    ) -> tuple[NDArray[np.float64], float, float]:
        """Construct the 8-element antisymmetric feature vector and drifted sigmas for (A, B)."""
        mc = context if context is not None else MatchupContext()
        ca = ctx_a if ctx_a is not None else PlayerContextState(player_id=state_a.player_id)
        cb = ctx_b if ctx_b is not None else PlayerContextState(player_id=state_b.player_id)

        params = self.state_space_params
        sig_a = apply_inactivity_drift(
            state_a.sigma, state_a.last_match_ordinal, mc.match_ordinal_day, params
        )
        sig_b = apply_inactivity_drift(
            state_b.sigma, state_b.last_match_ordinal, mc.match_ordinal_day, params
        )
        beta = float(params.beta)
        denom = math.sqrt(beta * beta + sig_a * sig_a + sig_b * sig_b)
        mu_diff_raw = state_a.mu - state_b.mu
        z_skill = mu_diff_raw / denom
        mu_diff = mu_diff_raw / beta

        ps_diff = ca.ema_point_share - cb.ema_point_share
        h2h_diff = (mc.h2h_wins_a - mc.h2h_wins_b) / (
            mc.h2h_wins_a + mc.h2h_wins_b + self.kappa_h2h
        )

        # Fatigue in last 7 days
        if mc.fatigue_points_7d_a is not None:
            pts_a = max(0.0, float(mc.fatigue_points_7d_a))
        elif mc.match_ordinal_day is not None:
            pts_a = sum(
                pts for d, pts in ca.recent_matches_7d if 0 <= (mc.match_ordinal_day - d) <= 7
            )
        else:
            pts_a = 0.0

        if mc.fatigue_points_7d_b is not None:
            pts_b = max(0.0, float(mc.fatigue_points_7d_b))
        elif mc.match_ordinal_day is not None:
            pts_b = sum(
                pts for d, pts in cb.recent_matches_7d if 0 <= (mc.match_ordinal_day - d) <= 7
            )
        else:
            pts_b = 0.0
        fatigue_diff = math.log1p(pts_a) - math.log1p(pts_b)

        # Rest days
        default_rest = math.log1p(365.0)
        if mc.match_ordinal_day is None or state_a.last_match_ordinal is None:
            ra_log = default_rest
        else:
            ra_log = math.log1p(min(365, max(0, mc.match_ordinal_day - state_a.last_match_ordinal)))
        if mc.match_ordinal_day is None or state_b.last_match_ordinal is None:
            rb_log = default_rest
        else:
            rb_log = math.log1p(min(365, max(0, mc.match_ordinal_day - state_b.last_match_ordinal)))
        rest_diff = ra_log - rb_log

        age_a = mc.age_a if mc.age_a is not None else ca.age_years
        age_b = mc.age_b if mc.age_b is not None else cb.age_years
        if (
            age_a is not None
            and age_b is not None
            and math.isfinite(age_a)
            and math.isfinite(age_b)
        ):
            age_diff = (age_a - age_b) / 10.0
        else:
            age_diff = 0.0

        home_diff = float(mc.is_home_a) - float(mc.is_home_b)

        vec = np.array(
            [z_skill, mu_diff, ps_diff, h2h_diff, fatigue_diff, rest_diff, age_diff, home_diff],
            dtype=np.float64,
        )
        return vec, sig_a, sig_b

    def predict_matchup(
        self,
        state_a: PlayerState,
        state_b: PlayerState,
        *,
        ctx_a: PlayerContextState | None = None,
        ctx_b: PlayerContextState | None = None,
        context: MatchupContext | None = None,
        scoring: tuple[int, int] = SCORING_3X21,
    ) -> MatchupPrediction:
        """Predict head-to-head outcome, 90% credible band, set splits, and cold-start tag."""
        vec, sig_a, sig_b = self.build_pair_features(
            state_a, state_b, ctx_a=ctx_a, ctx_b=ctx_b, context=context
        )
        eta = float(np.dot(vec, self.weights_raw) / self.temperature)
        p_rally = float(expit(eta))
        dist = match_outcome_probs(p_rally, target=scoring[0], cap=scoring[1])

        # Propagate latent skill uncertainty sqrt(sig_a^2 + sig_b^2) through rally logit -> Markov
        beta = float(self.state_space_params.beta)
        denom = math.sqrt(beta * beta + sig_a * sig_a + sig_b * sig_b)
        sigma_delta = math.sqrt(sig_a * sig_a + sig_b * sig_b)
        d_eta_d_theta = (
            float(self.weights_raw[0]) / denom + float(self.weights_raw[1]) / beta
        ) / self.temperature
        half_width = _Z_90_CI * abs(d_eta_d_theta) * sigma_delta

        p_win_ci_low = match_win_prob(float(expit(eta - half_width)), scoring[0], scoring[1])
        p_win_ci_high = match_win_prob(float(expit(eta + half_width)), scoring[0], scoring[1])

        a_est = state_a.n_matches >= 5
        b_est = state_b.n_matches >= 5
        if a_est and b_est:
            cold_tag = "established"
        elif not a_est and not b_est:
            cold_tag = "full_cold_start"
        else:
            cold_tag = "partial_cold_start"

        feat_dict = {name: float(val) for name, val in zip(self.feature_names, vec, strict=True)}
        return MatchupPrediction(
            p_win=dist.p_win,
            p_rally=p_rally,
            p_win_ci_low=p_win_ci_low,
            p_win_ci_high=p_win_ci_high,
            distribution=dist,
            cold_start_tag=cold_tag,
            scoring=scoring,
            feature_vector=feat_dict,
        )

    def weights_summary(self) -> dict[str, dict[str, float]]:
        """Return both raw and standardized feature weights for interpretability."""
        return {
            name: {
                "weight_raw": float(w_raw),
                "weight_standardized": float(w_std),
                "feature_scale": float(scale),
            }
            for name, w_raw, w_std, scale in zip(
                self.feature_names,
                self.weights_raw,
                self.weights_standardized,
                self.feature_scales,
                strict=True,
            )
        }


def tune_markov_meta_model(
    train_df: pd.DataFrame,
    train_state_res: StateSpaceResult,
    *,
    l2_grid: tuple[float, ...] = DEFAULT_L2_GRID,
    kappa_grid: tuple[float, ...] = DEFAULT_KAPPA_H2H_GRID,
    ema_decay: float = DEFAULT_EMA_DECAY,
    warmup_start_year: int = DEFAULT_WARMUP_START_YEAR,
    internal_val_years: tuple[int, int] = INTERNAL_VAL_YEARS,
) -> tuple[MarkovMetaModel, list[dict[str, float]]]:
    """Tune (kappa_h2h, l2_reg) strictly on 2022-2023 internal val Log-Loss, then refit on train."""
    years = pd.to_datetime(train_df["start_date"]).dt.year
    fit_mask = ((years >= warmup_start_year) & (years < min(internal_val_years))).to_numpy()
    val_mask = years.isin(internal_val_years).to_numpy()
    full_fit_mask = (years >= warmup_start_year).to_numpy()

    if not np.any(fit_mask) or not np.any(val_mask):
        raise ValueError("train_df lacks rows for Tier 3 internal validation tuning.")

    y_all = train_df["y"].to_numpy(dtype=np.float64)
    tuning_log: list[dict[str, float]] = []
    best_kappa = kappa_grid[0]
    best_l2 = l2_grid[0]
    best_ll = float("inf")

    for kappa in kappa_grid:
        feat_res = extract_prematch_features(
            train_df, train_state_res, ema_decay=ema_decay, kappa_h2h=kappa
        )
        x_fit = feat_res.x[fit_mask]
        y_fit = y_all[fit_mask]
        x_val = feat_res.x[val_mask]
        y_val = y_all[val_mask]

        for l2_val in l2_grid:
            cand = MarkovMetaModel.fit(
                x_fit,
                y_fit,
                l2_reg=l2_val,
                kappa_h2h=kappa,
                ema_decay=ema_decay,
                state_space_params=train_state_res.params,
            )
            p_val = cand.predict_match_proba(x_val, scoring=SCORING_3X21, use_temperature=False)
            ll = log_loss_binary(y_val, p_val)
            tuning_log.append(
                {
                    "kappa_h2h": float(kappa),
                    "l2_reg": float(l2_val),
                    "internal_val_log_loss": ll,
                }
            )
            if ll < best_ll:
                best_ll = ll
                best_kappa = kappa
                best_l2 = l2_val

    # Refit strictly on post-warmup train split (2008-2023) with frozen best hyperparameters
    best_feat_res = extract_prematch_features(
        train_df, train_state_res, ema_decay=ema_decay, kappa_h2h=best_kappa
    )
    final_model = MarkovMetaModel.fit(
        best_feat_res.x[full_fit_mask],
        y_all[full_fit_mask],
        l2_reg=best_l2,
        kappa_h2h=best_kappa,
        ema_decay=ema_decay,
        state_space_params=train_state_res.params,
    )
    return final_model, tuning_log


@dataclass
class TrainedModelBundle:
    """Persisted end-to-end model bundle with pre-WC2025 and end-of-2025 snapshots."""

    tier0_model: BwfRankBaseline
    external_elo_cal_scale_2024: float
    tier1_base_k: float
    tier1_use_tier_weights: bool
    tier1_final_ratings: dict[int, float]
    tier2_params: StateSpaceParams
    tier3_model_raw: MarkovMetaModel
    tier3_model_calibrated: MarkovMetaModel
    pre_wc2025_cutoff: str
    pre_wc2025_states: dict[int, PlayerState]
    pre_wc2025_contexts: dict[int, PlayerContextState]
    pre_wc2025_h2h: dict[tuple[int, int], tuple[int, int]]
    latest_2025_states: dict[int, PlayerState]
    latest_2025_contexts: dict[int, PlayerContextState]
    latest_2025_h2h: dict[tuple[int, int], tuple[int, int]]
    player_directory: dict[int, dict[str, Any]]
    key_trajectories: dict[str, list[dict[str, Any]]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> TrainedModelBundle:
        with path.open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected TrainedModelBundle in {path}, got {type(obj)!r}")
        return obj


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _evaluate_all_slices(df: pd.DataFrame, p_pred: NDArray[np.float64]) -> dict[str, Any]:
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


def _build_player_directory(
    players_df: pd.DataFrame,
    latest_contexts: dict[int, PlayerContextState],
) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    directory: dict[int, dict[str, Any]] = {}
    name_lookup: dict[int, str] = {}
    for row in players_df.itertuples(index=False):
        pid = int(row.player_id)
        name = str(row.name) if pd.notna(row.name) else f"Player {pid}"
        name_lookup[pid] = name
        ctx = latest_contexts.get(pid)
        directory[pid] = {
            "player_id": pid,
            "name": name,
            "association": str(row.association) if pd.notna(row.association) else None,
            "birthday": (
                pd.Timestamp(row.birthday).strftime("%Y-%m-%d")
                if pd.notna(row.birthday)
                else None
            ),
            "handed": str(row.handed) if pd.notna(row.handed) else None,
            "latest_rank": ctx.latest_rank if ctx is not None else None,
            "n_matches": ctx.n_matches if ctx is not None else 0,
        }
    return directory, name_lookup


def run_training_pipeline(
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> tuple[TrainedModelBundle, dict[str, Any]]:
    """Run full chronological Tier 0-3 training, ablation, 2024 calibration, and persistence."""
    df = pd.read_parquet(processed_dir / "ms_matches.parquet")
    players_df = pd.read_parquet(processed_dir / "players.parquet")

    train_mask = (df["split"] == "train").to_numpy()
    val_mask = (df["split"] == "val").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()
    elite_mask = df["is_elite"].to_numpy(dtype=bool)

    train_df = df.loc[train_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)
    y_all = df["y"].to_numpy(dtype=np.float64)

    # ---- Tier 0: BWF Rank Logistic ----
    tier0_model, _ = tune_bwf_rank_baseline(train_df)
    p_tier0 = tier0_model.predict_proba(df["rank_a"], df["rank_b"])

    # ---- External Sun & Zhang Elo ----
    p_ext_std = predict_external_elo_standard(df["ext_elo_a"], df["ext_elo_b"], scale=ELO_SCALE)
    cal_scale_2024 = fit_external_elo_scale(val_df["ext_elo_a"], val_df["ext_elo_b"], val_df["y"])
    p_ext_cal = predict_external_elo_standard(
        df["ext_elo_a"], df["ext_elo_b"], scale=cal_scale_2024
    )

    # ---- Tier 1: Sequential Elo ----
    best_k, best_tier_w, _ = tune_sequential_elo(train_df)
    tier1_res = run_sequential_elo(df, base_k=best_k, use_tier_weights=best_tier_w)

    # ---- Tier 2: Bayesian State-Space + Component Ablation ----
    tier2_params, ablation_tuned = tune_state_space_and_ablation(train_df)

    # Resolve tracked player IDs for historical trajectories
    tracked_pids: set[int] = set()
    name_to_pid: dict[str, int] = {}
    for row in players_df.itertuples(index=False):
        if pd.notna(row.name) and str(row.name) in KEY_TRAJECTORY_PLAYERS:
            pid = int(row.player_id)
            tracked_pids.add(pid)
            name_to_pid[str(row.name)] = pid

    tier2_full_res = run_state_space(df, tier2_params, track_player_ids=tracked_pids)
    tier2_train_res = run_state_space(train_df, tier2_params)

    # Evaluate every Tier 2 ablation variant cleanly across 2024/2025
    ablation_report: dict[str, Any] = {}
    for variant_name, cfg in ablation_tuned.items():
        var_params: StateSpaceParams = cfg["params"]
        var_res = (
            tier2_full_res
            if variant_name == "d_full_tier2"
            else run_state_space(df, var_params)
        )
        ablation_report[variant_name] = {
            "params": var_params.to_dict(),
            "internal_val_2022_2023_log_loss": float(cfg["internal_val_log_loss"]),
            "metrics": _evaluate_all_slices(df, var_res.p_pred),
        }

    # ---- Tier 3: Pre-Match Context + Exact Markov-Coupled Meta-Model ----
    tier3_raw, tier3_tuning_log = tune_markov_meta_model(train_df, tier2_train_res)
    full_feat_res = extract_prematch_features(
        df,
        tier2_full_res,
        ema_decay=tier3_raw.ema_decay,
        kappa_h2h=tier3_raw.kappa_h2h,
    )
    p_tier3_raw = tier3_raw.predict_match_proba(
        full_feat_res.x, scoring=SCORING_3X21, use_temperature=False
    )

    # 2024 Antisymmetric Temperature Calibration
    tier3_cal = tier3_raw.calibrate_temperature(
        full_feat_res.x[val_mask], y_all[val_mask], scoring=SCORING_3X21
    )
    p_tier3_cal = tier3_cal.predict_match_proba(
        full_feat_res.x, scoring=SCORING_3X21, use_temperature=True
    )

    # ---- Zero-Leakage Pre-WC2025 Snapshot (as of 2025-08-24) ----
    cutoff_ts = pd.Timestamp(PRE_WC2025_CUTOFF_DATE)
    pre_wc_mask = (pd.to_datetime(df["match_date"]) <= cutoff_ts) & (
        pd.to_datetime(df["start_date"]) <= cutoff_ts
    )
    pre_wc_df = df.loc[pre_wc_mask].reset_index(drop=True)
    pre_wc_state_res = run_state_space(pre_wc_df, tier2_params)
    pre_wc_feat_res = extract_prematch_features(
        pre_wc_df,
        pre_wc_state_res,
        ema_decay=tier3_cal.ema_decay,
        kappa_h2h=tier3_cal.kappa_h2h,
    )

    # Build player directory & named trajectories
    player_directory, pid_to_name = _build_player_directory(
        players_df, full_feat_res.player_contexts
    )
    key_trajectories: dict[str, list[dict[str, Any]]] = {}
    for pid, traj in tier2_full_res.trajectories.items():
        key_trajectories[pid_to_name.get(pid, str(pid))] = traj

    bundle = TrainedModelBundle(
        tier0_model=tier0_model,
        external_elo_cal_scale_2024=cal_scale_2024,
        tier1_base_k=tier1_res.base_k,
        tier1_use_tier_weights=tier1_res.use_tier_weights,
        tier1_final_ratings=tier1_res.final_ratings,
        tier2_params=tier2_params,
        tier3_model_raw=tier3_raw,
        tier3_model_calibrated=tier3_cal,
        pre_wc2025_cutoff=PRE_WC2025_CUTOFF_DATE,
        pre_wc2025_states=pre_wc_state_res.final_states,
        pre_wc2025_contexts=pre_wc_feat_res.player_contexts,
        pre_wc2025_h2h=pre_wc_feat_res.h2h_records,
        latest_2025_states=tier2_full_res.final_states,
        latest_2025_contexts=full_feat_res.player_contexts,
        latest_2025_h2h=full_feat_res.h2h_records,
        player_directory=player_directory,
        key_trajectories=key_trajectories,
    )

    bundle_path = models_dir / "bwf_ms_model_bundle.pkl"
    bundle.save(bundle_path)

    # Calibration curves on 2025 test (All MS & Elite MS) for Phase 5 viz
    cal_curves_2025 = {
        "test_2025_all": {
            "tier0_bwf_rank": calibration_bins(y_all[test_mask], p_tier0[test_mask], n_bins=15),
            "external_sun_zhang_elo": calibration_bins(
                y_all[test_mask], p_ext_std[test_mask], n_bins=15
            ),
            "tier1_sequential_elo": calibration_bins(
                y_all[test_mask], tier1_res.p_pred[test_mask], n_bins=15
            ),
            "tier2_state_space": calibration_bins(
                y_all[test_mask], tier2_full_res.p_pred[test_mask], n_bins=15
            ),
            "tier3_markov_calibrated": calibration_bins(
                y_all[test_mask], p_tier3_cal[test_mask], n_bins=15
            ),
        },
        "test_2025_elite": {
            "tier0_bwf_rank": calibration_bins(
                y_all[test_mask & elite_mask], p_tier0[test_mask & elite_mask], n_bins=10
            ),
            "external_sun_zhang_elo": calibration_bins(
                y_all[test_mask & elite_mask], p_ext_std[test_mask & elite_mask], n_bins=10
            ),
            "tier1_sequential_elo": calibration_bins(
                y_all[test_mask & elite_mask], tier1_res.p_pred[test_mask & elite_mask], n_bins=10
            ),
            "tier2_state_space": calibration_bins(
                y_all[test_mask & elite_mask],
                tier2_full_res.p_pred[test_mask & elite_mask],
                n_bins=10,
            ),
            "tier3_markov_calibrated": calibration_bins(
                y_all[test_mask & elite_mask], p_tier3_cal[test_mask & elite_mask], n_bins=10
            ),
        },
    }

    comparison: dict[str, Any] = _sanitize_json(
        {
            "protocol": {
                "train_split": "2006-2023 (internal tuning on 2022-2023)",
                "tier3_fit_window": f"{DEFAULT_WARMUP_START_YEAR}-2023",
                "val_calibration_split": "2024",
                "test_holdout_split": "2025",
                "pre_wc2025_snapshot_cutoff": PRE_WC2025_CUTOFF_DATE,
                "wc_2025_tournament_id": WC_2025_TOURNAMENT_ID,
            },
            "models": {
                "tier0_bwf_rank": {
                    "hyperparameters": asdict(tier0_model),
                    "metrics": _evaluate_all_slices(df, p_tier0),
                },
                "external_sun_zhang_elo_standard": {
                    "hyperparameters": {"scale": ELO_SCALE},
                    "metrics": _evaluate_all_slices(df, p_ext_std),
                },
                "external_sun_zhang_elo_calibrated_2024": {
                    "hyperparameters": {"calibrated_scale_2024": cal_scale_2024},
                    "metrics": _evaluate_all_slices(df, p_ext_cal),
                },
                "tier1_sequential_elo": {
                    "hyperparameters": {
                        "base_k": tier1_res.base_k,
                        "use_tier_weights": tier1_res.use_tier_weights,
                    },
                    "metrics": _evaluate_all_slices(df, tier1_res.p_pred),
                },
                "tier2_bayesian_state_space": {
                    "hyperparameters": tier2_params.to_dict(),
                    "metrics": _evaluate_all_slices(df, tier2_full_res.p_pred),
                },
                "tier3_markov_meta_raw": {
                    "hyperparameters": {
                        "l2_reg": tier3_raw.l2_reg,
                        "kappa_h2h": tier3_raw.kappa_h2h,
                        "ema_decay": tier3_raw.ema_decay,
                        "temperature": tier3_raw.temperature,
                    },
                    "metrics": _evaluate_all_slices(df, p_tier3_raw),
                },
                "tier3_markov_meta_calibrated": {
                    "hyperparameters": {
                        "l2_reg": tier3_cal.l2_reg,
                        "kappa_h2h": tier3_cal.kappa_h2h,
                        "ema_decay": tier3_cal.ema_decay,
                        "temperature_2024": tier3_cal.temperature,
                    },
                    "metrics": _evaluate_all_slices(df, p_tier3_cal),
                },
            },
            "tier2_component_ablation": ablation_report,
            "tier3_feature_weights": tier3_cal.weights_summary(),
            "tier3_internal_val_tuning": tier3_tuning_log,
            "calibration_bins_2025": cal_curves_2025,
        }
    )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = metrics_dir / "model_comparison_2025.json"
    comparison_path.write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    bundle_meta = _sanitize_json(
        {
            "bundle_file": str(bundle_path.name),
            "pre_wc2025_cutoff": PRE_WC2025_CUTOFF_DATE,
            "n_players_pre_wc2025": len(bundle.pre_wc2025_states),
            "n_players_latest_2025": len(bundle.latest_2025_states),
            "tier2_params": tier2_params.to_dict(),
            "tier3_temperature_2024": tier3_cal.temperature,
            "tier3_feature_weights": tier3_cal.weights_summary(),
            "tracked_trajectory_players": sorted(bundle.key_trajectories.keys()),
        }
    )
    meta_path = models_dir / "bundle_metadata.json"
    meta_path.write_text(
        json.dumps(bundle_meta, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return bundle, comparison
