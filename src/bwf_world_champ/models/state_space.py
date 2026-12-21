"""Tier 2 — Bayesian State-Space (Probit/Laplace EKF + Inactivity Drift + MOV) Rating Engine."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize

from bwf_world_champ.config import (
    INTERNAL_VAL_YEARS,
    SCORING_3X21,
    get_tier_group,
    get_tier_weight,
)
from bwf_world_champ.evaluation.metrics import log_loss_binary
from bwf_world_champ.models.markov import match_win_prob_vec

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_ORDINAL_NS_PER_DAY: int = 86_400_000_000_000

# Centered baseline debut offsets by harmonized tier group (scaled by tier_prior_scale).
TIER_DEBUT_OFFSETS: dict[str, float] = {
    "majors": 1.20,
    "tour_finals": 1.40,
    "top_tier": 0.90,
    "upper_tier": 0.60,
    "mid_tier": 0.30,
    "lower_tier": 0.00,
    "circuit": -0.40,
}


def norm_cdf_scalar(z: float) -> float:
    """Fast scalar standard normal CDF Phi(z) using math.erf (exact antisymmetry)."""
    return 0.5 * (1.0 + math.erf(z * _INV_SQRT2))


def norm_pdf_scalar(z: float) -> float:
    """Fast scalar standard normal PDF phi(z)."""
    return _INV_SQRT2PI * math.exp(-0.5 * z * z)


@dataclass(frozen=True)
class PlayerState:
    """Per-player Gaussian latent skill state."""

    player_id: int
    mu: float
    sigma: float
    last_match_ordinal: int | None
    n_matches: int


@dataclass(frozen=True)
class StateSpaceParams:
    """Hyperparameters for the Tier 2 Bayesian State-Space rating engine."""

    beta: float = 1.0
    sigma_max: float = 0.85
    sigma_min: float = 0.18
    tau_drift: float = 0.015  # std-dev drift per sqrt(day); variance adds tau_drift^2 * dt
    alpha_mov: float = 0.25
    tier_prior_scale: float = 0.60
    tier_weight_gamma: float = 0.50
    mov_markov_map: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StateSpaceResult:
    """Outputs from a chronological Tier 2 Bayesian State-Space pass."""

    params: StateSpaceParams
    p_pred: NDArray[np.float64]
    mu_a_pre: NDArray[np.float64]
    mu_b_pre: NDArray[np.float64]
    sigma_a_pre: NDArray[np.float64]
    sigma_b_pre: NDArray[np.float64]
    n_matches_a_pre: NDArray[np.int64]
    n_matches_b_pre: NDArray[np.int64]
    final_states: dict[int, PlayerState]
    trajectories: dict[int, list[dict[str, Any]]]

    def get_player_state(
        self,
        player_id: int,
        *,
        ranking_level: str | None = None,
    ) -> PlayerState:
        """Return a player's state, or a tier-aware cold-start prior if unseen."""
        existing = self.final_states.get(int(player_id))
        if existing is not None:
            return existing
        return cold_start_player_state(
            player_id=int(player_id),
            params=self.params,
            ranking_level=ranking_level,
        )

    def predict_pair(
        self,
        player_a_id: int,
        player_b_id: int,
        *,
        match_ordinal_day: int | None = None,
        ranking_level: str | None = None,
    ) -> float:
        """Predict P(player_a beats player_b) using exact Probit integral with optional drift."""
        state_a = self.get_player_state(player_a_id, ranking_level=ranking_level)
        state_b = self.get_player_state(player_b_id, ranking_level=ranking_level)
        return predict_pair_from_states(
            state_a,
            state_b,
            self.params,
            match_ordinal_day=match_ordinal_day,
        )


def debut_prior_mu(ranking_level: str | None, params: StateSpaceParams) -> float:
    """Return tournament-tier debut prior mean for an unseen player."""
    group = get_tier_group(ranking_level)
    return params.tier_prior_scale * TIER_DEBUT_OFFSETS[group]


def cold_start_player_state(
    player_id: int,
    params: StateSpaceParams,
    *,
    ranking_level: str | None = None,
) -> PlayerState:
    """Create a cold-start PlayerState initialized with tier debut prior and sigma_max."""
    return PlayerState(
        player_id=int(player_id),
        mu=debut_prior_mu(ranking_level, params),
        sigma=float(params.sigma_max),
        last_match_ordinal=None,
        n_matches=0,
    )


def apply_inactivity_drift(
    sigma: float,
    last_match_ordinal: int | None,
    current_ordinal: int | None,
    params: StateSpaceParams,
) -> float:
    """Inflate player standard deviation for elapsed inactive days, capped at sigma_max."""
    if last_match_ordinal is None or current_ordinal is None:
        return float(min(params.sigma_max, max(params.sigma_min, sigma)))
    dt = max(0, int(current_ordinal) - int(last_match_ordinal))
    var_pre = min(
        params.sigma_max * params.sigma_max,
        sigma * sigma + (params.tau_drift * params.tau_drift) * float(dt),
    )
    return math.sqrt(var_pre)


def predict_pair_from_states(
    state_a: PlayerState,
    state_b: PlayerState,
    params: StateSpaceParams,
    *,
    match_ordinal_day: int | None = None,
) -> float:
    """Compute exact uncertainty-aware Probit win probability P(A > B) from two PlayerStates."""
    sig_a = apply_inactivity_drift(
        state_a.sigma, state_a.last_match_ordinal, match_ordinal_day, params
    )
    sig_b = apply_inactivity_drift(
        state_b.sigma, state_b.last_match_ordinal, match_ordinal_day, params
    )
    denom = math.sqrt(params.beta * params.beta + sig_a * sig_a + sig_b * sig_b)
    z = (state_a.mu - state_b.mu) / denom
    return norm_cdf_scalar(z)


@dataclass(frozen=True)
class _PreparedArrays:
    """Pre-extracted NumPy arrays for ultra-fast (<0.3s) sequential state-space passes."""

    n: int
    unique_ids: NDArray[np.int64]
    idx_a: NDArray[np.int64]
    idx_b: NDArray[np.int64]
    y: NDArray[np.float64]
    point_share_a: NDArray[np.float64]
    point_share_markov_a: NDArray[np.float64]
    day_ordinals: NDArray[np.int64]
    tier_offsets: NDArray[np.float64]
    tier_weights: NDArray[np.float64]
    date_strings: list[str] | None


def _date_series_to_ordinals(dates: pd.Series) -> NDArray[np.int64]:
    """Convert datetime Series to integer days since Unix epoch (1970-01-01)."""
    dt = pd.to_datetime(dates)
    # Use datetime64[D] -> int64 so pandas datetime unit (us vs ns) never causes scaling bugs
    return np.asarray(dt.to_numpy(dtype="datetime64[D]"), dtype=np.int64)


def _prepare_arrays(df: pd.DataFrame, *, include_date_strings: bool = False) -> _PreparedArrays:
    n = len(df)
    if n == 0:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return _PreparedArrays(
            n=0,
            unique_ids=empty_i,
            idx_a=empty_i,
            idx_b=empty_i,
            y=empty_f,
            point_share_a=empty_f,
            point_share_markov_a=empty_f,
            day_ordinals=empty_i,
            tier_offsets=empty_f,
            tier_weights=empty_f,
            date_strings=[] if include_date_strings else None,
        )

    player_a_ids = df["player_a_id"].to_numpy(dtype=np.int64)
    player_b_ids = df["player_b_id"].to_numpy(dtype=np.int64)
    unique_ids = np.unique(np.concatenate([player_a_ids, player_b_ids]))
    idx_a = np.searchsorted(unique_ids, player_a_ids).astype(np.int64)
    idx_b = np.searchsorted(unique_ids, player_b_ids).astype(np.int64)

    y = df["y"].to_numpy(dtype=np.float64)
    if "point_share_a" in df.columns:
        ps_a = np.clip(df["point_share_a"].to_numpy(dtype=np.float64), 0.01, 0.99)
    else:
        ps_a = np.where(y > 0.5, 0.55, 0.45)

    ps_markov = np.clip(match_win_prob_vec(ps_a, *SCORING_3X21), 1e-4, 1.0 - 1e-4)

    if "match_date" in df.columns:
        day_ordinals = _date_series_to_ordinals(df["match_date"])
        date_strings = (
            pd.to_datetime(df["match_date"]).dt.strftime("%Y-%m-%d").tolist()
            if include_date_strings
            else None
        )
    else:
        day_ordinals = _date_series_to_ordinals(df["start_date"])
        date_strings = (
            pd.to_datetime(df["start_date"]).dt.strftime("%Y-%m-%d").tolist()
            if include_date_strings
            else None
        )

    if "ranking_level" in df.columns:
        levels = df["ranking_level"].tolist()
        tier_offsets = np.array(
            [TIER_DEBUT_OFFSETS[get_tier_group(lvl)] for lvl in levels],
            dtype=np.float64,
        )
        tier_weights = np.array(
            [get_tier_weight(lvl) for lvl in levels],
            dtype=np.float64,
        )
    else:
        tier_offsets = np.zeros(n, dtype=np.float64)
        tier_weights = np.ones(n, dtype=np.float64)

    return _PreparedArrays(
        n=n,
        unique_ids=unique_ids,
        idx_a=idx_a,
        idx_b=idx_b,
        y=y,
        point_share_a=ps_a,
        point_share_markov_a=ps_markov,
        day_ordinals=day_ordinals,
        tier_offsets=tier_offsets,
        tier_weights=tier_weights,
        date_strings=date_strings,
    )


def _run_prepared(
    prep: _PreparedArrays,
    params: StateSpaceParams,
    *,
    track_player_ids: set[int] | None = None,
    return_full: bool = True,
) -> StateSpaceResult:
    n = prep.n
    n_players = prep.unique_ids.size

    beta2 = params.beta * params.beta
    sigma_max = float(params.sigma_max)
    sigma_max2 = sigma_max * sigma_max
    sigma_min2 = float(params.sigma_min) * float(params.sigma_min)
    tau_drift2 = float(params.tau_drift) * float(params.tau_drift)
    alpha_mov = float(params.alpha_mov)
    one_minus_alpha = 1.0 - alpha_mov
    tier_prior_scale = float(params.tier_prior_scale)
    gamma_tier = float(params.tier_weight_gamma)

    mu = [0.0] * n_players
    var = [sigma_max2] * n_players
    seen = [False] * n_players
    last_day = [0] * n_players
    n_matches = [0] * n_players

    p_pred_list = [0.5] * n
    mu_a_pre_list = [0.0] * n if return_full else []
    mu_b_pre_list = [0.0] * n if return_full else []
    sigma_a_pre_list = [0.0] * n if return_full else []
    sigma_b_pre_list = [0.0] * n if return_full else []
    na_pre_list = [0] * n if return_full else []
    nb_pre_list = [0] * n if return_full else []

    # Precompute effective per-match tier weights w(tier_group)^gamma_tier
    if gamma_tier == 0.0:
        w_eff_list = [1.0] * n
    else:
        w_eff_list = np.power(prep.tier_weights, gamma_tier).tolist()

    mov_target_list = (
        prep.point_share_markov_a.tolist() if params.mov_markov_map else prep.point_share_a.tolist()
    )

    # Convert arrays to Python lists for zero-boxing CPython loop throughput (< 0.15s for 101k rows)
    idx_a_list = prep.idx_a.tolist()
    idx_b_list = prep.idx_b.tolist()
    y_list = prep.y.tolist()
    day_list = prep.day_ordinals.tolist()
    tier_off_list = prep.tier_offsets.tolist()

    erf = math.erf
    exp = math.exp
    sqrt = math.sqrt
    inv_sqrt2 = _INV_SQRT2
    inv_sqrt2pi = _INV_SQRT2PI

    # Optional trajectory recording for tracked players
    track_idx_to_pid: dict[int, int] = {}
    trajectories: dict[int, list[dict[str, Any]]] = {}
    if track_player_ids:
        for pid in track_player_ids:
            pos = int(np.searchsorted(prep.unique_ids, pid))
            if pos < n_players and int(prep.unique_ids[pos]) == pid:
                track_idx_to_pid[pos] = pid
                trajectories[pid] = []

    date_strings = prep.date_strings

    for i in range(n):
        ia = idx_a_list[i]
        ib = idx_b_list[i]
        day = day_list[i]

        # Lazy initialization with tier-specific debut prior & full initial variance
        if not seen[ia]:
            seen[ia] = True
            ma = tier_prior_scale * tier_off_list[i]
            mu[ia] = ma
            var[ia] = sigma_max2
            va_pre = sigma_max2
        else:
            ma = mu[ia]
            va_pre = var[ia]
            dt_a = day - last_day[ia]
            if dt_a > 0 and tau_drift2 > 0.0:
                va_pre = va_pre + tau_drift2 * dt_a
                if va_pre > sigma_max2:
                    va_pre = sigma_max2

        if not seen[ib]:
            seen[ib] = True
            mb = tier_prior_scale * tier_off_list[i]
            mu[ib] = mb
            var[ib] = sigma_max2
            vb_pre = sigma_max2
        else:
            mb = mu[ib]
            vb_pre = var[ib]
            dt_b = day - last_day[ib]
            if dt_b > 0 and tau_drift2 > 0.0:
                vb_pre = vb_pre + tau_drift2 * dt_b
                if vb_pre > sigma_max2:
                    vb_pre = sigma_max2

        # Pre-match Probit win probability
        denom2 = beta2 + va_pre + vb_pre
        denom = sqrt(denom2)
        z = (ma - mb) / denom
        p_i = 0.5 * (1.0 + erf(z * inv_sqrt2))
        p_pred_list[i] = p_i

        if return_full:
            mu_a_pre_list[i] = ma
            mu_b_pre_list[i] = mb
            sigma_a_pre_list[i] = sqrt(va_pre)
            sigma_b_pre_list[i] = sqrt(vb_pre)
            na_pre_list[i] = n_matches[ia]
            nb_pre_list[i] = n_matches[ib]

        # Closed-form Gaussian Laplace / EKF update with MOV + tier weighting
        y_i = y_list[i]
        if alpha_mov > 0.0:
            y_obs = one_minus_alpha * y_i + alpha_mov * mov_target_list[i]
            if y_obs < 1e-4:
                y_obs = 1e-4
            elif y_obs > 1.0 - 1e-4:
                y_obs = 1.0 - 1e-4
        else:
            y_obs = y_i

        phi = inv_sqrt2pi * exp(-0.5 * z * z)
        p_var = p_i * (1.0 - p_i)
        if p_var < 1e-6:
            p_var = 1e-6

        w_t = w_eff_list[i]
        score_ratio = phi / p_var
        if score_ratio > 8.0:
            score_ratio = 8.0
        common_mean = w_t * score_ratio * (y_obs - p_i) / denom
        info_prec = w_t * (phi * phi) / (denom2 * p_var)

        ma_post = ma + va_pre * common_mean
        mb_post = mb - vb_pre * common_mean

        va_post = va_pre / (1.0 + va_pre * info_prec)
        if va_post < sigma_min2:
            va_post = sigma_min2
        vb_post = vb_pre / (1.0 + vb_pre * info_prec)
        if vb_post < sigma_min2:
            vb_post = sigma_min2

        mu[ia] = ma_post
        mu[ib] = mb_post
        var[ia] = va_post
        var[ib] = vb_post
        last_day[ia] = day
        last_day[ib] = day
        n_matches[ia] += 1
        n_matches[ib] += 1

        if track_idx_to_pid:
            if ia in track_idx_to_pid:
                pid_a = track_idx_to_pid[ia]
                trajectories[pid_a].append(
                    {
                        "date": date_strings[i] if date_strings is not None else str(day),
                        "mu": ma_post,
                        "sigma": sqrt(va_post),
                        "n_matches": n_matches[ia],
                    }
                )
            if ib in track_idx_to_pid:
                pid_b = track_idx_to_pid[ib]
                trajectories[pid_b].append(
                    {
                        "date": date_strings[i] if date_strings is not None else str(day),
                        "mu": mb_post,
                        "sigma": sqrt(vb_post),
                        "n_matches": n_matches[ib],
                    }
                )

    p_pred = np.asarray(p_pred_list, dtype=np.float64)
    mu_a_pre = np.asarray(mu_a_pre_list, dtype=np.float64)
    mu_b_pre = np.asarray(mu_b_pre_list, dtype=np.float64)
    sigma_a_pre = np.asarray(sigma_a_pre_list, dtype=np.float64)
    sigma_b_pre = np.asarray(sigma_b_pre_list, dtype=np.float64)
    na_pre = np.asarray(na_pre_list, dtype=np.int64)
    nb_pre = np.asarray(nb_pre_list, dtype=np.int64)

    final_states: dict[int, PlayerState] = {}
    if return_full:
        unique_list = prep.unique_ids.tolist()
        for idx in range(n_players):
            pid = unique_list[idx]
            final_states[pid] = PlayerState(
                player_id=pid,
                mu=mu[idx],
                sigma=sqrt(var[idx]),
                last_match_ordinal=last_day[idx] if seen[idx] else None,
                n_matches=n_matches[idx],
            )

    return StateSpaceResult(
        params=params,
        p_pred=p_pred,
        mu_a_pre=mu_a_pre,
        mu_b_pre=mu_b_pre,
        sigma_a_pre=sigma_a_pre,
        sigma_b_pre=sigma_b_pre,
        n_matches_a_pre=na_pre,
        n_matches_b_pre=nb_pre,
        final_states=final_states,
        trajectories=trajectories,
    )


def run_state_space(
    df: pd.DataFrame,
    params: StateSpaceParams | None = None,
    *,
    cutoff_date: str | pd.Timestamp | None = None,
    track_player_ids: set[int] | None = None,
) -> StateSpaceResult:
    """Run a strict chronological Tier 2 Bayesian State-Space pass over ``df``.

    If ``cutoff_date`` is provided, only matches with ``match_date <= cutoff_date``
    (and ``start_date <= cutoff_date``) are processed so the resulting ``final_states``
    snapshot has zero post-cutoff leakage (e.g., ``cutoff_date="2025-08-24"`` prior to
    the 2025 Paris World Championships).
    """
    effective_params = params if params is not None else StateSpaceParams()
    if cutoff_date is not None:
        cutoff_ts = pd.Timestamp(cutoff_date)
        date_col = "match_date" if "match_date" in df.columns else "start_date"
        mask = pd.to_datetime(df[date_col]) <= cutoff_ts
        if "start_date" in df.columns and date_col != "start_date":
            mask = mask & (pd.to_datetime(df["start_date"]) <= cutoff_ts)
        work_df = df.loc[mask].reset_index(drop=True)
    else:
        work_df = df

    prep = _prepare_arrays(work_df, include_date_strings=bool(track_player_ids))
    return _run_prepared(
        prep,
        effective_params,
        track_player_ids=track_player_ids,
        return_full=True,
    )


def _optimize_params_on_internal_val(
    prep_train: _PreparedArrays,
    val_mask: NDArray[np.bool_],
    *,
    enable_drift: bool = True,
    enable_tier_prior: bool = True,
    enable_mov: bool = True,
    enable_tier_weight: bool = True,
    mov_markov_map: bool = True,
) -> tuple[StateSpaceParams, float]:
    """Tune active Tier 2 hyperparameters strictly on 2022-2023 internal val Log-Loss."""
    y_val = prep_train.y[val_mask]

    # Beta is fixed at 1.0 for scale identifiability (all variances scale in units of beta).
    def unpack(theta: NDArray[np.float64]) -> StateSpaceParams:
        idx = 0
        sigma_max = float(theta[idx])
        idx += 1
        sigma_min = float(theta[idx])
        idx += 1
        tau_drift = float(theta[idx]) if enable_drift else 0.0
        if enable_drift:
            idx += 1
        tier_prior_scale = float(theta[idx]) if enable_tier_prior else 0.0
        if enable_tier_prior:
            idx += 1
        alpha_mov = float(theta[idx]) if enable_mov else 0.0
        if enable_mov:
            idx += 1
        gamma_tier = float(theta[idx]) if enable_tier_weight else 0.0
        return StateSpaceParams(
            beta=1.0,
            sigma_max=sigma_max,
            sigma_min=min(sigma_min, sigma_max * 0.95),
            tau_drift=tau_drift,
            alpha_mov=alpha_mov,
            tier_prior_scale=tier_prior_scale,
            tier_weight_gamma=gamma_tier,
            mov_markov_map=mov_markov_map,
        )

    x0_list: list[float] = [0.90, 0.18]
    bounds: list[tuple[float, float]] = [(0.35, 2.50), (0.04, 0.60)]
    if enable_drift:
        x0_list.append(0.015)
        bounds.append((0.0, 0.08))
    if enable_tier_prior:
        x0_list.append(0.60)
        bounds.append((0.0, 2.00))
    if enable_mov:
        x0_list.append(0.25)
        bounds.append((0.0, 0.65))
    if enable_tier_weight:
        x0_list.append(0.50)
        bounds.append((-0.5, 2.0))

    def objective(theta: NDArray[np.float64]) -> float:
        for val, (lo, hi) in zip(theta, bounds, strict=True):
            if val < lo or val > hi:
                return 10.0
        cand = unpack(theta)
        if cand.sigma_min >= cand.sigma_max * 0.95:
            return 10.0
        res = _run_prepared(prep_train, cand, return_full=False)
        return log_loss_binary(y_val, res.p_pred[val_mask])

    # Quick coarse grid over key starting points to avoid poor local minima
    best_x = np.array(x0_list, dtype=np.float64)
    best_loss = objective(best_x)
    for smax in (0.65, 1.00, 1.40):
        for smin in (0.10, 0.22):
            probe = best_x.copy()
            probe[0] = smax
            probe[1] = smin
            loss = objective(probe)
            if loss < best_loss:
                best_loss = loss
                best_x = probe

    res_opt = minimize(
        objective,
        best_x,
        method="Powell",
        bounds=bounds,
        options={"xtol": 5e-3, "ftol": 1e-4, "maxiter": 60},
    )
    final_params = unpack(np.asarray(res_opt.x, dtype=np.float64))
    final_loss = float(res_opt.fun)
    return final_params, final_loss


def tune_state_space_and_ablation(
    train_df: pd.DataFrame,
    *,
    internal_val_years: tuple[int, int] = INTERNAL_VAL_YEARS,
) -> tuple[StateSpaceParams, dict[str, dict[str, Any]]]:
    """Tune Tier 2 full model + component ablation variants strictly on 2022-2023 Log-Loss.

    Ablation progression:
      (a) base_ekf: Probit/Laplace EKF only (no drift, no tier debut prior, no MOV)
      (b) plus_drift: + inactivity variance drift
      (c) plus_tier_prior: + tournament-tier debut priors & tier weighting
      (d) full_tier2: + point-margin MOV (Markov-mapped rally share)
    """
    years = pd.to_datetime(train_df["start_date"]).dt.year
    val_mask = years.isin(internal_val_years).to_numpy(dtype=np.bool_)
    if not np.any(val_mask):
        raise ValueError("train_df contains no rows in internal_val_years.")

    prep_train = _prepare_arrays(train_df, include_date_strings=False)

    specs: list[tuple[str, dict[str, bool]]] = [
        (
            "a_base_ekf",
            {
                "enable_drift": False,
                "enable_tier_prior": False,
                "enable_mov": False,
                "enable_tier_weight": False,
            },
        ),
        (
            "b_plus_drift",
            {
                "enable_drift": True,
                "enable_tier_prior": False,
                "enable_mov": False,
                "enable_tier_weight": False,
            },
        ),
        (
            "c_plus_tier_prior",
            {
                "enable_drift": True,
                "enable_tier_prior": True,
                "enable_mov": False,
                "enable_tier_weight": True,
            },
        ),
        (
            "d_full_tier2",
            {
                "enable_drift": True,
                "enable_tier_prior": True,
                "enable_mov": True,
                "enable_tier_weight": True,
            },
        ),
    ]

    ablation_configs: dict[str, dict[str, Any]] = {}
    for name, flags in specs:
        fitted_params, val_ll = _optimize_params_on_internal_val(
            prep_train,
            val_mask,
            enable_drift=flags["enable_drift"],
            enable_tier_prior=flags["enable_tier_prior"],
            enable_mov=flags["enable_mov"],
            enable_tier_weight=flags["enable_tier_weight"],
            mov_markov_map=True,
        )
        ablation_configs[name] = {
            "params": fitted_params,
            "internal_val_log_loss": val_ll,
        }

    full_params: StateSpaceParams = ablation_configs["d_full_tier2"]["params"]
    return full_params, ablation_configs
