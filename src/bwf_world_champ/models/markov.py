"""Exact Absorbing Markov Chain for BWF rally-point scoring (3x21 cap 30 & 3x15 cap 21)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import gammaln

from bwf_world_champ.config import SCORING_3X21


@dataclass(frozen=True)
class MatchDistribution:
    """Exact best-of-3 match outcome distribution and expected rally count."""

    p_rally: float
    p_game: float
    p_win: float
    p_2_0: float
    p_2_1: float
    p_1_2: float
    p_0_2: float
    p_three_sets: float
    expected_game_rallies: float
    expected_rallies: float


def _validate_scoring(target: int, cap: int) -> None:
    if target < 2:
        raise ValueError(f"target must be >= 2, got {target}")
    if cap < target:
        raise ValueError(f"cap must be >= target ({target}), got {cap}")


def _validate_prob_scalar(p: float) -> float:
    val = float(p)
    if np.isnan(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"Rally win probability p must lie in [0, 1], got {p!r}")
    return val


def _is_win_state(a: int, b: int, target: int, cap: int) -> bool:
    return (a >= target and a - b >= 2) or (a == cap and b < cap)


def _is_loss_state(a: int, b: int, target: int, cap: int) -> bool:
    return (b >= target and b - a >= 2) or (b == cap and a < cap)


@lru_cache(maxsize=16)
def _absorbing_state_table(
    target: int, cap: int
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
]:
    """Compute exact path multiplicities to all absorbing states via forward DP on (a, b).

    Returns
    -------
    tuple
        ``(win_a, win_b, win_log_counts, all_a, all_b, all_log_counts)`` where each
        absorbing state ``(a, b)`` is reached with probability
        ``exp(log_count) * p**a * (1-p)**b``.
    """
    _validate_scoring(target, cap)
    # Exact Python big-int forward DP guarantees zero overflow for any (target, cap).
    counts: list[list[int]] = [[0] * (cap + 1) for _ in range(cap + 1)]
    counts[0][0] = 1

    win_a: list[int] = []
    win_b: list[int] = []
    win_log_c: list[float] = []

    all_a: list[int] = []
    all_b: list[int] = []
    all_log_c: list[float] = []

    for total in range(0, 2 * cap):
        a_min = max(0, total - cap)
        a_max = min(cap, total)
        for a in range(a_min, a_max + 1):
            b = total - a
            c = counts[a][b]
            if c == 0:
                continue
            if _is_win_state(a, b, target, cap):
                log_c = float(np.log(c)) if c < (1 << 53) else float(gammaln(1) + np.log(float(c)))
                win_a.append(a)
                win_b.append(b)
                win_log_c.append(log_c)
                all_a.append(a)
                all_b.append(b)
                all_log_c.append(log_c)
            elif _is_loss_state(a, b, target, cap):
                log_c = float(np.log(c)) if c < (1 << 53) else float(np.log(float(c)))
                all_a.append(a)
                all_b.append(b)
                all_log_c.append(log_c)
            else:
                if a + 1 <= cap:
                    counts[a + 1][b] += c
                if b + 1 <= cap:
                    counts[a][b + 1] += c

    return (
        np.asarray(win_a, dtype=np.int64),
        np.asarray(win_b, dtype=np.int64),
        np.asarray(win_log_c, dtype=np.float64),
        np.asarray(all_a, dtype=np.int64),
        np.asarray(all_b, dtype=np.int64),
        np.asarray(all_log_c, dtype=np.float64),
    )


def game_win_prob_and_grad_dp(
    p: float,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> tuple[float, float]:
    """Exact backward DP on the (a, b) score grid for both g(p) and dg(p)/dp."""
    _validate_scoring(target, cap)
    p_val = _validate_prob_scalar(p)
    q_val = 1.0 - p_val

    g = np.zeros((cap + 1, cap + 1), dtype=np.float64)
    dg = np.zeros((cap + 1, cap + 1), dtype=np.float64)

    for a in range(cap, -1, -1):
        for b in range(cap, -1, -1):
            if a == cap and b == cap:
                continue
            if _is_win_state(a, b, target, cap):
                g[a, b] = 1.0
                dg[a, b] = 0.0
            elif _is_loss_state(a, b, target, cap):
                g[a, b] = 0.0
                dg[a, b] = 0.0
            else:
                g_next_a = g[a + 1, b]
                g_next_b = g[a, b + 1]
                g[a, b] = p_val * g_next_a + q_val * g_next_b
                dg[a, b] = (g_next_a - g_next_b) + p_val * dg[a + 1, b] + q_val * dg[a, b + 1]

    return float(g[0, 0]), float(dg[0, 0])


def game_win_prob(
    p: float,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> float:
    """Return exact single-game win probability g(p; target, cap) via backward DP."""
    g_val, _ = game_win_prob_and_grad_dp(p, target=target, cap=cap)
    return g_val


def game_win_prob_vec(
    p: ArrayLike,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> NDArray[np.float64]:
    """Vectorized exact single-game win probability g(p; target, cap) over a 1D array."""
    p_arr = np.asarray(p, dtype=np.float64)
    if np.any(np.isnan(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("All elements of p must lie in [0, 1].")

    orig_shape = p_arr.shape
    flat = p_arr.ravel()
    win_a, win_b, win_log_c, _, _, _ = _absorbing_state_table(target, cap)

    out = np.zeros_like(flat, dtype=np.float64)
    out[flat == 1.0] = 1.0

    interior = (flat > 0.0) & (flat < 1.0)
    if np.any(interior):
        p_in = flat[interior][:, None]
        log_p = np.log(p_in)
        log_q = np.log1p(-p_in)
        log_terms = win_log_c[None, :] + win_a[None, :] * log_p + win_b[None, :] * log_q
        out[interior] = np.clip(np.sum(np.exp(log_terms), axis=1), 0.0, 1.0)

    return out.reshape(orig_shape)


def d_game_win_prob_dp_vec(
    p: ArrayLike,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> NDArray[np.float64]:
    """Vectorized exact derivative dg(p; target, cap)/dp with zero division by p or 1-p."""
    p_arr = np.asarray(p, dtype=np.float64)
    if np.any(np.isnan(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("All elements of p must lie in [0, 1].")

    orig_shape = p_arr.shape
    flat = p_arr.ravel()
    win_a, win_b, win_log_c, _, _, _ = _absorbing_state_table(target, cap)

    out = np.zeros_like(flat, dtype=np.float64)
    interior = (flat > 0.0) & (flat < 1.0)
    if np.any(interior):
        p_in = flat[interior][:, None]
        log_p = np.log(p_in)
        log_q = np.log1p(-p_in)

        # d/dp [c * p^a * q^b] = c * a * p^(a-1) * q^b - c * b * p^a * q^(b-1)
        pos_mask = win_a > 0
        neg_mask = win_b > 0

        pos_sum = np.zeros(p_in.shape[0], dtype=np.float64)
        if np.any(pos_mask):
            a_pos = win_a[pos_mask]
            b_pos = win_b[pos_mask]
            log_c_pos = win_log_c[pos_mask] + np.log(a_pos.astype(np.float64))
            pos_sum = np.sum(
                np.exp(log_c_pos[None, :] + (a_pos - 1)[None, :] * log_p + b_pos[None, :] * log_q),
                axis=1,
            )

        neg_sum = np.zeros(p_in.shape[0], dtype=np.float64)
        if np.any(neg_mask):
            a_neg = win_a[neg_mask]
            b_neg = win_b[neg_mask]
            log_c_neg = win_log_c[neg_mask] + np.log(b_neg.astype(np.float64))
            neg_sum = np.sum(
                np.exp(log_c_neg[None, :] + a_neg[None, :] * log_p + (b_neg - 1)[None, :] * log_q),
                axis=1,
            )

        out[interior] = np.maximum(0.0, pos_sum - neg_sum)

    return out.reshape(orig_shape)


def match_win_prob(
    p: float,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> float:
    """Exact best-of-3 match win probability M(p; target, cap) = g^2 * (3 - 2g)."""
    g = game_win_prob(p, target=target, cap=cap)
    return g * g * (3.0 - 2.0 * g)


def match_win_prob_vec(
    p: ArrayLike,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> NDArray[np.float64]:
    """Vectorized exact best-of-3 match win probability M(p; target, cap)."""
    g = game_win_prob_vec(p, target=target, cap=cap)
    return np.asarray(g * g * (3.0 - 2.0 * g), dtype=np.float64)


def d_match_win_prob_dp(
    p: float,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> float:
    """Exact analytical derivative dM(p; target, cap)/dp via exact DP differentiation."""
    g, dg = game_win_prob_and_grad_dp(p, target=target, cap=cap)
    return 6.0 * g * (1.0 - g) * dg


def d_match_win_prob_dp_vec(
    p: ArrayLike,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> NDArray[np.float64]:
    """Vectorized exact derivative dM(p; target, cap)/dp for L-BFGS-B optimization."""
    g = game_win_prob_vec(p, target=target, cap=cap)
    dg = d_game_win_prob_dp_vec(p, target=target, cap=cap)
    return np.asarray(6.0 * g * (1.0 - g) * dg, dtype=np.float64)


def expected_game_rallies(
    p: float,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> float:
    """Exact expected number of rallies in a single game via backward DP on (a, b)."""
    _validate_scoring(target, cap)
    p_val = _validate_prob_scalar(p)
    q_val = 1.0 - p_val

    exp_r = np.zeros((cap + 1, cap + 1), dtype=np.float64)
    for a in range(cap, -1, -1):
        for b in range(cap, -1, -1):
            if a == cap and b == cap:
                continue
            if _is_win_state(a, b, target, cap) or _is_loss_state(a, b, target, cap):
                exp_r[a, b] = 0.0
            else:
                exp_r[a, b] = 1.0 + p_val * exp_r[a + 1, b] + q_val * exp_r[a, b + 1]
    return float(exp_r[0, 0])


def expected_game_rallies_vec(
    p: ArrayLike,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> NDArray[np.float64]:
    """Vectorized exact expected rallies per game over a 1D array of rally probabilities."""
    p_arr = np.asarray(p, dtype=np.float64)
    if np.any(np.isnan(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("All elements of p must lie in [0, 1].")

    orig_shape = p_arr.shape
    flat = p_arr.ravel()
    _, _, _, all_a, all_b, all_log_c = _absorbing_state_table(target, cap)
    lengths = (all_a + all_b).astype(np.float64)

    out = np.full_like(flat, float(target), dtype=np.float64)
    interior = (flat > 0.0) & (flat < 1.0)
    if np.any(interior):
        p_in = flat[interior][:, None]
        log_p = np.log(p_in)
        log_q = np.log1p(-p_in)
        probs = np.exp(all_log_c[None, :] + all_a[None, :] * log_p + all_b[None, :] * log_q)
        out[interior] = np.sum(probs * lengths[None, :], axis=1)

    return out.reshape(orig_shape)


def match_outcome_probs(
    p: float,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> MatchDistribution:
    """Return full best-of-3 set-score distribution and expected rally counts."""
    p_val = _validate_prob_scalar(p)
    g = game_win_prob(p_val, target=target, cap=cap)
    exp_game = expected_game_rallies(p_val, target=target, cap=cap)

    p_2_0 = g * g
    p_2_1 = 2.0 * g * g * (1.0 - g)
    p_1_2 = 2.0 * g * (1.0 - g) * (1.0 - g)
    p_0_2 = (1.0 - g) * (1.0 - g)
    p_three_sets = 2.0 * g * (1.0 - g)
    p_win = p_2_0 + p_2_1
    expected_rallies = (2.0 + p_three_sets) * exp_game

    return MatchDistribution(
        p_rally=p_val,
        p_game=g,
        p_win=p_win,
        p_2_0=p_2_0,
        p_2_1=p_2_1,
        p_1_2=p_1_2,
        p_0_2=p_0_2,
        p_three_sets=p_three_sets,
        expected_game_rallies=exp_game,
        expected_rallies=expected_rallies,
    )


def invert_match_win_prob(
    p_match: float,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
    *,
    xtol: float = 1e-12,
    rtol: float = 1e-12,
) -> float:
    """Invert M(p; target, cap) = p_match on [0, 1] using Brent's method."""
    _validate_scoring(target, cap)
    val = float(p_match)
    if np.isnan(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"p_match must lie in [0, 1], got {p_match!r}")
    if val == 0.0:
        return 0.0
    if val == 1.0:
        return 1.0
    if val == 0.5:
        return 0.5

    def objective(p_candidate: float) -> float:
        return match_win_prob(p_candidate, target=target, cap=cap) - val

    root = brentq(objective, 0.0, 1.0, xtol=xtol, rtol=rtol)
    return float(root)
