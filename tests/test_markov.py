"""Unit tests for the Exact Absorbing Markov Chain BWF scoring engine."""

from __future__ import annotations

import numpy as np
import pytest

from bwf_world_champ.config import SCORING_3X15, SCORING_3X21
from bwf_world_champ.models.markov import (
    d_match_win_prob_dp,
    d_match_win_prob_dp_vec,
    expected_game_rallies,
    expected_game_rallies_vec,
    game_win_prob,
    game_win_prob_vec,
    invert_match_win_prob,
    match_outcome_probs,
    match_win_prob,
    match_win_prob_vec,
)


def _simulate_naive_mc(
    p: float,
    target: int,
    cap: int,
    *,
    n_matches: int = 20_000,
    seed: int = 2025,
) -> tuple[float, float, float, float]:
    """Simulate best-of-3 BWF matches rally-by-rally using naive Monte Carlo."""
    rng = np.random.default_rng(seed)
    wins = 0
    wins_2_0 = 0
    three_sets = 0
    total_rallies = 0

    for _ in range(n_matches):
        sets_a = 0
        sets_b = 0
        rallies_match = 0
        while sets_a < 2 and sets_b < 2:
            a = 0
            b = 0
            while True:
                if rng.random() < p:
                    a += 1
                else:
                    b += 1
                rallies_match += 1
                if (a >= target and a - b >= 2) or a == cap:
                    sets_a += 1
                    break
                if (b >= target and b - a >= 2) or b == cap:
                    sets_b += 1
                    break
        if sets_a == 2:
            wins += 1
            if sets_b == 0:
                wins_2_0 += 1
        if sets_a + sets_b == 3:
            three_sets += 1
        total_rallies += rallies_match

    return (
        wins / n_matches,
        wins_2_0 / n_matches,
        three_sets / n_matches,
        total_rallies / n_matches,
    )


@pytest.mark.parametrize("scoring", [SCORING_3X21, SCORING_3X15])
def test_boundary_conditions(scoring: tuple[int, int]) -> None:
    target, cap = scoring
    assert game_win_prob(0.0, target=target, cap=cap) == pytest.approx(0.0, abs=1e-15)
    assert game_win_prob(0.5, target=target, cap=cap) == pytest.approx(0.5, abs=1e-15)
    assert game_win_prob(1.0, target=target, cap=cap) == pytest.approx(1.0, abs=1e-15)

    assert match_win_prob(0.0, target=target, cap=cap) == pytest.approx(0.0, abs=1e-15)
    assert match_win_prob(0.5, target=target, cap=cap) == pytest.approx(0.5, abs=1e-15)
    assert match_win_prob(1.0, target=target, cap=cap) == pytest.approx(1.0, abs=1e-15)

    assert expected_game_rallies(0.0, target=target, cap=cap) == pytest.approx(float(target))
    assert expected_game_rallies(1.0, target=target, cap=cap) == pytest.approx(float(target))


@pytest.mark.parametrize("scoring", [SCORING_3X21, SCORING_3X15])
def test_exact_symmetry_and_distribution_sum(scoring: tuple[int, int]) -> None:
    target, cap = scoring
    for p in (0.0, 0.15, 0.35, 0.48, 0.5, 0.55, 0.72, 0.9, 1.0):
        dist_p = match_outcome_probs(p, target=target, cap=cap)
        dist_q = match_outcome_probs(1.0 - p, target=target, cap=cap)

        total_prob = dist_p.p_2_0 + dist_p.p_2_1 + dist_p.p_1_2 + dist_p.p_0_2
        assert total_prob == pytest.approx(1.0, abs=1e-14)
        assert dist_p.p_win + dist_q.p_win == pytest.approx(1.0, abs=1e-13)
        assert dist_p.p_game + dist_q.p_game == pytest.approx(1.0, abs=1e-13)
        assert dist_p.p_2_0 == pytest.approx(dist_q.p_0_2, abs=1e-13)
        assert dist_p.p_2_1 == pytest.approx(dist_q.p_1_2, abs=1e-13)
        assert dist_p.p_three_sets == pytest.approx(dist_q.p_three_sets, abs=1e-13)
        assert dist_p.expected_rallies == pytest.approx(dist_q.expected_rallies, abs=1e-12)


@pytest.mark.parametrize("scoring", [SCORING_3X21, SCORING_3X15])
def test_strict_monotonicity(scoring: tuple[int, int]) -> None:
    target, cap = scoring
    # Interior region where M(p) does not saturate float64 at 1.0
    grid = np.linspace(0.20, 0.80, 49)
    g_vals = game_win_prob_vec(grid, target=target, cap=cap)
    m_vals = match_win_prob_vec(grid, target=target, cap=cap)
    assert np.all(np.diff(g_vals) > 0.0)
    assert np.all(np.diff(m_vals) > 0.0)

    # Full lower tail [0.02, 0.50] (no float64 saturation near 0)
    tail = np.linspace(0.02, 0.50, 49)
    assert np.all(np.diff(match_win_prob_vec(tail, target=target, cap=cap)) > 0.0)


@pytest.mark.parametrize("scoring", [SCORING_3X21, SCORING_3X15])
def test_vectorized_matches_scalar_backward_dp(scoring: tuple[int, int]) -> None:
    target, cap = scoring
    grid = np.array([0.0, 0.05, 0.25, 0.45, 0.5, 0.55, 0.75, 0.95, 1.0])
    g_vec = game_win_prob_vec(grid, target=target, cap=cap)
    m_vec = match_win_prob_vec(grid, target=target, cap=cap)
    dm_vec = d_match_win_prob_dp_vec(grid, target=target, cap=cap)
    r_vec = expected_game_rallies_vec(grid, target=target, cap=cap)

    for i, p in enumerate(grid):
        assert g_vec[i] == pytest.approx(game_win_prob(float(p), target, cap), abs=1e-13)
        assert m_vec[i] == pytest.approx(match_win_prob(float(p), target, cap), abs=1e-13)
        assert dm_vec[i] == pytest.approx(d_match_win_prob_dp(float(p), target, cap), abs=1e-11)
        assert r_vec[i] == pytest.approx(expected_game_rallies(float(p), target, cap), abs=1e-11)


@pytest.mark.parametrize("scoring", [SCORING_3X21, SCORING_3X15])
def test_exact_dp_derivative_vs_central_finite_difference(scoring: tuple[int, int]) -> None:
    target, cap = scoring
    eps = 1e-6
    test_points = np.array([0.2, 0.35, 0.48, 0.5, 0.53, 0.65, 0.8])
    vec_derivs = d_match_win_prob_dp_vec(test_points, target=target, cap=cap)

    for idx, p in enumerate(test_points):
        exact_dp = d_match_win_prob_dp(float(p), target=target, cap=cap)
        fd = (
            match_win_prob(float(p) + eps, target=target, cap=cap)
            - match_win_prob(float(p) - eps, target=target, cap=cap)
        ) / (2.0 * eps)
        assert abs(exact_dp - fd) < 1e-8
        assert abs(float(vec_derivs[idx]) - fd) < 1e-8


@pytest.mark.parametrize("scoring", [SCORING_3X21, SCORING_3X15])
def test_invert_match_win_prob_round_trip(scoring: tuple[int, int]) -> None:
    target, cap = scoring
    for p_match in (0.0, 1e-4, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0 - 1e-4, 1.0):
        p_rally = invert_match_win_prob(p_match, target=target, cap=cap)
        reconstructed = match_win_prob(p_rally, target=target, cap=cap)
        assert abs(reconstructed - p_match) < 1e-10


def test_3x15_upset_amplification_theorem() -> None:
    """For any favorite p in (0.5, 1.0), 3x15 compresses win probability vs 3x21."""
    # Direct comparison where float64 has not saturated to 1.0
    favorites = np.linspace(0.505, 0.80, 50)
    m_21 = match_win_prob_vec(favorites, *SCORING_3X21)
    m_15 = match_win_prob_vec(favorites, *SCORING_3X15)
    assert np.all(m_15 < m_21)

    # Exact upset probability M(1 - p) holds across the entire (0.5, 0.98] range
    wide_favorites = np.linspace(0.505, 0.98, 60)
    upset_21 = match_win_prob_vec(1.0 - wide_favorites, *SCORING_3X21)
    upset_15 = match_win_prob_vec(1.0 - wide_favorites, *SCORING_3X15)
    assert np.all(upset_15 > upset_21)

    # Also verify expected rallies strictly decrease under 3x15
    for p in (0.5, 0.55, 0.65):
        d21 = match_outcome_probs(p, *SCORING_3X21)
        d15 = match_outcome_probs(p, *SCORING_3X15)
        assert d15.expected_rallies < d21.expected_rallies


@pytest.mark.parametrize(
    ("scoring", "p_rally"),
    [
        (SCORING_3X21, 0.54),
        (SCORING_3X15, 0.56),
    ],
)
def test_naive_monte_carlo_agreement_within_3_sigma(
    scoring: tuple[int, int],
    p_rally: float,
) -> None:
    target, cap = scoring
    n_matches = 15_000
    exact = match_outcome_probs(p_rally, target=target, cap=cap)
    mc_win, mc_2_0, mc_three, mc_rallies = _simulate_naive_mc(
        p_rally, target, cap, n_matches=n_matches, seed=12345 + target
    )

    sigma_win = float(np.sqrt(exact.p_win * (1.0 - exact.p_win) / n_matches))
    sigma_2_0 = float(np.sqrt(exact.p_2_0 * (1.0 - exact.p_2_0) / n_matches))
    sigma_three = float(np.sqrt(exact.p_three_sets * (1.0 - exact.p_three_sets) / n_matches))

    assert abs(mc_win - exact.p_win) < 3.0 * sigma_win
    assert abs(mc_2_0 - exact.p_2_0) < 3.0 * sigma_2_0
    assert abs(mc_three - exact.p_three_sets) < 3.0 * sigma_three
    # Expected rallies agreement within 0.5 rallies (~0.5% relative error at N=15,000)
    assert abs(mc_rallies - exact.expected_rallies) < 0.5
