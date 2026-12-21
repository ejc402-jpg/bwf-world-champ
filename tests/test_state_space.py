"""Unit tests for the Tier 2 Bayesian State-Space Rating Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bwf_world_champ.models.state_space import (
    PlayerState,
    StateSpaceParams,
    apply_inactivity_drift,
    cold_start_player_state,
    predict_pair_from_states,
    run_state_space,
)


def _sample_matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "start_date": pd.Timestamp("2023-01-10"),
                "match_date": pd.Timestamp("2023-01-11"),
                "tournament_id": 1,
                "ranking_level": "S1000",
                "player_a_id": 10,
                "player_b_id": 20,
                "y": 1,
                "point_share_a": 42.0 / 68.0,
            },
            {
                "start_date": pd.Timestamp("2023-02-10"),
                "match_date": pd.Timestamp("2023-02-12"),
                "tournament_id": 2,
                "ranking_level": "IC",
                "player_a_id": 20,
                "player_b_id": 30,
                "y": 0,
                "point_share_a": 35.0 / 77.0,
            },
            {
                "start_date": pd.Timestamp("2023-06-15"),
                "match_date": pd.Timestamp("2023-06-16"),
                "tournament_id": 3,
                "ranking_level": "WC",
                "player_a_id": 10,
                "player_b_id": 30,
                "y": 1,
                "point_share_a": 61.0 / 118.0,
            },
            {
                "start_date": pd.Timestamp("2023-09-20"),
                "match_date": pd.Timestamp("2023-09-21"),
                "tournament_id": 4,
                "ranking_level": "S750",
                "player_a_id": 10,
                "player_b_id": 20,
                "y": 0,
                "point_share_a": 30.0 / 72.0,
            },
        ]
    )


def test_exact_antisymmetry_under_ab_flip() -> None:
    df = _sample_matches()
    df_flip = df.copy()
    df_flip["player_a_id"] = df["player_b_id"]
    df_flip["player_b_id"] = df["player_a_id"]
    df_flip["y"] = 1 - df["y"]
    df_flip["point_share_a"] = 1.0 - df["point_share_a"]

    params = StateSpaceParams(
        beta=1.0,
        sigma_max=0.9,
        sigma_min=0.15,
        tau_drift=0.02,
        alpha_mov=0.30,
        tier_prior_scale=0.50,
        tier_weight_gamma=0.60,
    )
    res_orig = run_state_space(df, params)
    res_flip = run_state_space(df_flip, params)

    assert np.max(np.abs(res_orig.p_pred + res_flip.p_pred - 1.0)) < 1e-12
    for pid, st in res_orig.final_states.items():
        st_f = res_flip.final_states[pid]
        assert st.mu == pytest.approx(st_f.mu, abs=1e-12)
        assert st.sigma == pytest.approx(st_f.sigma, abs=1e-12)
        assert st.n_matches == st_f.n_matches

    # Pairwise prediction symmetry
    p_ab = res_orig.predict_pair(10, 20, match_ordinal_day=20_000)
    p_ba = res_orig.predict_pair(20, 10, match_ordinal_day=20_000)
    assert abs(p_ab + p_ba - 1.0) < 1e-12


def test_inactivity_variance_inflation_monotonicity() -> None:
    params = StateSpaceParams(sigma_max=1.0, sigma_min=0.15, tau_drift=0.03)
    s0 = apply_inactivity_drift(0.20, 1000, 1000, params)
    s30 = apply_inactivity_drift(0.20, 1000, 1030, params)
    s180 = apply_inactivity_drift(0.20, 1000, 1180, params)
    s5000 = apply_inactivity_drift(0.20, 1000, 6000, params)

    assert s0 == pytest.approx(0.20, abs=1e-12)
    assert s30 > s0
    assert s180 > s30
    assert s5000 == pytest.approx(params.sigma_max, abs=1e-12)


def test_bayesian_credit_assignment_rookie_moves_more_than_veteran() -> None:
    """When a high-sigma rookie plays a low-sigma veteran, |delta_mu_rookie| > |delta_mu_vet|."""
    # First build veteran history for player 100 across 12 matches against varied opponents
    rows: list[dict[str, object]] = []
    for i in range(12):
        rows.append(
            {
                "start_date": pd.Timestamp("2023-01-01") + pd.Timedelta(days=i * 7),
                "match_date": pd.Timestamp("2023-01-02") + pd.Timedelta(days=i * 7),
                "tournament_id": 100 + i,
                "ranking_level": "S500",
                "player_a_id": 100,
                "player_b_id": 200 + i,
                "y": i % 2,
                "point_share_a": 0.56 if i % 2 == 1 else 0.44,
            }
        )
    # Match 12: Veteran (100, low sigma) faces brand-new Rookie (999, sigma == sigma_max)
    rows.append(
        {
            "start_date": pd.Timestamp("2023-04-01"),
            "match_date": pd.Timestamp("2023-04-02"),
            "tournament_id": 999,
            "ranking_level": "S500",
            "player_a_id": 100,
            "player_b_id": 999,
            "y": 0,
            "point_share_a": 0.42,
        }
    )
    df = pd.DataFrame(rows)
    params = StateSpaceParams(
        sigma_max=1.0,
        sigma_min=0.15,
        tau_drift=0.005,
        alpha_mov=0.25,
        tier_prior_scale=0.0,
        tier_weight_gamma=0.0,
    )
    res = run_state_space(df, params)

    vet_pre_mu = float(res.mu_a_pre[-1])
    vet_pre_sig = float(res.sigma_a_pre[-1])
    rookie_pre_mu = float(res.mu_b_pre[-1])
    rookie_pre_sig = float(res.sigma_b_pre[-1])

    vet_post_mu = res.final_states[100].mu
    rookie_post_mu = res.final_states[999].mu

    assert rookie_pre_sig > vet_pre_sig
    delta_vet = abs(vet_post_mu - vet_pre_mu)
    delta_rookie = abs(rookie_post_mu - rookie_pre_mu)
    assert delta_rookie > delta_vet
    # Exact Bayesian ratio equals sigma_rookie^2 / sigma_vet^2
    assert (delta_rookie / delta_vet) == pytest.approx(
        (rookie_pre_sig**2) / (vet_pre_sig**2), rel=1e-9
    )


def test_mov_update_ordering_blowout_exceeds_narrow_win() -> None:
    """A 21-8 / 21-8 blowout shifts winner rating strictly more than a 21-19 / 19-21 / 21-19 win."""
    params = StateSpaceParams(alpha_mov=0.35, tier_prior_scale=0.0, tier_weight_gamma=0.0)

    blowout = pd.DataFrame(
        [
            {
                "start_date": pd.Timestamp("2024-01-10"),
                "match_date": pd.Timestamp("2024-01-10"),
                "tournament_id": 1,
                "ranking_level": "S1000",
                "player_a_id": 1,
                "player_b_id": 2,
                "y": 1,
                "point_share_a": 42.0 / 58.0,  # 21-8 / 21-8
            }
        ]
    )
    narrow = blowout.copy()
    narrow.loc[0, "point_share_a"] = 61.0 / 120.0  # 21-19 / 19-21 / 21-19

    res_blowout = run_state_space(blowout, params)
    res_narrow = run_state_space(narrow, params)
    assert res_blowout.final_states[1].mu > res_narrow.final_states[1].mu
    assert res_blowout.final_states[2].mu < res_narrow.final_states[2].mu


def test_zero_temporal_leakage_and_cutoff_snapshot() -> None:
    df_a = _sample_matches()
    df_b = df_a.copy()
    df_b.loc[2, "y"] = 1 - int(df_b.loc[2, "y"])
    df_b.loc[2, "point_share_a"] = 1.0 - float(df_b.loc[2, "point_share_a"])

    params = StateSpaceParams()
    res_a = run_state_space(df_a, params)
    res_b = run_state_space(df_b, params)

    # Pre-match predictions for indices 0, 1, 2 must be identical; only index 3 may change
    np.testing.assert_array_equal(res_a.p_pred[:3], res_b.p_pred[:3])
    assert res_a.p_pred[3] != res_b.p_pred[3]

    # Cutoff snapshot excludes matches after cutoff_date
    snap = run_state_space(df_a, params, cutoff_date="2023-03-01")
    assert len(snap.p_pred) == 2
    assert snap.final_states[10].n_matches == 1


def test_cold_start_tier_debut_prior_fallback() -> None:
    params = StateSpaceParams(tier_prior_scale=0.80, sigma_max=0.95)
    wc_debut = cold_start_player_state(1, params, ranking_level="WC")
    fs_debut = cold_start_player_state(2, params, ranking_level="FS")
    unknown_debut = cold_start_player_state(3, params, ranking_level="NONEXISTENT")

    assert wc_debut.mu > fs_debut.mu
    assert unknown_debut.mu == pytest.approx(fs_debut.mu, abs=1e-12)
    assert wc_debut.sigma == pytest.approx(params.sigma_max)

    # Exact symmetry for arbitrary states
    st_a = PlayerState(player_id=1, mu=0.7, sigma=0.3, last_match_ordinal=19000, n_matches=20)
    st_b = PlayerState(player_id=2, mu=-0.2, sigma=0.5, last_match_ordinal=18950, n_matches=5)
    p1 = predict_pair_from_states(st_a, st_b, params, match_ordinal_day=19050)
    p2 = predict_pair_from_states(st_b, st_a, params, match_ordinal_day=19050)
    assert abs(p1 + p2 - 1.0) < 1e-12
