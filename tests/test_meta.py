"""Unit tests for the Tier 3 Pre-Match Context & Exact Markov-Coupled Meta-Model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bwf_world_champ.config import SCORING_3X15, SCORING_3X21
from bwf_world_champ.models.baselines import BwfRankBaseline
from bwf_world_champ.models.meta import (
    FEATURE_NAMES,
    MarkovMetaModel,
    MatchupContext,
    PlayerContextState,
    TrainedModelBundle,
    extract_prematch_features,
    markov_nll_and_grad,
)
from bwf_world_champ.models.state_space import (
    PlayerState,
    StateSpaceParams,
    run_state_space,
)


def _synthetic_meta_df() -> pd.DataFrame:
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
                "point_share_a": 0.62,
                "total_points": 72,
                "rank_a": 2.0,
                "rank_b": 15.0,
                "age_a": 26.5,
                "age_b": float("nan"),  # missing age test
                "is_home_a": True,
                "is_home_b": False,
                "association_a": "Denmark",
                "association_b": "China",
            },
            {
                "start_date": pd.Timestamp("2023-01-10"),
                "match_date": pd.Timestamp("2023-01-13"),
                "tournament_id": 1,
                "ranking_level": "S1000",
                "player_a_id": 10,
                "player_b_id": 30,
                "y": 1,
                "point_share_a": 0.56,
                "total_points": 110,
                "rank_a": 2.0,
                "rank_b": float("nan"),  # missing rank test
                "age_a": 26.5,
                "age_b": 22.0,
                "is_home_a": False,
                "is_home_b": False,
                "association_a": "Denmark",
                "association_b": "Thailand",
            },
            {
                "start_date": pd.Timestamp("2023-01-10"),
                "match_date": pd.Timestamp("2023-01-15"),
                "tournament_id": 1,
                "ranking_level": "S1000",
                "player_a_id": 10,
                "player_b_id": 20,
                "y": 0,
                "point_share_a": 0.45,
                "total_points": 96,
                "rank_a": 2.0,
                "rank_b": 14.0,
                "age_a": 26.5,
                "age_b": 24.0,
                "is_home_a": False,
                "is_home_b": True,
                "association_a": "Denmark",
                "association_b": "China",
            },
            {
                "start_date": pd.Timestamp("2023-03-01"),
                "match_date": pd.Timestamp("2023-03-02"),
                "tournament_id": 2,
                "ranking_level": "S750",
                "player_a_id": 20,
                "player_b_id": 30,
                "y": 1,
                "point_share_a": 0.58,
                "total_points": 82,
                "rank_a": 12.0,
                "rank_b": 25.0,
                "age_a": 24.1,
                "age_b": 22.1,
                "is_home_a": False,
                "is_home_b": False,
                "association_a": "China",
                "association_b": "Thailand",
            },
        ]
    )


def _flip_df(df: pd.DataFrame) -> pd.DataFrame:
    flipped = df.copy()
    flipped["player_a_id"] = df["player_b_id"]
    flipped["player_b_id"] = df["player_a_id"]
    flipped["y"] = 1 - df["y"]
    flipped["point_share_a"] = 1.0 - df["point_share_a"]
    flipped["rank_a"] = df["rank_b"]
    flipped["rank_b"] = df["rank_a"]
    flipped["age_a"] = df["age_b"]
    flipped["age_b"] = df["age_a"]
    flipped["is_home_a"] = df["is_home_b"]
    flipped["is_home_b"] = df["is_home_a"]
    flipped["association_a"] = df["association_b"]
    flipped["association_b"] = df["association_a"]
    return flipped


def test_prematch_features_exact_antisymmetry_and_no_nans() -> None:
    df = _synthetic_meta_df()
    df_flip = _flip_df(df)
    params = StateSpaceParams()

    ss_orig = run_state_space(df, params)
    ss_flip = run_state_space(df_flip, params)

    feat_orig = extract_prematch_features(df, ss_orig, ema_decay=0.85, kappa_h2h=3.0)
    feat_flip = extract_prematch_features(df_flip, ss_flip, ema_decay=0.85, kappa_h2h=3.0)

    assert feat_orig.x.shape == (len(df), len(FEATURE_NAMES))
    assert not np.any(np.isnan(feat_orig.x))
    assert np.max(np.abs(feat_orig.x + feat_flip.x)) < 1e-12


def test_prematch_features_zero_temporal_leakage() -> None:
    """Editing a future match must never alter any earlier feature row."""
    df_a = _synthetic_meta_df()
    df_b = df_a.copy()
    df_b.loc[2, "y"] = 1 - int(df_b.loc[2, "y"])
    df_b.loc[2, "point_share_a"] = 0.72
    df_b.loc[2, "total_points"] = 60

    params = StateSpaceParams()
    feat_a = extract_prematch_features(df_a, run_state_space(df_a, params))
    feat_b = extract_prematch_features(df_b, run_state_space(df_b, params))

    # Rows 0, 1, 2 (pre-match features for match 2 included!) must be identical
    np.testing.assert_array_equal(feat_a.x[:3], feat_b.x[:3])
    # Row 3 (after modified match 2) must differ
    assert not np.allclose(feat_a.x[3], feat_b.x[3])


def test_markov_nll_analytical_gradient_vs_finite_difference() -> None:
    rng = np.random.default_rng(42)
    n, d = 120, len(FEATURE_NAMES)
    x = rng.normal(0.0, 0.7, size=(n, d))
    true_w = np.array([0.28, 0.08, 0.15, 0.05, -0.04, 0.02, -0.03, 0.06])
    p_rally = 1.0 / (1.0 + np.exp(-(x @ true_w)))
    y = (rng.random(n) < p_rally).astype(np.float64)

    w_test = np.array([0.35, -0.05, 0.22, 0.10, -0.08, 0.04, -0.02, 0.07])
    l2_reg = 2e-3
    loss, grad = markov_nll_and_grad(w_test, x, y, l2_reg=l2_reg, scoring=SCORING_3X21)
    assert np.isfinite(loss)

    eps = 1e-6
    fd_grad = np.zeros_like(w_test)
    for j in range(d):
        w_plus = w_test.copy()
        w_minus = w_test.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        l_plus, _ = markov_nll_and_grad(w_plus, x, y, l2_reg=l2_reg, scoring=SCORING_3X21)
        l_minus, _ = markov_nll_and_grad(w_minus, x, y, l2_reg=l2_reg, scoring=SCORING_3X21)
        fd_grad[j] = (l_plus - l_minus) / (2.0 * eps)

    assert np.max(np.abs(grad - fd_grad)) < 1e-6


def test_tier3_predict_matchup_symmetry_and_3x15_consistency() -> None:
    rng = np.random.default_rng(99)
    n, d = 300, len(FEATURE_NAMES)
    x = rng.normal(0.0, 0.8, size=(n, d))
    true_w = np.array([0.25, 0.10, 0.12, 0.04, -0.03, 0.01, -0.02, 0.05])
    logits = x @ true_w
    y = (rng.random(n) < (1.0 / (1.0 + np.exp(-3.0 * logits)))).astype(np.float64)

    model = MarkovMetaModel.fit(x, y, l2_reg=1e-3).with_temperature(1.15)

    # Batch symmetry check
    p_ab = model.predict_match_proba(x, scoring=SCORING_3X21)
    p_ba = model.predict_match_proba(-x, scoring=SCORING_3X21)
    assert np.max(np.abs(p_ab + p_ba - 1.0)) < 1e-9

    # Single matchup symmetry including 90% CI bounds + cold-start tag
    st_a = PlayerState(player_id=1, mu=1.1, sigma=0.22, last_match_ordinal=20_000, n_matches=50)
    st_b = PlayerState(player_id=2, mu=0.2, sigma=0.45, last_match_ordinal=19_960, n_matches=3)
    ctx_a = PlayerContextState(player_id=1, ema_point_share=0.54, age_years=26.0, n_matches=50)
    ctx_b = PlayerContextState(player_id=2, ema_point_share=0.49, age_years=21.0, n_matches=3)

    mc_ab = MatchupContext(
        match_ordinal_day=20_010,
        h2h_wins_a=3,
        h2h_wins_b=1,
        is_home_a=True,
        is_home_b=False,
        fatigue_points_7d_a=180.0,
        fatigue_points_7d_b=90.0,
    )
    mc_ba = MatchupContext(
        match_ordinal_day=20_010,
        h2h_wins_a=1,
        h2h_wins_b=3,
        is_home_a=False,
        is_home_b=True,
        fatigue_points_7d_a=90.0,
        fatigue_points_7d_b=180.0,
    )

    pred_ab_21 = model.predict_matchup(
        st_a, st_b, ctx_a=ctx_a, ctx_b=ctx_b, context=mc_ab, scoring=SCORING_3X21
    )
    pred_ba_21 = model.predict_matchup(
        st_b, st_a, ctx_a=ctx_b, ctx_b=ctx_a, context=mc_ba, scoring=SCORING_3X21
    )
    pred_ab_15 = model.predict_matchup(
        st_a, st_b, ctx_a=ctx_a, ctx_b=ctx_b, context=mc_ab, scoring=SCORING_3X15
    )

    assert pred_ab_21.cold_start_tag == "partial_cold_start"
    assert abs(pred_ab_21.p_win + pred_ba_21.p_win - 1.0) < 1e-9
    assert abs(pred_ab_21.p_rally + pred_ba_21.p_rally - 1.0) < 1e-9
    assert abs(pred_ab_21.p_win_ci_low + pred_ba_21.p_win_ci_high - 1.0) < 1e-9
    assert abs(pred_ab_21.p_win_ci_high + pred_ba_21.p_win_ci_low - 1.0) < 1e-9
    assert pred_ab_21.p_win_ci_low <= pred_ab_21.p_win <= pred_ab_21.p_win_ci_high

    # 3x15 uses the EXACT same p_rally as 3x21, compresses favorite win prob, and reduces rallies
    assert pred_ab_15.p_rally == pytest.approx(pred_ab_21.p_rally, abs=1e-12)
    assert pred_ab_21.p_win > 0.5
    assert pred_ab_15.p_win < pred_ab_21.p_win
    assert pred_ab_15.distribution.expected_rallies < pred_ab_21.distribution.expected_rallies


def test_model_bundle_save_load_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 1.0, size=(80, len(FEATURE_NAMES)))
    y = (rng.random(80) < 1.0 / (1.0 + np.exp(-x[:, 0]))).astype(np.float64)
    meta_raw = MarkovMetaModel.fit(x, y, l2_reg=1e-2)
    meta_cal = meta_raw.with_temperature(1.08)
    tier0 = BwfRankBaseline(c=5.0, tail_rank=500.0, w_rank=1.0, w_missing=0.3)

    st = PlayerState(player_id=10, mu=0.9, sigma=0.25, last_match_ordinal=20_000, n_matches=30)
    ctx = PlayerContextState(player_id=10, ema_point_share=0.53, n_matches=30)

    bundle = TrainedModelBundle(
        tier0_model=tier0,
        external_elo_cal_scale_2024=280.0,
        tier1_base_k=96.0,
        tier1_use_tier_weights=False,
        tier1_final_ratings={10: 1950.0},
        tier2_params=StateSpaceParams(),
        tier3_model_raw=meta_raw,
        tier3_model_calibrated=meta_cal,
        pre_wc2025_cutoff="2025-08-24",
        pre_wc2025_states={10: st},
        pre_wc2025_contexts={10: ctx},
        pre_wc2025_h2h={(10, 20): (2, 1)},
        latest_2025_states={10: st},
        latest_2025_contexts={10: ctx},
        latest_2025_h2h={(10, 20): (3, 1)},
        player_directory={10: {"name": "Test Player"}},
        key_trajectories={"Test Player": [{"date": "2025-01-01", "mu": 0.9, "sigma": 0.25}]},
    )

    out_path = tmp_path / "bundle.pkl"
    bundle.save(out_path)
    loaded = TrainedModelBundle.load(out_path)

    np.testing.assert_allclose(
        loaded.tier3_model_calibrated.predict_match_proba(x),
        bundle.tier3_model_calibrated.predict_match_proba(x),
        atol=1e-12,
    )
    assert loaded.pre_wc2025_cutoff == "2025-08-24"
    assert loaded.pre_wc2025_h2h[(10, 20)] == (2, 1)
    assert loaded.latest_2025_states[10].mu == pytest.approx(0.9)
