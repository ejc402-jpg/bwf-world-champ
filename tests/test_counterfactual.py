"""Unit tests for the 2027 3x15 vs 3x21 scoring counterfactual module."""

from __future__ import annotations

import numpy as np
import pytest

from bwf_world_champ.data.draws import BracketDraw, DrawSlot
from bwf_world_champ.evaluation.counterfactual_3x15 import (
    bracket_counterfactual_3x15_vs_3x21,
    match_level_counterfactual_metrics,
    theoretical_sweep_3x15_vs_3x21,
)
from bwf_world_champ.models.baselines import BwfRankBaseline
from bwf_world_champ.models.meta import (
    FEATURE_NAMES,
    MarkovMetaModel,
    PlayerContextState,
    TrainedModelBundle,
)
from bwf_world_champ.models.state_space import PlayerState, StateSpaceParams


def _dummy_bundle(n_players: int = 16) -> tuple[BracketDraw, TrainedModelBundle]:
    slots = tuple(
        DrawSlot(
            slot_index=i,
            player_id=500 + i,
            name=f"Contender {i}",
            seed=(i + 1) if i < 4 else None,
            association="Japan" if i % 2 == 0 else "Indonesia",
        )
        for i in range(n_players)
    )
    draw = BracketDraw(
        draw_id="cf_test_16",
        name="Counterfactual Test Open",
        tier="S1000",
        date="2025-10-01",
        draw_size=n_players,
        slots=slots,
    )
    params = StateSpaceParams(beta=1.0, sigma_max=1.5, sigma_min=0.2, tau_drift=0.0)
    w_raw = np.array([0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    meta = MarkovMetaModel(
        weights_raw=w_raw,
        weights_standardized=w_raw.copy(),
        feature_scales=np.ones(len(FEATURE_NAMES), dtype=np.float64),
        feature_names=FEATURE_NAMES,
        l2_reg=1e-3,
        kappa_h2h=2.0,
        ema_decay=0.85,
        temperature=1.0,
        state_space_params=params,
    )

    mus = np.linspace(2.2, -1.6, n_players)
    states = {
        500 + i: PlayerState(
            player_id=500 + i,
            mu=float(mus[i]),
            sigma=0.25,
            last_match_ordinal=20_350,
            n_matches=40,
        )
        for i in range(n_players)
    }
    contexts = {
        500 + i: PlayerContextState(player_id=500 + i, ema_point_share=0.50, n_matches=40)
        for i in range(n_players)
    }
    bundle = TrainedModelBundle(
        tier0_model=BwfRankBaseline(c=5.0, tail_rank=500.0, w_rank=1.0, w_missing=0.3),
        external_elo_cal_scale_2024=280.0,
        tier1_base_k=96.0,
        tier1_use_tier_weights=False,
        tier1_final_ratings={},
        tier2_params=params,
        tier3_model_raw=meta,
        tier3_model_calibrated=meta,
        pre_wc2025_cutoff="2025-08-24",
        pre_wc2025_states=states,
        pre_wc2025_contexts=contexts,
        pre_wc2025_h2h={},
        latest_2025_states=states,
        latest_2025_contexts=contexts,
        latest_2025_h2h={},
        player_directory={},
        key_trajectories={},
    )
    return draw, bundle


def test_match_level_counterfactual_invariants() -> None:
    rng = np.random.default_rng(123)
    p_rally = rng.uniform(0.40, 0.65, size=500)
    res = match_level_counterfactual_metrics(p_rally, favorite_threshold=0.60)

    assert res["expected_upset_rate_3x15"] > res["expected_upset_rate_3x21"]
    assert res["expected_upset_rate_delta_pp"] > 0.0
    assert res["expected_favorite_win_rate_3x15"] < res["expected_favorite_win_rate_3x21"]
    assert res["expected_rallies_per_match_3x15"] < res["expected_rallies_per_match_3x21"]
    assert 20.0 < res["expected_rallies_saved_pct"] < 35.0


def test_theoretical_sweep_invariants() -> None:
    sweep = theoretical_sweep_3x15_vs_3x21(p_min=0.50, p_max=0.70, n_points=21)
    assert sweep[0]["p_rally"] == pytest.approx(0.50)
    assert sweep[0]["upset_prob_gain"] == pytest.approx(0.0, abs=1e-12)
    for row in sweep[1:]:
        assert row["upset_prob_gain"] > 0.0
        assert row["expected_rallies_3x15"] < row["expected_rallies_3x21"]


def test_bracket_counterfactual_entropy_compression_and_rallies() -> None:
    draw, bundle = _dummy_bundle(16)
    cf = bracket_counterfactual_3x15_vs_3x21(
        draw,
        states=bundle.latest_2025_states,
        contexts=bundle.latest_2025_contexts,
        h2h=bundle.latest_2025_h2h,
        bundle=bundle,
        n_sims=20_000,
        seed=2027,
    )

    # Champion Shannon entropy strictly increases under 3x15 (both DP and paired CRN MC)
    assert cf["champion_entropy_bits"]["dp_3x15"] > cf["champion_entropy_bits"]["dp_3x21"]
    assert cf["champion_entropy_bits"]["mc_3x15"] > cf["champion_entropy_bits"]["mc_3x21"]
    # Heavy top favorite's title odds compress
    assert cf["top_favorite"]["title_prob_3x15"] < cf["top_favorite"]["title_prob_3x21"]
    assert cf["top4_combined_title_prob"]["sum_3x15"] < cf["top4_combined_title_prob"]["sum_3x21"]
    # Total tournament rallies strictly decrease (~25-30% reduction)
    assert (
        cf["expected_tournament_rallies"]["total_3x15"]
        < cf["expected_tournament_rallies"]["total_3x21"]
    )
    assert 20.0 < cf["expected_tournament_rallies"]["saved_pct"] < 35.0
