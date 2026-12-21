"""Unit tests for Phase 2 evaluation metrics and Tier 0 / Tier 1 baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bwf_world_champ.config import (
    ELITE_LEVELS,
    HISTORICAL_ELITE_LEVELS,
    get_tier_group,
    get_tier_weight,
)
from bwf_world_champ.evaluation.metrics import (
    accuracy,
    brier_score,
    calibration_bins,
    evaluate_predictions,
    expected_calibration_error,
    log_loss_binary,
    roc_auc,
    tournament_rps,
    upset_metrics,
)
from bwf_world_champ.models.baselines import (
    BwfRankBaseline,
    fit_external_elo_scale,
    predict_external_elo_standard,
    run_sequential_elo,
)


def _synthetic_matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "start_date": pd.Timestamp("2022-01-10"),
                "tournament_id": 1,
                "ranking_level": "S1000",
                "player_a_id": 10,
                "player_b_id": 20,
                "y": 1,
                "rank_a": 2.0,
                "rank_b": 15.0,
                "ext_elo_a": 2250.0,
                "ext_elo_b": 2050.0,
            },
            {
                "start_date": pd.Timestamp("2022-02-15"),
                "tournament_id": 2,
                "ranking_level": "WC",
                "player_a_id": 20,
                "player_b_id": 30,
                "y": 0,
                "rank_a": 14.0,
                "rank_b": 6.0,
                "ext_elo_a": 2040.0,
                "ext_elo_b": 2180.0,
            },
            {
                "start_date": pd.Timestamp("2022-03-20"),
                "tournament_id": 3,
                "ranking_level": "IC",
                "player_a_id": 10,
                "player_b_id": 30,
                "y": 1,
                "rank_a": 1.0,
                "rank_b": float("nan"),
                "ext_elo_a": 2270.0,
                "ext_elo_b": 1950.0,
            },
            {
                "start_date": pd.Timestamp("2022-04-05"),
                "tournament_id": 4,
                "ranking_level": "SS",
                "player_a_id": 10,
                "player_b_id": 20,
                "y": 0,
                "rank_a": 1.0,
                "rank_b": 10.0,
                "ext_elo_a": 2280.0,
                "ext_elo_b": 2070.0,
            },
        ]
    )


class TestTierHarmonization:
    def test_modern_and_historical_tiers_covered(self) -> None:
        assert ELITE_LEVELS.issubset(HISTORICAL_ELITE_LEVELS)
        assert get_tier_group("OG") == get_tier_group("WC") == "majors"
        assert get_tier_group("WTF") == get_tier_group("SSF") == "tour_finals"
        assert get_tier_group("S1000") == get_tier_group("SSP") == "top_tier"
        assert get_tier_group("S750") == get_tier_group("S500") == get_tier_group("SS")
        assert get_tier_group("S300") == get_tier_group("GPG") == "mid_tier"
        assert get_tier_group("S100") == get_tier_group("GP") == "lower_tier"
        assert get_tier_group("IC") == get_tier_group("IS") == get_tier_group("FS") == "circuit"
        assert get_tier_group("UNKNOWN_TIER") == "circuit"
        assert get_tier_weight("WC") > get_tier_weight("S1000") > get_tier_weight("IC")
        assert get_tier_weight(None) == get_tier_weight("FS")


class TestTier0Antisymmetry:
    def test_bwf_rank_baseline_exact_antisymmetry(self) -> None:
        rng = np.random.default_rng(7)
        n = 400
        rank_a = rng.integers(1, 200, size=n).astype(float)
        rank_b = rng.integers(1, 200, size=n).astype(float)
        # Inject missing ranks on both sides
        rank_a[::10] = np.nan
        rank_b[5::10] = np.nan
        # Synthetic labels correlated with lower rank
        eff_a = np.where(np.isnan(rank_a), 500.0, rank_a)
        eff_b = np.where(np.isnan(rank_b), 500.0, rank_b)
        logits = 0.8 * (np.log(eff_b + 10.0) - np.log(eff_a + 10.0))
        y = (rng.random(n) < (1.0 / (1.0 + np.exp(-logits)))).astype(int)

        model = BwfRankBaseline.fit(rank_a, rank_b, y, c=10.0)
        p_ab = model.predict_proba(rank_a, rank_b)
        p_ba = model.predict_proba(rank_b, rank_a)
        assert np.max(np.abs(p_ab + p_ba - 1.0)) < 1e-12

        # Single-pair symmetry including missing ranks & equal ranks
        assert model.predict_pair(1.0, 25.0) + model.predict_pair(25.0, 1.0) == pytest.approx(
            1.0, abs=1e-12
        )
        assert model.predict_pair(10.0, None) + model.predict_pair(None, 10.0) == pytest.approx(
            1.0, abs=1e-12
        )
        assert model.predict_pair(None, None) == pytest.approx(0.5, abs=1e-12)
        assert model.predict_pair(15.0, 15.0) == pytest.approx(0.5, abs=1e-12)


class TestExternalEloSymmetry:
    def test_standard_and_calibrated_external_elo_symmetry(self) -> None:
        ea = np.array([2300.0, 1900.0, 2100.0, 1500.0])
        eb = np.array([2100.0, 2050.0, 2100.0, 1800.0])
        y = np.array([1, 0, 1, 0])

        p_ab = predict_external_elo_standard(ea, eb)
        p_ba = predict_external_elo_standard(eb, ea)
        assert np.max(np.abs(p_ab + p_ba - 1.0)) < 1e-12

        cal_scale = fit_external_elo_scale(ea, eb, y)
        p_cal_ab = predict_external_elo_standard(ea, eb, scale=cal_scale)
        p_cal_ba = predict_external_elo_standard(eb, ea, scale=cal_scale)
        assert np.max(np.abs(p_cal_ab + p_cal_ba - 1.0)) < 1e-12


class TestTier1SequentialElo:
    @pytest.mark.parametrize("use_tier_weights", [False, True])
    def test_exact_orientation_symmetry(self, use_tier_weights: bool) -> None:
        df = _synthetic_matches()
        df_flipped = df.copy()
        df_flipped["player_a_id"] = df["player_b_id"]
        df_flipped["player_b_id"] = df["player_a_id"]
        df_flipped["y"] = 1 - df["y"]

        res_orig = run_sequential_elo(df, base_k=32.0, use_tier_weights=use_tier_weights)
        res_flip = run_sequential_elo(df_flipped, base_k=32.0, use_tier_weights=use_tier_weights)

        # Per-match predictions satisfy P(A>B) + P(B>A) == 1
        assert np.max(np.abs(res_orig.p_pred + res_flip.p_pred - 1.0)) < 1e-12

        # Final ratings are identical regardless of match orientation
        for pid, rating in res_orig.final_ratings.items():
            assert rating == pytest.approx(res_flip.final_ratings[pid], abs=1e-12)

        # Pairwise prediction symmetry
        assert res_orig.predict_pair(10, 20) + res_orig.predict_pair(20, 10) == pytest.approx(
            1.0, abs=1e-12
        )

    def test_zero_temporal_leakage_future_modification(self) -> None:
        """Modifying a future match result must NEVER change earlier match predictions."""
        df_a = _synthetic_matches()
        df_b = df_a.copy()
        # Flip the outcome of the last match (index 3)
        df_b.loc[3, "y"] = 1 - int(df_b.loc[3, "y"])

        res_a = run_sequential_elo(df_a, base_k=28.0, use_tier_weights=True)
        res_b = run_sequential_elo(df_b, base_k=28.0, use_tier_weights=True)

        # All predictions up to and including match 3's PRE-MATCH prediction are identical!
        np.testing.assert_array_equal(res_a.p_pred, res_b.p_pred)
        # Only POST-MATCH ratings after match 3 differ
        assert res_a.final_ratings[10] != res_b.final_ratings[10]

        # Also test modifying match 2 leaves matches 0, 1, 2 pre-match predictions identical
        df_c = df_a.copy()
        df_c.loc[2, "y"] = 1 - int(df_c.loc[2, "y"])
        res_c = run_sequential_elo(df_c, base_k=28.0, use_tier_weights=True)
        np.testing.assert_array_equal(res_a.p_pred[:3], res_c.p_pred[:3])
        assert res_a.p_pred[3] != res_c.p_pred[3]


class TestEvaluationMetrics:
    def test_binary_metrics_and_calibration(self) -> None:
        y = np.array([1, 0, 1, 0, 1, 0])
        p = np.array([0.9, 0.1, 0.8, 0.2, 0.5, 0.5])

        assert log_loss_binary(y, p) < 0.4
        assert brier_score(y, p) == pytest.approx(
            np.mean((p - y) ** 2), abs=1e-12
        )
        # Ties at 0.5 receive 0.5 credit -> (1+1+1+1+0.5+0.5)/6 = 5/6
        assert accuracy(y, p) == pytest.approx(5.0 / 6.0, abs=1e-12)
        assert accuracy(1 - y, 1 - p) == pytest.approx(accuracy(y, p), abs=1e-12)
        assert roc_auc(y, p) > 0.8

        ece = expected_calibration_error(y, p, n_bins=10)
        bins = calibration_bins(y, p, n_bins=10)
        assert len(bins) == 10
        assert sum(int(b["count"]) for b in bins) == len(y)
        assert 0.0 <= ece <= 1.0

        summary = evaluate_predictions(y, p)
        assert summary["n_matches"] == 6
        assert summary["n_favorite_matches"] == 4
        assert summary["n_upsets"] == 0

    def test_upset_metrics(self) -> None:
        y = np.array([1, 0, 0, 1])  # Match 2 (p=0.80, y=0) is an upset; match 3 (p=0.55) no fav
        p = np.array([0.80, 0.20, 0.80, 0.55])
        um = upset_metrics(y, p, favorite_threshold=0.60)
        assert um["n_favorite_matches"] == 3
        assert um["n_upsets"] == 1
        assert um["upset_rate"] == pytest.approx(1.0 / 3.0)
        assert um["expected_upset_rate"] == pytest.approx(0.20)
        assert um["upset_log_loss"] == pytest.approx(-np.log(0.20))
        assert um["upset_brier_score"] == pytest.approx(0.64)

    def test_tournament_rps(self) -> None:
        # Exact prediction has RPS == 0
        assert tournament_rps([0.0, 0.0, 1.0, 0.0], actual_round_index=2) == pytest.approx(0.0)
        # Worst possible prediction (all mass at opposite end) has RPS == 1
        assert tournament_rps([1.0, 0.0, 0.0, 0.0], actual_round_index=3) == pytest.approx(1.0)
        # Closer prediction strictly beats farther prediction
        rps_near = tournament_rps([0.0, 0.5, 0.5, 0.0], actual_round_index=2)
        rps_far = tournament_rps([0.5, 0.0, 0.5, 0.0], actual_round_index=2)
        assert rps_near < rps_far
