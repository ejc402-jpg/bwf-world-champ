"""Unit tests for Phase 5 Plotly figure builders and compact Astro web JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from bwf_world_champ.config import SCORING_3X15, SCORING_3X21
from bwf_world_champ.data.draws import BracketDraw, DrawSlot
from bwf_world_champ.evaluation.counterfactual_3x15 import (
    bracket_counterfactual_3x15_vs_3x21,
    theoretical_sweep_3x15_vs_3x21,
)
from bwf_world_champ.models.baselines import BwfRankBaseline
from bwf_world_champ.models.markov import match_outcome_probs
from bwf_world_champ.models.meta import (
    FEATURE_NAMES,
    MarkovMetaModel,
    MatchupContext,
    PlayerContextState,
    TrainedModelBundle,
)
from bwf_world_champ.models.state_space import (
    PlayerState,
    StateSpaceParams,
    cold_start_player_state,
)
from bwf_world_champ.simulation.bracket import (
    build_pairwise_matrices,
    simulate_bracket_dp,
)
from bwf_world_champ.viz.plots import (
    build_calibration_and_tiers_figure,
    build_counterfactual_3x15_figure,
    build_skill_trajectories_figure,
    build_wc2025_bracket_odds_figure,
    save_plotly_and_png,
)
from bwf_world_champ.viz.web_export import (
    KUNLAVUT_VITIDSARN_ID,
    SHI_YU_QI_ID,
    VICTOR_LAI_ID,
    build_web_simulator_payload,
)


def _synthetic_fixture_bundle() -> tuple[TrainedModelBundle, BracketDraw, BracketDraw]:
    params = StateSpaceParams(beta=1.0, sigma_max=2.0, sigma_min=0.25, tau_drift=0.03)
    w_raw = np.array([0.23, -0.02, -0.05, 0.04, -0.01, -0.02, -0.01, -0.03], dtype=np.float64)
    meta = MarkovMetaModel(
        weights_raw=w_raw,
        weights_standardized=w_raw.copy(),
        feature_scales=np.ones(len(FEATURE_NAMES), dtype=np.float64),
        feature_names=FEATURE_NAMES,
        l2_reg=0.05,
        kappa_h2h=2.0,
        ema_decay=0.85,
        temperature=1.03,
        state_space_params=params,
    )

    # 16-player WC stand-in (includes Shi Yu Qi, Kunlavut, Victor Lai) + 8-player AE stand-in
    special_ids = [SHI_YU_QI_ID, KUNLAVUT_VITIDSARN_ID, VICTOR_LAI_ID]
    wc_pids = special_ids + [6000 + i for i in range(13)]
    wc_names = {
        SHI_YU_QI_ID: "SHI Yu Qi",
        KUNLAVUT_VITIDSARN_ID: "Kunlavut VITIDSARN",
        VICTOR_LAI_ID: "Victor LAI",
    }

    wc_slots = tuple(
        DrawSlot(
            slot_index=i,
            player_id=pid,
            name=wc_names.get(pid, f"Contender {i}"),
            seed=(i + 1) if i < 4 else None,
            association="China" if i % 3 == 0 else ("Thailand" if i % 3 == 1 else "Canada"),
            world_rank=float(i + 1),
        )
        for i, pid in enumerate(wc_pids)
    )
    wc_finishes = {pid: min(4, i % 5) for i, pid in enumerate(wc_pids)}
    wc_finishes[SHI_YU_QI_ID] = 4
    wc_draw = BracketDraw(
        draw_id="wc_2025_ms",
        tournament_id=14522,
        name="World Championships 2025",
        tier="WC",
        country="France",
        date="2025-08-25",
        draw_size=16,
        slots=wc_slots,
        actual_finishes=wc_finishes,
    )

    ae_slots = tuple(
        DrawSlot(
            slot_index=i,
            player_id=wc_pids[i],
            name=wc_names.get(wc_pids[i], f"Contender {i}"),
            seed=(i + 1) if i < 4 else None,
            association="China" if i % 2 == 0 else "Denmark",
            world_rank=float(i + 1),
        )
        for i in range(8)
    )
    ae_draw = BracketDraw(
        draw_id="all_england_2025_ms",
        tournament_id=14410,
        name="All England Open 2025",
        tier="S1000",
        country="Great Britain",
        date="2025-03-11",
        draw_size=8,
        slots=ae_slots,
        actual_finishes={wc_pids[i]: min(3, i % 4) for i in range(8)},
    )

    states: dict[int, PlayerState] = {}
    contexts: dict[int, PlayerContextState] = {}
    directory: dict[int, dict[str, Any]] = {}
    for idx, pid in enumerate(wc_pids):
        mu = 6.4 - 0.25 * idx
        states[pid] = PlayerState(
            player_id=pid,
            mu=mu,
            sigma=0.35 + 0.01 * idx,
            last_match_ordinal=20_350,
            n_matches=80 - idx,
        )
        contexts[pid] = PlayerContextState(
            player_id=pid,
            ema_point_share=0.54 - 0.003 * idx,
            last_match_ordinal=20_350,
            age_years=25.0 + 0.2 * idx,
            association="China" if idx % 2 == 0 else "Thailand",
            latest_rank=float(idx + 1),
            n_matches=80 - idx,
        )
        directory[pid] = {
            "player_id": pid,
            "name": wc_names.get(pid, f"Contender {idx}"),
            "association": contexts[pid].association,
            "latest_rank": float(idx + 1),
            "n_matches": 80 - idx,
        }

    h2h = {
        (min(SHI_YU_QI_ID, KUNLAVUT_VITIDSARN_ID), max(SHI_YU_QI_ID, KUNLAVUT_VITIDSARN_ID)): (
            2,
            6,
        ),
        (min(SHI_YU_QI_ID, VICTOR_LAI_ID), max(SHI_YU_QI_ID, VICTOR_LAI_ID)): (0, 1),
    }
    trajectories = {
        "Viktor AXELSEN": [
            {"date": "2019-01-10", "mu": 5.5, "sigma": 0.35, "n_matches": 200},
            {"date": "2022-06-15", "mu": 6.8, "sigma": 0.30, "n_matches": 300},
        ],
        "SHI Yu Qi": [
            {"date": "2019-01-10", "mu": 5.2, "sigma": 0.40, "n_matches": 150},
            {"date": "2025-08-25", "mu": 6.5, "sigma": 0.36, "n_matches": 380},
        ],
        "Kento MOMOTA": [
            {"date": "2019-08-20", "mu": 6.6, "sigma": 0.31, "n_matches": 250},
            {"date": "2021-10-10", "mu": 5.8, "sigma": 0.55, "n_matches": 270},
        ],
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
        pre_wc2025_h2h=h2h,
        latest_2025_states=states,
        latest_2025_contexts=contexts,
        latest_2025_h2h=h2h,
        player_directory=directory,
        key_trajectories=trajectories,
    )
    return bundle, wc_draw, ae_draw


def test_all_four_plot_builders_and_json_export(tmp_path: Path) -> None:
    bundle, wc_draw, ae_draw = _synthetic_fixture_bundle()

    # 1. Skill trajectories
    fig1 = build_skill_trajectories_figure(bundle.key_trajectories)
    assert isinstance(fig1, go.Figure)
    assert len(fig1.data) >= 3
    assert fig1.layout.paper_bgcolor == "#ffffff"

    # 2. Calibration and tiers
    sample_bins = [
        {"bin_index": i, "mean_pred": 0.1 * i + 0.05, "empirical_rate": 0.1 * i + 0.05, "count": 50}
        for i in range(10)
    ]
    comparison: dict[str, Any] = {
        "models": {
            key: {
                "metrics": {
                    "test_2025_all": {"log_loss": 0.65 - 0.03 * idx},
                    "test_2025_elite": {"log_loss": 0.63 - 0.015 * idx},
                }
            }
            for idx, key in enumerate(
                (
                    "tier0_bwf_rank",
                    "external_sun_zhang_elo_standard",
                    "tier1_sequential_elo",
                    "tier2_bayesian_state_space",
                    "tier3_markov_meta_calibrated",
                )
            )
        },
        "tier2_component_ablation": {
            "a_base_ekf": {"metrics": {"test_2025_all": {"log_loss": 0.5275}}},
            "b_plus_drift": {"metrics": {"test_2025_all": {"log_loss": 0.5180}}},
            "c_plus_tier_prior": {"metrics": {"test_2025_all": {"log_loss": 0.5153}}},
            "d_full_tier2": {"metrics": {"test_2025_all": {"log_loss": 0.4988}}},
        },
        "calibration_bins_2025": {
            "test_2025_elite": {
                "tier1_sequential_elo": sample_bins,
                "tier2_state_space": sample_bins,
                "tier3_markov_calibrated": sample_bins,
            }
        },
    }
    fig2 = build_calibration_and_tiers_figure(comparison)
    assert isinstance(fig2, go.Figure)
    assert len(fig2.data) >= 5

    # 3. WC 2025 bracket odds heatmap
    wc_mat = build_pairwise_matrices(
        wc_draw,
        states=bundle.pre_wc2025_states,
        state_space_params=bundle.tier2_params,
        tier3_model=bundle.tier3_model_calibrated,
        contexts=bundle.pre_wc2025_contexts,
        h2h_records=bundle.pre_wc2025_h2h,
    )
    wc_dp = simulate_bracket_dp(wc_mat)
    fig3 = build_wc2025_bracket_odds_figure(wc_draw, wc_dp)
    assert isinstance(fig3, go.Figure)
    assert len(fig3.data) == 1

    # 4. Counterfactual 3x15 figure
    cf_dict = {
        "theoretical_sweep_curve": theoretical_sweep_3x15_vs_3x21(),
        "brackets": {
            "wc_2025_paris_64": bracket_counterfactual_3x15_vs_3x21(
                wc_draw,
                states=bundle.pre_wc2025_states,
                contexts=bundle.pre_wc2025_contexts,
                h2h=bundle.pre_wc2025_h2h,
                bundle=bundle,
                n_sims=2_000,
                seed=11,
            ),
            "all_england_2025_s1000_32": bracket_counterfactual_3x15_vs_3x21(
                ae_draw,
                states=bundle.pre_wc2025_states,
                contexts=bundle.pre_wc2025_contexts,
                h2h=bundle.pre_wc2025_h2h,
                bundle=bundle,
                n_sims=2_000,
                seed=12,
            ),
        },
    }
    fig4 = build_counterfactual_3x15_figure(cf_dict)
    assert isinstance(fig4, go.Figure)
    assert len(fig4.data) >= 5

    # Clean JSON serialization (no NaN/Infinity) without invoking Chrome
    for idx, fig in enumerate((fig1, fig2, fig3, fig4), start=1):
        out = save_plotly_and_png(fig, tmp_path / f"fig{idx}", write_png=False)
        raw = out["plotly_json"].read_text(encoding="utf-8")
        parsed = json.loads(raw)
        assert "data" in parsed and "layout" in parsed


def test_web_export_payload_schema_golden_checks_and_size() -> None:
    bundle, wc_draw, ae_draw = _synthetic_fixture_bundle()
    payload = build_web_simulator_payload(
        bundle=bundle,
        wc_draw=wc_draw,
        ae_draw=ae_draw,
        ae_pre_states=bundle.pre_wc2025_states,
        ae_pre_contexts=bundle.pre_wc2025_contexts,
        ae_pre_h2h=bundle.pre_wc2025_h2h,
        ae_cutoff_date="2025-03-10",
    )

    # Required top-level keys
    for key in ("metadata", "model", "golden_checks", "players", "h2h", "preset_draws"):
        assert key in payload

    # Strict JSON validity (no NaN/Infinity) and size budget < 250 KB
    serialized = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    assert len(serialized.encode("utf-8")) < 250 * 1024

    # Every player referenced in preset draws exists in players AND pre_tournament_states
    exported_ids = {int(p["id"]) for p in payload["players"]}
    for draw_key in ("wc_2025_ms", "all_england_2025_ms"):
        preset = payload["preset_draws"][draw_key]
        pre_ids = {int(k) for k in preset["pre_tournament_states"]}
        for slot in preset["slots"]:
            if slot is not None:
                pid = int(slot["id"])
                assert pid in exported_ids
                assert pid in pre_ids

    # Verify all 5 golden checks match Python predict_matchup & markov to < 1e-9
    checks = {c["id"]: c for c in payload["golden_checks"]}
    assert len(checks) == 5

    model = bundle.tier3_model_calibrated
    st_shi = bundle.latest_2025_states[SHI_YU_QI_ID]
    st_kun = bundle.latest_2025_states[KUNLAVUT_VITIDSARN_ID]
    ctx_shi = bundle.latest_2025_contexts[SHI_YU_QI_ID]
    ctx_kun = bundle.latest_2025_contexts[KUNLAVUT_VITIDSARN_ID]

    for cid, scoring in (
        ("shi_vs_vitidsarn_3x21", SCORING_3X21),
        ("shi_vs_vitidsarn_3x15", SCORING_3X15),
    ):
        c = checks[cid]
        wa, wb = c["h2h"]
        pred = model.predict_matchup(
            st_shi,
            st_kun,
            ctx_a=ctx_shi,
            ctx_b=ctx_kun,
            context=MatchupContext(h2h_wins_a=wa, h2h_wins_b=wb),
            scoring=scoring,
        )
        assert abs(c["p_win"] - pred.p_win) < 1e-9
        assert abs(c["p_rally"] - pred.p_rally) < 1e-9
        assert abs(c["p_win_ci_low"] - pred.p_win_ci_low) < 1e-9
        assert abs(c["p_win_ci_high"] - pred.p_win_ci_high) < 1e-9
        assert abs(c["expected_rallies"] - pred.distribution.expected_rallies) < 1e-9

    # Cold-start golden check parity
    cold_c = checks["cold_start_s1000_debutant_3x21"]
    cold_st = cold_start_player_state(-1, bundle.tier2_params, ranking_level="S1000")
    pred_cold = model.predict_matchup(
        st_shi, cold_st, ctx_a=ctx_shi, ctx_b=None, context=MatchupContext(), scoring=SCORING_3X21
    )
    assert abs(cold_c["p_win"] - pred_cold.p_win) < 1e-9
    assert cold_c["cold_start_tag"] == "partial_cold_start"

    # Exact Markov golden check parity
    mk = checks["markov_exact_p055"]
    d21 = match_outcome_probs(0.55, *SCORING_3X21)
    d15 = match_outcome_probs(0.55, *SCORING_3X15)
    assert abs(mk["3x21"]["p_win"] - d21.p_win) < 1e-9
    assert abs(mk["3x15"]["p_win"] - d15.p_win) < 1e-9
    assert abs(mk["3x21"]["expected_rallies"] - d21.expected_rallies) < 1e-9
    assert abs(mk["3x15"]["expected_rallies"] - d15.expected_rallies) < 1e-9
