"""2027 BWF 3x15 (cap 21) vs 3x21 (cap 30) ceteris paribus scoring counterfactual analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from bwf_world_champ.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    METRICS_DIR,
    MODELS_DIR,
    SCORING_3X15,
    SCORING_3X21,
)
from bwf_world_champ.data.draws import (
    DRAWS_DIR,
    BracketDraw,
    build_canonical_2025_draws,
)
from bwf_world_champ.models.markov import (
    expected_game_rallies_vec,
    game_win_prob_vec,
    match_outcome_probs,
    match_win_prob_vec,
)
from bwf_world_champ.models.meta import (
    PlayerContextState,
    TrainedModelBundle,
    extract_prematch_features,
)
from bwf_world_champ.models.state_space import (
    PlayerState,
    run_state_space,
)
from bwf_world_champ.simulation.bracket import (
    build_pairwise_matrices,
    simulate_bracket_dp,
    simulate_bracket_mc,
)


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


def match_level_counterfactual_metrics(
    p_rally: ArrayLike,
    *,
    favorite_threshold: float = 0.60,
) -> dict[str, Any]:
    """Compare favorite win rate, upset rate, 3-set rate, and rallies under 3x21 vs 3x15."""
    pr = np.clip(np.asarray(p_rally, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    if pr.size == 0:
        raise ValueError("p_rally must be non-empty.")

    # Orient each match from the favorite's rally-probability perspective (p_fav >= 0.5)
    pr_fav = np.maximum(pr, 1.0 - pr)

    g21 = game_win_prob_vec(pr_fav, *SCORING_3X21)
    m21 = match_win_prob_vec(pr_fav, *SCORING_3X21)
    three21 = 2.0 * g21 * (1.0 - g21)
    rallies21 = (2.0 + three21) * expected_game_rallies_vec(pr_fav, *SCORING_3X21)

    g15 = game_win_prob_vec(pr_fav, *SCORING_3X15)
    m15 = match_win_prob_vec(pr_fav, *SCORING_3X15)
    three15 = 2.0 * g15 * (1.0 - g15)
    rallies15 = (2.0 + three15) * expected_game_rallies_vec(pr_fav, *SCORING_3X15)

    fav_mask = m21 >= favorite_threshold
    n_fav = int(np.sum(fav_mask))
    if n_fav > 0:
        exp_upset_21 = float(np.mean(1.0 - m21[fav_mask]))
        exp_upset_15 = float(np.mean(1.0 - m15[fav_mask]))
    else:
        exp_upset_21 = float(np.mean(1.0 - m21))
        exp_upset_15 = float(np.mean(1.0 - m15))

    mean_r21 = float(np.mean(rallies21))
    mean_r15 = float(np.mean(rallies15))
    return {
        "n_matches": int(pr.size),
        "favorite_threshold_3x21": float(favorite_threshold),
        "n_favorite_matches": n_fav,
        "expected_favorite_win_rate_3x21": float(np.mean(m21)),
        "expected_favorite_win_rate_3x15": float(np.mean(m15)),
        "expected_favorite_win_rate_delta": float(np.mean(m15) - np.mean(m21)),
        "expected_upset_rate_3x21": exp_upset_21,
        "expected_upset_rate_3x15": exp_upset_15,
        "expected_upset_rate_delta_pp": 100.0 * (exp_upset_15 - exp_upset_21),
        "expected_upset_rate_rel_change_pct": (
            100.0 * (exp_upset_15 - exp_upset_21) / exp_upset_21 if exp_upset_21 > 0 else 0.0
        ),
        "expected_three_set_rate_3x21": float(np.mean(three21)),
        "expected_three_set_rate_3x15": float(np.mean(three15)),
        "expected_three_set_rate_delta_pp": 100.0 * float(np.mean(three15) - np.mean(three21)),
        "expected_rallies_per_match_3x21": mean_r21,
        "expected_rallies_per_match_3x15": mean_r15,
        "expected_rallies_saved_per_match": mean_r21 - mean_r15,
        "expected_rallies_saved_pct": 100.0 * (mean_r21 - mean_r15) / mean_r21,
    }


def theoretical_sweep_3x15_vs_3x21(
    *,
    p_min: float = 0.50,
    p_max: float = 0.70,
    n_points: int = 41,
) -> list[dict[str, float]]:
    """Sweep per-rally win probability p in [p_min, p_max] comparing 3x21 vs 3x15 exactly."""
    grid = np.linspace(p_min, p_max, n_points, dtype=np.float64)
    rows: list[dict[str, float]] = []
    for p in grid.tolist():
        d21 = match_outcome_probs(p, *SCORING_3X21)
        d15 = match_outcome_probs(p, *SCORING_3X15)
        upset_21 = 1.0 - d21.p_win
        upset_15 = 1.0 - d15.p_win
        rows.append(
            {
                "p_rally": float(p),
                "p_win_3x21": d21.p_win,
                "p_win_3x15": d15.p_win,
                "upset_prob_3x21": upset_21,
                "upset_prob_3x15": upset_15,
                "upset_prob_gain": upset_15 - upset_21,
                "p_three_sets_3x21": d21.p_three_sets,
                "p_three_sets_3x15": d15.p_three_sets,
                "expected_rallies_3x21": d21.expected_rallies,
                "expected_rallies_3x15": d15.expected_rallies,
                "rallies_saved_pct": (
                    100.0 * (d21.expected_rallies - d15.expected_rallies) / d21.expected_rallies
                ),
            }
        )
    return rows


def bracket_counterfactual_3x15_vs_3x21(
    draw: BracketDraw,
    *,
    states: dict[int, PlayerState],
    contexts: dict[int, PlayerContextState],
    h2h: dict[tuple[int, int], tuple[int, int]],
    bundle: TrainedModelBundle,
    n_sims: int = 50_000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Compare a knockout draw under 3x21 vs 3x15 using paired Common Random Numbers + exact DP."""
    mat_21 = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=bundle.tier2_params,
        tier3_model=bundle.tier3_model_calibrated,
        contexts=contexts,
        h2h_records=h2h,
        model="tier3",
        scoring_format="3x21",
    )
    mat_15 = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=bundle.tier2_params,
        tier3_model=bundle.tier3_model_calibrated,
        contexts=contexts,
        h2h_records=h2h,
        model="tier3",
        scoring_format="3x15",
    )

    # Exact DP comparison
    dp_21 = simulate_bracket_dp(mat_21)
    dp_15 = simulate_bracket_dp(mat_15)

    # Paired Common Random Numbers (CRN) Correlated MC comparison
    rng = np.random.default_rng(seed)
    n = draw.draw_size
    common_z: NDArray[np.float64] = rng.standard_normal((n_sims, n))
    common_u: NDArray[np.float64] = rng.random((n_sims, n - 1))

    mc_21 = simulate_bracket_mc(
        mat_21,
        n_sims=n_sims,
        correlated=True,
        seed=seed,
        common_skill_z=common_z,
        common_uniforms=common_u,
    )
    mc_15 = simulate_bracket_mc(
        mat_15,
        n_sims=n_sims,
        correlated=True,
        seed=seed,
        common_skill_z=common_z,
        common_uniforms=common_u,
    )

    odds15_by_pid = {p.player_id: p for p in mc_15.players}
    top1_21 = mc_21.players[0]
    top1_15 = odds15_by_pid[top1_21.player_id]

    top4_pids = [p.player_id for p in mc_21.players[:4]]
    top4_sum_21 = sum(p.title_prob for p in mc_21.players[:4])
    top4_sum_15 = sum(odds15_by_pid[pid].title_prob for pid in top4_pids)

    shifts: list[dict[str, Any]] = []
    for p21 in mc_21.players:
        p15 = odds15_by_pid[p21.player_id]
        shifts.append(
            {
                "player_id": p21.player_id,
                "name": p21.name,
                "seed": p21.seed,
                "association": p21.association,
                "title_prob_3x21": p21.title_prob,
                "title_prob_3x15": p15.title_prob,
                "title_prob_delta": p15.title_prob - p21.title_prob,
                "title_prob_delta_pp": 100.0 * (p15.title_prob - p21.title_prob),
                "sf_prob_3x21": p21.reach_probs[draw.stage_labels[draw.n_rounds - 2]],
                "sf_prob_3x15": p15.reach_probs[draw.stage_labels[draw.n_rounds - 2]],
            }
        )

    biggest_losers = sorted(shifts, key=lambda x: float(x["title_prob_delta"]))[:5]
    biggest_gainers = sorted(shifts, key=lambda x: -float(x["title_prob_delta"]))[:5]

    r21 = mc_21.expected_tournament_rallies
    r15 = mc_15.expected_tournament_rallies

    return {
        "draw_id": draw.draw_id,
        "tournament_name": draw.name,
        "draw_size": draw.draw_size,
        "n_sims": n_sims,
        "top_favorite": {
            "player_id": top1_21.player_id,
            "name": top1_21.name,
            "title_prob_3x21": top1_21.title_prob,
            "title_prob_3x15": top1_15.title_prob,
            "delta_pp": 100.0 * (top1_15.title_prob - top1_21.title_prob),
            "rel_change_pct": (
                100.0 * (top1_15.title_prob - top1_21.title_prob) / top1_21.title_prob
                if top1_21.title_prob > 0
                else 0.0
            ),
        },
        "top4_combined_title_prob": {
            "players": [p.name for p in mc_21.players[:4]],
            "sum_3x21": top4_sum_21,
            "sum_3x15": top4_sum_15,
            "delta_pp": 100.0 * (top4_sum_15 - top4_sum_21),
        },
        "champion_entropy_bits": {
            "mc_3x21": mc_21.champion_entropy_bits,
            "mc_3x15": mc_15.champion_entropy_bits,
            "mc_delta_bits": mc_15.champion_entropy_bits - mc_21.champion_entropy_bits,
            "mc_rel_gain_pct": (
                100.0
                * (mc_15.champion_entropy_bits - mc_21.champion_entropy_bits)
                / mc_21.champion_entropy_bits
            ),
            "dp_3x21": dp_21.champion_entropy_bits,
            "dp_3x15": dp_15.champion_entropy_bits,
            "dp_delta_bits": dp_15.champion_entropy_bits - dp_21.champion_entropy_bits,
        },
        "expected_tournament_rallies": {
            "total_3x21": r21,
            "total_3x15": r15,
            "saved_rallies": r21 - r15,
            "saved_pct": 100.0 * (r21 - r15) / r21,
        },
        "biggest_title_odds_losers": biggest_losers,
        "biggest_title_odds_gainers": biggest_gainers,
        "top12_player_shifts": shifts[:12],
    }


def run_counterfactual_3x15(
    *,
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    draws_dir: Path = DRAWS_DIR,
    n_sims: int = 50_000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Run full match-level and bracket-level 2027 3x15 vs 3x21 counterfactual analysis."""
    bundle = TrainedModelBundle.load(models_dir / "bwf_ms_model_bundle.pkl")
    df = pd.read_parquet(processed_dir / "ms_matches.parquet")

    # 1. Match-level 2025 holdout p_rally predictions (strictly pre-match)
    ss_res = run_state_space(df, bundle.tier2_params)
    feat_res = extract_prematch_features(
        df,
        ss_res,
        ema_decay=bundle.tier3_model_calibrated.ema_decay,
        kappa_h2h=bundle.tier3_model_calibrated.kappa_h2h,
    )
    p_rally_all = bundle.tier3_model_calibrated.predict_rally_proba(
        feat_res.x, use_temperature=True
    )

    test_mask = (df["split"] == "test").to_numpy()
    elite_mask = df["is_elite"].to_numpy(dtype=bool)

    match_all_2025 = match_level_counterfactual_metrics(p_rally_all[test_mask])
    match_elite_2025 = match_level_counterfactual_metrics(p_rally_all[test_mask & elite_mask])
    sweep_curve = theoretical_sweep_3x15_vs_3x21()

    # 2. Bracket-level counterfactuals on 2025 Paris WC (64) and All England S1000 (32)
    wc_path = draws_dir / "wc_2025_ms.json"
    ae_path = draws_dir / "all_england_2025_ms.json"
    if wc_path.exists() and ae_path.exists():
        wc_draw = BracketDraw.load_json(wc_path)
        ae_draw = BracketDraw.load_json(ae_path)
    else:
        wc_draw, ae_draw = build_canonical_2025_draws(
            raw_dir=raw_dir, processed_dir=processed_dir, draws_dir=draws_dir
        )

    wc_cf = bracket_counterfactual_3x15_vs_3x21(
        wc_draw,
        states=bundle.pre_wc2025_states,
        contexts=bundle.pre_wc2025_contexts,
        h2h=bundle.pre_wc2025_h2h,
        bundle=bundle,
        n_sims=n_sims,
        seed=seed,
    )

    ae_cutoff_ts = pd.Timestamp(ae_draw.date) - pd.Timedelta(days=1)
    pre_ae_df = df.loc[
        (pd.to_datetime(df["match_date"]) <= ae_cutoff_ts)
        & (pd.to_datetime(df["start_date"]) <= ae_cutoff_ts)
    ].reset_index(drop=True)
    ae_ss = run_state_space(pre_ae_df, bundle.tier2_params)
    ae_feat = extract_prematch_features(
        pre_ae_df,
        ae_ss,
        ema_decay=bundle.tier3_model_calibrated.ema_decay,
        kappa_h2h=bundle.tier3_model_calibrated.kappa_h2h,
    )
    ae_cf = bracket_counterfactual_3x15_vs_3x21(
        ae_draw,
        states=ae_ss.final_states,
        contexts=ae_feat.player_contexts,
        h2h=ae_feat.h2h_records,
        bundle=bundle,
        n_sims=n_sims,
        seed=seed + 1,
    )

    report: dict[str, Any] = _sanitize_json(
        {
            "assumptions": {
                "scoring_baseline": {"name": "3x21", "target": 21, "cap": 30},
                "scoring_counterfactual": {"name": "3x15", "target": 15, "cap": 21},
                "ceteris_paribus_caveat": (
                    "Per-rally win probabilities p_ij from the calibrated Tier 3 Markov model "
                    "are held fixed across scoring formats. Potential second-order tactical, "
                    "pacing, or physiological adaptations under 3x15 are not modeled."
                ),
                "variance_reduction": "Paired Common Random Numbers (CRN) across 3x21 and 3x15.",
            },
            "match_level_2025": {
                "all_ms": match_all_2025,
                "elite_ms": match_elite_2025,
            },
            "theoretical_sweep_curve": sweep_curve,
            "brackets": {
                "wc_2025_paris_64": wc_cf,
                "all_england_2025_s1000_32": ae_cf,
            },
        }
    )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "counterfactual_3x15.json"
    out_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report
