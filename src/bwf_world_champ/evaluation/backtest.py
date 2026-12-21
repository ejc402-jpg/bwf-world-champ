"""Zero-leakage 2025 knockout bracket backtests (Paris WC 64-draw & All England S1000 32-draw)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bwf_world_champ.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    METRICS_DIR,
    MODELS_DIR,
    SCORING_3X21,
)
from bwf_world_champ.data.draws import (
    DRAWS_DIR,
    BracketDraw,
    build_canonical_2025_draws,
)
from bwf_world_champ.evaluation.metrics import (
    evaluate_predictions,
    tournament_rps,
)
from bwf_world_champ.models.baselines import run_sequential_elo
from bwf_world_champ.models.meta import (
    MatchupContext,
    PlayerContextState,
    TrainedModelBundle,
    extract_prematch_features,
)
from bwf_world_champ.models.state_space import (
    PlayerState,
    run_state_space,
)
from bwf_world_champ.simulation.bracket import (
    BracketSimulationResult,
    PairwiseModelMatrices,
    PickEmResult,
    build_pairwise_from_custom_probs,
    build_pairwise_matrices,
    simulate_bracket_dp,
    simulate_bracket_mc,
    simulate_bracket_pickem,
)

VICTOR_LAI_CANADA_ID: int = 5006581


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


def _build_tier0_matrices(
    draw: BracketDraw,
    bundle: TrainedModelBundle,
    contexts: dict[int, PlayerContextState],
) -> PairwiseModelMatrices:
    n = draw.draw_size
    p_mat = np.full((n, n), 0.5, dtype=np.float64)
    ranks: list[float | None] = []
    for slot in draw.slots:
        if slot.player_id is None:
            ranks.append(None)
        elif slot.world_rank is not None:
            ranks.append(slot.world_rank)
        else:
            ctx = contexts.get(slot.player_id)
            ranks.append(ctx.latest_rank if ctx is not None else None)

    for i in range(n):
        for j in range(i + 1, n):
            if draw.slots[i].is_bye or draw.slots[j].is_bye:
                continue
            p_ij = bundle.tier0_model.predict_pair(ranks[i], ranks[j])
            p_mat[i, j] = p_ij
            p_mat[j, i] = 1.0 - p_ij
    return build_pairwise_from_custom_probs(
        draw, p_mat, model_name="tier0_bwf_rank", scoring_format="3x21"
    )


def _build_tier1_matrices(
    draw: BracketDraw,
    elo_ratings: dict[int, float],
    *,
    init_rating: float = 1500.0,
    scale: float = 400.0,
) -> PairwiseModelMatrices:
    n = draw.draw_size
    p_mat = np.full((n, n), 0.5, dtype=np.float64)
    ln10_s = math.log(10.0) / scale
    for i in range(n):
        pi = draw.slots[i].player_id
        for j in range(i + 1, n):
            pj = draw.slots[j].player_id
            if pi is None or pj is None:
                continue
            ri = elo_ratings.get(pi, init_rating)
            rj = elo_ratings.get(pj, init_rating)
            diff = (ri - rj) * ln10_s
            p_ij = 1.0 / (1.0 + math.exp(-diff)) if diff >= 0 else math.exp(diff) / (
                1.0 + math.exp(diff)
            )
            p_mat[i, j] = p_ij
            p_mat[j, i] = 1.0 - p_ij
    return build_pairwise_from_custom_probs(
        draw, p_mat, model_name="tier1_sequential_elo", scoring_format="3x21"
    )


def _evaluate_bracket_prediction(
    draw: BracketDraw,
    sim: BracketSimulationResult,
    pickem: PickEmResult,
    matrices: PairwiseModelMatrices,
) -> dict[str, Any]:
    """Compute Tournament RPS, Champion LL, Top-4/Top-8 Recall, and Pick-'Em Accuracy."""
    if draw.actual_finishes is None:
        raise ValueError(f"Draw {draw.draw_id!r} lacks actual_finishes for backtesting.")

    n_rounds = draw.n_rounds
    labels = draw.stage_labels
    finishes = draw.actual_finishes

    rps_values: list[float] = []
    for p in sim.players:
        act = finishes.get(p.player_id)
        if act is not None:
            rps_values.append(tournament_rps(p.finish_probs, act))
    mean_rps = float(np.mean(rps_values))

    champ_id = next(pid for pid, fin in finishes.items() if fin == n_rounds)
    ru_id = next(pid for pid, fin in finishes.items() if fin == n_rounds - 1)
    sf_actual = {pid for pid, fin in finishes.items() if fin >= n_rounds - 2}
    qf_actual = {pid for pid, fin in finishes.items() if fin >= n_rounds - 3}

    champ_odds = sim.player_by_id(champ_id)
    ru_odds = sim.player_by_id(ru_id)
    champ_p = champ_odds.title_prob if champ_odds is not None else 0.0
    ru_final_p = (
        ru_odds.reach_probs[labels[n_rounds - 1]] if ru_odds is not None else 0.0
    )
    ru_title_p = ru_odds.title_prob if ru_odds is not None else 0.0

    sf_label = labels[n_rounds - 2]
    qf_label = labels[n_rounds - 3]
    top4_pred = {
        p.player_id
        for p in sorted(sim.players, key=lambda x: -x.reach_probs[sf_label])[:4]
    }
    top8_pred = {
        p.player_id
        for p in sorted(sim.players, key=lambda x: -x.reach_probs[qf_label])[:8]
    }
    top4_recall = len(top4_pred & sf_actual) / max(1, len(sf_actual))
    top8_recall = len(top8_pred & qf_actual) / max(1, len(qf_actual))

    # Bracket Pick-'Em winner accuracy across round-by-round bracket nodes
    actual_winners_by_round: dict[int, set[int]] = {}
    if draw.actual_matches is not None:
        for am in draw.actual_matches:
            actual_winners_by_round.setdefault(am.round_index, set()).add(am.winner_id)
    pickem_correct = sum(
        1
        for pm in pickem.matches
        if pm.predicted_winner_id in actual_winners_by_round.get(pm.round_index, set())
    )
    pickem_bracket_acc = pickem_correct / max(1, len(pickem.matches))

    # Direct pre-tournament match-level evaluation on actual played pairings
    slot_by_pid = {
        s.player_id: s.slot_index for s in draw.slots if s.player_id is not None
    }
    y_actual: list[int] = []
    p_actual: list[float] = []
    if draw.actual_matches is not None:
        for am in draw.actual_matches:
            if am.score_format not in (None, "BWF21"):
                continue
            ia = slot_by_pid[min(am.winner_id, am.loser_id)]
            ib = slot_by_pid[max(am.winner_id, am.loser_id)]
            y_actual.append(1 if am.winner_id == min(am.winner_id, am.loser_id) else 0)
            p_actual.append(float(matrices.p_match[ia, ib]))

    direct_match_metrics = (
        evaluate_predictions(y_actual, p_actual) if y_actual else {}
    )

    return {
        "mode": sim.mode,
        "mean_tournament_rps": mean_rps,
        "champion_entropy_bits": sim.champion_entropy_bits,
        "actual_champion": {
            "player_id": champ_id,
            "name": champ_odds.name if champ_odds is not None else str(champ_id),
            "predicted_title_prob": champ_p,
            "title_log_likelihood": math.log(max(champ_p, 1e-12)),
            "predicted_rank": (
                next(i + 1 for i, p in enumerate(sim.players) if p.player_id == champ_id)
                if champ_odds is not None
                else None
            ),
        },
        "actual_runner_up": {
            "player_id": ru_id,
            "name": ru_odds.name if ru_odds is not None else str(ru_id),
            "predicted_final_prob": ru_final_p,
            "predicted_title_prob": ru_title_p,
        },
        "top4_sf_recall": top4_recall,
        "top8_qf_recall": top8_recall,
        "pickem_predicted_champion": pickem.champion_name,
        "pickem_predicted_runner_up": pickem.runner_up_name,
        "pickem_bracket_match_accuracy": pickem_bracket_acc,
        "pickem_correct_advancements": pickem_correct,
        "pickem_total_matches": len(pickem.matches),
        "actual_pairings_pre_tournament_metrics": direct_match_metrics,
        "top_10_title_contenders": [
            {
                "player_id": p.player_id,
                "name": p.name,
                "seed": p.seed,
                "association": p.association,
                "mu": p.mu,
                "sigma": p.sigma,
                "title_prob": p.title_prob,
                "final_prob": p.reach_probs[labels[n_rounds - 1]],
                "sf_prob": p.reach_probs[labels[n_rounds - 2]],
                "qf_prob": p.reach_probs[labels[n_rounds - 3]],
                "actual_finish": labels[finishes[p.player_id]]
                if p.player_id in finishes
                else None,
            }
            for p in sim.players[:10]
        ],
    }


def _build_victor_lai_case_study(
    wc_draw: BracketDraw,
    bundle: TrainedModelBundle,
    tier3_dp: BracketSimulationResult,
    tier3_mc: BracketSimulationResult,
) -> dict[str, Any]:
    """Extract Victor Lai's pre-Paris state, round odds, and match-by-match bronze run."""
    pid = VICTOR_LAI_CANADA_ID
    slot = next((s for s in wc_draw.slots if s.player_id == pid), None)
    if slot is None:
        return {"error": f"Victor Lai (player_id={pid}) not found in {wc_draw.draw_id}"}

    pre_state = bundle.pre_wc2025_states.get(pid)
    pre_ctx = bundle.pre_wc2025_contexts.get(pid)
    dp_odds = tier3_dp.player_by_id(pid)
    mc_odds = tier3_mc.player_by_id(pid)

    match_day = int(
        np.asarray(pd.Timestamp(wc_draw.date).to_numpy(), dtype="datetime64[D]").astype(np.int64)
    )
    name_map = {s.player_id: s.name for s in wc_draw.slots if s.player_id is not None}
    rank_map = {s.player_id: s.world_rank for s in wc_draw.slots if s.player_id is not None}

    run_matches: list[dict[str, Any]] = []
    cum_prob_to_sf = 1.0
    if wc_draw.actual_matches is not None and pre_state is not None:
        for am in wc_draw.actual_matches:
            if am.winner_id != pid and am.loser_id != pid:
                continue
            opp_id = am.loser_id if am.winner_id == pid else am.winner_id
            opp_state = bundle.pre_wc2025_states.get(opp_id)
            opp_ctx = bundle.pre_wc2025_contexts.get(opp_id)
            if opp_state is None:
                continue
            # H2H strictly before WC 2025
            if pid < opp_id:
                wa, wb = bundle.pre_wc2025_h2h.get((pid, opp_id), (0, 0))
            else:
                wb, wa = bundle.pre_wc2025_h2h.get((opp_id, pid), (0, 0))
            mc_ctx = MatchupContext(
                match_ordinal_day=match_day,
                h2h_wins_a=wa,
                h2h_wins_b=wb,
                is_home_a=False,
                is_home_b=(
                    opp_ctx is not None and opp_ctx.association == "France"
                ),
            )
            pred = bundle.tier3_model_calibrated.predict_matchup(
                pre_state,
                opp_state,
                ctx_a=pre_ctx,
                ctx_b=opp_ctx,
                context=mc_ctx,
                scoring=SCORING_3X21,
            )
            won = am.winner_id == pid
            if won:
                cum_prob_to_sf *= pred.p_win
            run_matches.append(
                {
                    "round": am.round_name,
                    "opponent_id": opp_id,
                    "opponent_name": name_map.get(opp_id, str(opp_id)),
                    "opponent_world_rank": rank_map.get(opp_id),
                    "opponent_mu": opp_state.mu,
                    "opponent_sigma": opp_state.sigma,
                    "victor_lai_pre_match_win_prob": pred.p_win,
                    "victor_lai_90_ci": [pred.p_win_ci_low, pred.p_win_ci_high],
                    "actual_result": "WIN" if won else "LOSS",
                    "score": am.score,
                }
            )

    return {
        "player_id": pid,
        "name": slot.name,
        "association": slot.association,
        "pre_tournament_world_rank": slot.world_rank,
        "pre_tournament_state_2025_08_24": {
            "mu": pre_state.mu if pre_state is not None else None,
            "sigma": pre_state.sigma if pre_state is not None else None,
            "n_matches_prior": pre_state.n_matches if pre_state is not None else 0,
            "ema_point_share": pre_ctx.ema_point_share if pre_ctx is not None else None,
        },
        "predicted_reach_probs_dp": dp_odds.reach_probs if dp_odds is not None else None,
        "predicted_reach_probs_mc_correlated": (
            mc_odds.reach_probs if mc_odds is not None else None
        ),
        "actual_finish": "SF (Bronze Medal)",
        "product_of_pre_match_upset_probs_to_sf": cum_prob_to_sf,
        "match_by_match_run": run_matches,
    }


def _run_single_tournament_backtest(
    draw: BracketDraw,
    *,
    bundle: TrainedModelBundle,
    states: dict[int, PlayerState],
    contexts: dict[int, PlayerContextState],
    h2h: dict[tuple[int, int], tuple[int, int]],
    tier1_ratings: dict[int, float],
    snapshot_cutoff: str,
    n_sims: int = 50_000,
    seed: int = 2025,
) -> tuple[dict[str, Any], BracketSimulationResult, BracketSimulationResult]:
    """Evaluate Tiers 0-3 on a single historical draw with zero leakage."""
    mat_t0 = _build_tier0_matrices(draw, bundle, contexts)
    mat_t1 = _build_tier1_matrices(draw, tier1_ratings)
    mat_t2 = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=bundle.tier2_params,
        contexts=contexts,
        h2h_records=h2h,
        model="tier2",
        scoring_format="3x21",
    )
    mat_t3 = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=bundle.tier2_params,
        tier3_model=bundle.tier3_model_calibrated,
        contexts=contexts,
        h2h_records=h2h,
        model="tier3",
        scoring_format="3x21",
    )

    t0_dp = simulate_bracket_dp(mat_t0)
    t1_dp = simulate_bracket_dp(mat_t1)
    t2_dp = simulate_bracket_dp(mat_t2)
    t2_mc = simulate_bracket_mc(mat_t2, n_sims=n_sims, correlated=True, seed=seed)
    t3_dp = simulate_bracket_dp(mat_t3)
    t3_mc = simulate_bracket_mc(mat_t3, n_sims=n_sims, correlated=True, seed=seed)

    result = {
        "draw_id": draw.draw_id,
        "tournament_id": draw.tournament_id,
        "tournament_name": draw.name,
        "tier": draw.tier,
        "start_date": draw.date,
        "snapshot_cutoff": snapshot_cutoff,
        "draw_size": draw.draw_size,
        "n_byes": draw.n_byes,
        "models": {
            "tier0_bwf_rank_dp": _evaluate_bracket_prediction(
                draw, t0_dp, simulate_bracket_pickem(mat_t0), mat_t0
            ),
            "tier1_sequential_elo_dp": _evaluate_bracket_prediction(
                draw, t1_dp, simulate_bracket_pickem(mat_t1), mat_t1
            ),
            "tier2_state_space_dp": _evaluate_bracket_prediction(
                draw, t2_dp, simulate_bracket_pickem(mat_t2), mat_t2
            ),
            "tier2_state_space_mc": _evaluate_bracket_prediction(
                draw, t2_mc, simulate_bracket_pickem(mat_t2), mat_t2
            ),
            "tier3_markov_meta_dp": _evaluate_bracket_prediction(
                draw, t3_dp, simulate_bracket_pickem(mat_t3), mat_t3
            ),
            "tier3_markov_meta_mc": _evaluate_bracket_prediction(
                draw, t3_mc, simulate_bracket_pickem(mat_t3), mat_t3
            ),
        },
    }
    return result, t3_dp, t3_mc


def run_bracket_backtests(
    *,
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    draws_dir: Path = DRAWS_DIR,
    n_sims: int = 50_000,
    seed: int = 2025,
) -> dict[str, Any]:
    """Run zero-leakage 2025 Paris WC (64-draw) and All England S1000 (32-draw) backtests."""
    wc_path = draws_dir / "wc_2025_ms.json"
    ae_path = draws_dir / "all_england_2025_ms.json"
    if wc_path.exists() and ae_path.exists():
        wc_draw = BracketDraw.load_json(wc_path)
        ae_draw = BracketDraw.load_json(ae_path)
    else:
        wc_draw, ae_draw = build_canonical_2025_draws(
            raw_dir=raw_dir, processed_dir=processed_dir, draws_dir=draws_dir
        )

    bundle = TrainedModelBundle.load(models_dir / "bwf_ms_model_bundle.pkl")
    df = pd.read_parquet(processed_dir / "ms_matches.parquet")

    # 1. Pre-WC 2025 Tier 1 Elo snapshot (strictly <= 2025-08-24)
    wc_cutoff_ts = pd.Timestamp(bundle.pre_wc2025_cutoff)
    pre_wc_df = df.loc[
        (pd.to_datetime(df["match_date"]) <= wc_cutoff_ts)
        & (pd.to_datetime(df["start_date"]) <= wc_cutoff_ts)
    ].reset_index(drop=True)
    wc_tier1_res = run_sequential_elo(
        pre_wc_df,
        base_k=bundle.tier1_base_k,
        use_tier_weights=bundle.tier1_use_tier_weights,
    )

    wc_report, wc_t3_dp, wc_t3_mc = _run_single_tournament_backtest(
        wc_draw,
        bundle=bundle,
        states=bundle.pre_wc2025_states,
        contexts=bundle.pre_wc2025_contexts,
        h2h=bundle.pre_wc2025_h2h,
        tier1_ratings=wc_tier1_res.final_ratings,
        snapshot_cutoff=bundle.pre_wc2025_cutoff,
        n_sims=n_sims,
        seed=seed,
    )
    wc_report["victor_lai_case_study"] = _build_victor_lai_case_study(
        wc_draw, bundle, wc_t3_dp, wc_t3_mc
    )

    # 2. Pre-All England 2025 snapshot (strictly <= day before start_date)
    ae_cutoff_ts = pd.Timestamp(ae_draw.date) - pd.Timedelta(days=1)
    ae_cutoff_str = ae_cutoff_ts.strftime("%Y-%m-%d")
    pre_ae_df = df.loc[
        (pd.to_datetime(df["match_date"]) <= ae_cutoff_ts)
        & (pd.to_datetime(df["start_date"]) <= ae_cutoff_ts)
    ].reset_index(drop=True)
    ae_tier1_res = run_sequential_elo(
        pre_ae_df,
        base_k=bundle.tier1_base_k,
        use_tier_weights=bundle.tier1_use_tier_weights,
    )
    ae_tier2_res = run_state_space(pre_ae_df, bundle.tier2_params)
    ae_feat_res = extract_prematch_features(
        pre_ae_df,
        ae_tier2_res,
        ema_decay=bundle.tier3_model_calibrated.ema_decay,
        kappa_h2h=bundle.tier3_model_calibrated.kappa_h2h,
    )

    ae_report, _, _ = _run_single_tournament_backtest(
        ae_draw,
        bundle=bundle,
        states=ae_tier2_res.final_states,
        contexts=ae_feat_res.player_contexts,
        h2h=ae_feat_res.h2h_records,
        tier1_ratings=ae_tier1_res.final_ratings,
        snapshot_cutoff=ae_cutoff_str,
        n_sims=n_sims,
        seed=seed + 1,
    )

    report: dict[str, Any] = _sanitize_json(
        {
            "protocol": {
                "n_sims": n_sims,
                "seed": seed,
                "zero_leakage_note": (
                    "Every tournament backtest strictly freezes all player ratings, H2H, "
                    "and contextual features on the day prior to tournament start_date."
                ),
            },
            "wc_2025_paris": wc_report,
            "all_england_2025_s1000": ae_report,
        }
    )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "bracket_backtest_2025.json"
    out_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report
