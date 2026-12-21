"""Compact static JSON exporter for the zero-backend Astro Matchup & Bracket Simulator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bwf_world_champ.config import (
    DATA_PROCESSED_DIR,
    HOST_COUNTRY_TO_ASSOCIATIONS,
    MODELS_DIR,
    SCORING_3X15,
    SCORING_3X21,
    TIER_GROUP,
    WEB_EXPORT_DIR,
)
from bwf_world_champ.data.draws import DRAWS_DIR, BracketDraw
from bwf_world_champ.models.markov import match_outcome_probs
from bwf_world_champ.models.meta import (
    MatchupContext,
    PlayerContextState,
    TrainedModelBundle,
    extract_prematch_features,
)
from bwf_world_champ.models.state_space import (
    TIER_DEBUT_OFFSETS,
    PlayerState,
    cold_start_player_state,
    run_state_space,
)

SHI_YU_QI_ID: int = 5037682
KUNLAVUT_VITIDSARN_ID: int = 5032471
VICTOR_LAI_ID: int = 5006581


def _r4(val: float | None) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return round(float(val), 4)


def _r6(val: float | None) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return round(float(val), 6)


def _date_to_ordinal(date_str: str) -> int:
    arr = np.asarray(pd.Timestamp(date_str).to_numpy(), dtype="datetime64[D]")
    return int(arr.astype(np.int64))


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _build_golden_checks(bundle: TrainedModelBundle) -> list[dict[str, Any]]:
    """Build 5 exact Python reference checks for TypeScript client numerical parity (<1e-6)."""
    model = bundle.tier3_model_calibrated
    states = bundle.latest_2025_states
    contexts = bundle.latest_2025_contexts
    h2h = bundle.latest_2025_h2h
    directory = bundle.player_directory

    def _h2h(pa: int, pb: int) -> tuple[int, int]:
        if pa < pb:
            return h2h.get((pa, pb), (0, 0))
        wb, wa = h2h.get((pb, pa), (0, 0))
        return wa, wb

    def _pair_check(
        check_id: str,
        st_a: PlayerState,
        st_b: PlayerState,
        ctx_a: PlayerContextState | None,
        ctx_b: PlayerContextState | None,
        name_a: str,
        name_b: str,
        wa: int,
        wb: int,
        scoring: tuple[int, int],
        scoring_name: str,
    ) -> dict[str, Any]:
        pred = model.predict_matchup(
            st_a,
            st_b,
            ctx_a=ctx_a,
            ctx_b=ctx_b,
            context=MatchupContext(h2h_wins_a=wa, h2h_wins_b=wb),
            scoring=scoring,
        )
        d = pred.distribution
        return {
            "id": check_id,
            "type": "matchup",
            "player_a_id": st_a.player_id,
            "player_a_name": name_a,
            "player_b_id": st_b.player_id,
            "player_b_name": name_b,
            "h2h": [wa, wb],
            "scoring": scoring_name,
            "cold_start_tag": pred.cold_start_tag,
            "feature_vector": {k: round(float(v), 10) for k, v in pred.feature_vector.items()},
            "p_rally": round(float(pred.p_rally), 10),
            "p_win": round(float(pred.p_win), 10),
            "p_win_ci_low": round(float(pred.p_win_ci_low), 10),
            "p_win_ci_high": round(float(pred.p_win_ci_high), 10),
            "p_2_0": round(float(d.p_2_0), 10),
            "p_2_1": round(float(d.p_2_1), 10),
            "p_1_2": round(float(d.p_1_2), 10),
            "p_0_2": round(float(d.p_0_2), 10),
            "p_three_sets": round(float(d.p_three_sets), 10),
            "expected_rallies": round(float(d.expected_rallies), 10),
        }

    checks: list[dict[str, Any]] = []

    # 1 & 2. SHI Yu Qi vs Kunlavut VITIDSARN under 3x21 and 3x15
    if SHI_YU_QI_ID in states and KUNLAVUT_VITIDSARN_ID in states:
        wa, wb = _h2h(SHI_YU_QI_ID, KUNLAVUT_VITIDSARN_ID)
        name_shi = str(directory.get(SHI_YU_QI_ID, {}).get("name", "SHI Yu Qi"))
        name_kun = str(directory.get(KUNLAVUT_VITIDSARN_ID, {}).get("name", "Kunlavut VITIDSARN"))
        checks.append(
            _pair_check(
                "shi_vs_vitidsarn_3x21",
                states[SHI_YU_QI_ID],
                states[KUNLAVUT_VITIDSARN_ID],
                contexts.get(SHI_YU_QI_ID),
                contexts.get(KUNLAVUT_VITIDSARN_ID),
                name_shi,
                name_kun,
                wa,
                wb,
                SCORING_3X21,
                "3x21",
            )
        )
        checks.append(
            _pair_check(
                "shi_vs_vitidsarn_3x15",
                states[SHI_YU_QI_ID],
                states[KUNLAVUT_VITIDSARN_ID],
                contexts.get(SHI_YU_QI_ID),
                contexts.get(KUNLAVUT_VITIDSARN_ID),
                name_shi,
                name_kun,
                wa,
                wb,
                SCORING_3X15,
                "3x15",
            )
        )

    # 3. Asymmetric mismatch: SHI Yu Qi vs Victor LAI under 3x21
    if SHI_YU_QI_ID in states and VICTOR_LAI_ID in states:
        wa, wb = _h2h(SHI_YU_QI_ID, VICTOR_LAI_ID)
        name_shi = str(directory.get(SHI_YU_QI_ID, {}).get("name", "SHI Yu Qi"))
        name_lai = str(directory.get(VICTOR_LAI_ID, {}).get("name", "Victor LAI"))
        checks.append(
            _pair_check(
                "asymmetric_shi_vs_victor_lai_3x21",
                states[SHI_YU_QI_ID],
                states[VICTOR_LAI_ID],
                contexts.get(SHI_YU_QI_ID),
                contexts.get(VICTOR_LAI_ID),
                name_shi,
                name_lai,
                wa,
                wb,
                SCORING_3X21,
                "3x21",
            )
        )

    # 4. Cold-start S1000 debutant check
    if SHI_YU_QI_ID in states:
        cold_debut = cold_start_player_state(-1, bundle.tier2_params, ranking_level="S1000")
        name_shi = str(directory.get(SHI_YU_QI_ID, {}).get("name", "SHI Yu Qi"))
        checks.append(
            _pair_check(
                "cold_start_s1000_debutant_3x21",
                states[SHI_YU_QI_ID],
                cold_debut,
                contexts.get(SHI_YU_QI_ID),
                None,
                name_shi,
                "Cold-Start S1000 Debutant",
                0,
                0,
                SCORING_3X21,
                "3x21",
            )
        )

    # 5. Exact Markov verification at p = 0.55 under both 3x21 and 3x15
    d21 = match_outcome_probs(0.55, *SCORING_3X21)
    d15 = match_outcome_probs(0.55, *SCORING_3X15)
    checks.append(
        {
            "id": "markov_exact_p055",
            "type": "markov",
            "p_rally": 0.55,
            "3x21": {
                "p_game": round(float(d21.p_game), 10),
                "p_win": round(float(d21.p_win), 10),
                "p_2_0": round(float(d21.p_2_0), 10),
                "p_2_1": round(float(d21.p_2_1), 10),
                "p_three_sets": round(float(d21.p_three_sets), 10),
                "expected_game_rallies": round(float(d21.expected_game_rallies), 10),
                "expected_rallies": round(float(d21.expected_rallies), 10),
            },
            "3x15": {
                "p_game": round(float(d15.p_game), 10),
                "p_win": round(float(d15.p_win), 10),
                "p_2_0": round(float(d15.p_2_0), 10),
                "p_2_1": round(float(d15.p_2_1), 10),
                "p_three_sets": round(float(d15.p_three_sets), 10),
                "expected_game_rallies": round(float(d15.expected_game_rallies), 10),
                "expected_rallies": round(float(d15.expected_rallies), 10),
            },
        }
    )
    return checks


def _compact_preset_draw(
    draw: BracketDraw,
    *,
    cutoff_date: str,
    pre_states: dict[int, PlayerState],
    pre_contexts: dict[int, PlayerContextState],
    pre_h2h: dict[tuple[int, int], tuple[int, int]],
    tier2_params: Any,
) -> dict[str, Any]:
    draw_pids = {s.player_id for s in draw.slots if s.player_id is not None}
    compact_slots: list[dict[str, Any] | None] = []
    for s in draw.slots:
        if s.player_id is None:
            compact_slots.append(None)
        else:
            compact_slots.append(
                {
                    "slot": s.slot_index,
                    "id": s.player_id,
                    "name": s.name,
                    "seed": s.seed,
                    "assoc": s.association,
                    "rank": int(s.world_rank) if s.world_rank is not None else None,
                }
            )

    pre_snap: dict[str, dict[str, Any]] = {}
    for pid in sorted(draw_pids):
        st = pre_states.get(pid)
        if st is None:
            st = cold_start_player_state(pid, tier2_params, ranking_level=draw.tier)
        ctx = pre_contexts.get(pid)
        pre_snap[str(pid)] = {
            "mu": _r4(st.mu),
            "sigma": _r4(st.sigma),
            "recent_ps": _r4(ctx.ema_point_share if ctx is not None else 0.50),
            "age": _r4(ctx.age_years) if (ctx is not None and ctx.age_years is not None) else None,
            "n_matches": int(st.n_matches),
            "last_day": st.last_match_ordinal,
        }

    pre_h2h_compact: dict[str, list[int]] = {}
    for (p1, p2), (w1, w2) in pre_h2h.items():
        if p1 in draw_pids and p2 in draw_pids and (w1 + w2) > 0:
            pre_h2h_compact[f"{p1}:{p2}"] = [int(w1), int(w2)]

    return {
        "draw_id": draw.draw_id,
        "name": draw.name,
        "tier": draw.tier,
        "country": draw.country,
        "date": draw.date,
        "cutoff_date": cutoff_date,
        "draw_size": draw.draw_size,
        "scoring_format": draw.scoring_format,
        "stage_labels": list(draw.stage_labels),
        "slots": compact_slots,
        "actual_finishes": (
            {str(k): int(v) for k, v in draw.actual_finishes.items()}
            if draw.actual_finishes is not None
            else None
        ),
        "pre_tournament_states": pre_snap,
        "pre_tournament_h2h": pre_h2h_compact,
    }


def build_web_simulator_payload(
    *,
    bundle: TrainedModelBundle,
    wc_draw: BracketDraw,
    ae_draw: BracketDraw,
    ae_pre_states: dict[int, PlayerState],
    ae_pre_contexts: dict[int, PlayerContextState],
    ae_pre_h2h: dict[tuple[int, int], tuple[int, int]],
    ae_cutoff_date: str,
    top_n_active: int = 150,
    active_since_date: str = "2024-01-01",
) -> dict[str, Any]:
    """Assemble the compact static JSON payload for client-side Astro simulation."""
    active_cutoff_ord = _date_to_ordinal(active_since_date)
    latest_states = bundle.latest_2025_states
    latest_contexts = bundle.latest_2025_contexts
    directory = bundle.player_directory

    # Select top_n_active recent MS players by latest mu + guarantee all preset draw entrants
    active_candidates = [
        (st.mu, pid)
        for pid, st in latest_states.items()
        if st.last_match_ordinal is not None
        and st.last_match_ordinal >= active_cutoff_ord
        and st.n_matches >= 5
    ]
    active_candidates.sort(key=lambda item: -item[0])
    selected_pids: set[int] = {pid for _, pid in active_candidates[:top_n_active]}

    for draw in (wc_draw, ae_draw):
        for slot in draw.slots:
            if slot.player_id is not None:
                selected_pids.add(slot.player_id)

    # Sort exported players by latest mu descending
    sorted_pids = sorted(
        selected_pids,
        key=lambda pid: -(
            latest_states[pid].mu if pid in latest_states else -999.0
        ),
    )

    latest_max_ord = max(
        (
            st.last_match_ordinal
            for st in latest_states.values()
            if st.last_match_ordinal is not None
        ),
        default=_date_to_ordinal("2025-12-31"),
    )
    latest_date_str = str(np.datetime64(latest_max_ord, "D"))

    players_list: list[dict[str, Any]] = []
    for pid in sorted_pids:
        st = latest_states.get(pid)
        if st is None:
            st = cold_start_player_state(pid, bundle.tier2_params, ranking_level="IC")
        ctx = latest_contexts.get(pid)
        info = directory.get(pid, {})
        rank_val = ctx.latest_rank if ctx is not None else info.get("latest_rank")
        rank_clean = (
            int(rank_val)
            if (rank_val is not None and not math.isnan(float(rank_val)))
            else None
        )
        age_clean = (
            _r4(ctx.age_years) if (ctx is not None and ctx.age_years is not None) else None
        )
        players_list.append(
            {
                "id": int(pid),
                "name": str(info.get("name", f"Player {pid}")),
                "assoc": info.get("association") or (ctx.association if ctx else None),
                "rank": rank_clean,
                "mu": _r4(st.mu),
                "sigma": _r4(st.sigma),
                "recent_ps": _r4(ctx.ema_point_share if ctx is not None else 0.50),
                "age": age_clean,
                "n_matches": int(st.n_matches),
                "last_day": st.last_match_ordinal,
            }
        )

    # Export career H2H among exported players with >= 1 MS meeting
    h2h_compact: dict[str, list[int]] = {}
    for (p1, p2), (w1, w2) in bundle.latest_2025_h2h.items():
        if p1 in selected_pids and p2 in selected_pids and (w1 + w2) > 0:
            h2h_compact[f"{p1}:{p2}"] = [int(w1), int(w2)]

    meta = bundle.tier3_model_calibrated
    ss_params = bundle.tier2_params

    payload: dict[str, Any] = _sanitize_json(
        {
            "metadata": {
                "schema_version": "1.0",
                "dataset": (
                    "Sun & Zhang, Nature Scientific Data (doi:10.7910/DVN/RSAYV5, 2006-2025)"
                ),
                "cutoffs": {
                    "latest_2025": latest_date_str,
                    "pre_wc2025": bundle.pre_wc2025_cutoff,
                    "pre_all_england_2025": ae_cutoff_date,
                },
                "scoring_presets": {
                    "3x21": list(SCORING_3X21),
                    "3x15": list(SCORING_3X15),
                },
                "n_players": len(players_list),
                "n_h2h_pairs": len(h2h_compact),
            },
            "model": {
                "feature_names": list(meta.feature_names),
                "weights_raw": [_r6(float(w)) for w in meta.weights_raw],
                "temperature_2024": _r6(meta.temperature),
                "kappa_h2h": _r6(meta.kappa_h2h),
                "ema_decay": _r6(meta.ema_decay),
                "beta": _r6(ss_params.beta),
                "sigma_max": _r6(ss_params.sigma_max),
                "sigma_min": _r6(ss_params.sigma_min),
                "tau_drift": _r6(ss_params.tau_drift),
                "tier_prior_scale": _r6(ss_params.tier_prior_scale),
                "tier_group": dict(TIER_GROUP),
                "tier_debut_offsets": {k: _r4(v) for k, v in TIER_DEBUT_OFFSETS.items()},
                "host_country_to_associations": {
                    k: sorted(v) for k, v in HOST_COUNTRY_TO_ASSOCIATIONS.items()
                },
            },
            "golden_checks": _build_golden_checks(bundle),
            "players": players_list,
            "h2h": h2h_compact,
            "preset_draws": {
                "wc_2025_ms": _compact_preset_draw(
                    wc_draw,
                    cutoff_date=bundle.pre_wc2025_cutoff,
                    pre_states=bundle.pre_wc2025_states,
                    pre_contexts=bundle.pre_wc2025_contexts,
                    pre_h2h=bundle.pre_wc2025_h2h,
                    tier2_params=ss_params,
                ),
                "all_england_2025_ms": _compact_preset_draw(
                    ae_draw,
                    cutoff_date=ae_cutoff_date,
                    pre_states=ae_pre_states,
                    pre_contexts=ae_pre_contexts,
                    pre_h2h=ae_pre_h2h,
                    tier2_params=ss_params,
                ),
            },
        }
    )
    return payload


def export_web_simulator_data(
    *,
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    draws_dir: Path = DRAWS_DIR,
    web_export_dir: Path = WEB_EXPORT_DIR,
    top_n_active: int = 150,
) -> tuple[Path, dict[str, Any]]:
    """Build and write compact artifacts/web/bwf_ms_simulator_data.json (<= 200 KB)."""
    bundle = TrainedModelBundle.load(models_dir / "bwf_ms_model_bundle.pkl")
    wc_draw = BracketDraw.load_json(draws_dir / "wc_2025_ms.json")
    ae_draw = BracketDraw.load_json(draws_dir / "all_england_2025_ms.json")

    # Compute strictly frozen pre-All England 2025 snapshot
    df = pd.read_parquet(processed_dir / "ms_matches.parquet")
    ae_cutoff_ts = pd.Timestamp(ae_draw.date) - pd.Timedelta(days=1)
    ae_cutoff_str = ae_cutoff_ts.strftime("%Y-%m-%d")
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

    payload = build_web_simulator_payload(
        bundle=bundle,
        wc_draw=wc_draw,
        ae_draw=ae_draw,
        ae_pre_states=ae_ss.final_states,
        ae_pre_contexts=ae_feat.player_contexts,
        ae_pre_h2h=ae_feat.h2h_records,
        ae_cutoff_date=ae_cutoff_str,
        top_n_active=top_n_active,
    )

    web_export_dir.mkdir(parents=True, exist_ok=True)
    out_path = web_export_dir / "bwf_ms_simulator_data.json"
    serialized = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    out_path.write_text(serialized, encoding="utf-8")
    return out_path, payload
