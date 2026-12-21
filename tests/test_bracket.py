"""Unit tests for the tournament-agnostic single-elimination bracket engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bwf_world_champ.data.draws import BracketDraw, DrawSlot
from bwf_world_champ.models.meta import FEATURE_NAMES, MarkovMetaModel
from bwf_world_champ.models.state_space import PlayerState, StateSpaceParams
from bwf_world_champ.simulation.bracket import (
    build_pairwise_from_custom_probs,
    build_pairwise_matrices,
    simulate_bracket_dp,
    simulate_bracket_mc,
    simulate_bracket_pickem,
)


def _make_synthetic_draw(
    draw_size: int,
    *,
    bye_slots: tuple[int, ...] = (),
    tier: str = "S1000",
) -> BracketDraw:
    slots: list[DrawSlot] = []
    for i in range(draw_size):
        if i in bye_slots:
            slots.append(DrawSlot(slot_index=i, player_id=None, name=None))
        else:
            slots.append(
                DrawSlot(
                    slot_index=i,
                    player_id=1000 + i,
                    name=f"Player {i}",
                    seed=(i + 1) if i < 4 else None,
                    association="Denmark" if i % 2 == 0 else "China",
                )
            )
    return BracketDraw(
        draw_id=f"synthetic_{draw_size}",
        name=f"Synthetic Open ({draw_size})",
        tier=tier,
        date="2025-09-01",
        draw_size=draw_size,
        scoring_format="3x21",
        slots=tuple(slots),
    )


def _synthetic_meta_model() -> MarkovMetaModel:
    w_raw = np.array([0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    scales = np.ones(len(FEATURE_NAMES), dtype=np.float64)
    return MarkovMetaModel(
        weights_raw=w_raw,
        weights_standardized=w_raw.copy(),
        feature_scales=scales,
        feature_names=FEATURE_NAMES,
        l2_reg=1e-3,
        kappa_h2h=2.0,
        ema_decay=0.85,
        temperature=1.0,
        state_space_params=StateSpaceParams(beta=1.0, sigma_max=1.5, sigma_min=0.2, tau_drift=0.0),
    )


def _synthetic_states(
    draw: BracketDraw,
    *,
    spread: float = 1.6,
    sigma: float = 0.25,
) -> dict[int, PlayerState]:
    states: dict[int, PlayerState] = {}
    real_slots = [s for s in draw.slots if s.player_id is not None]
    mus = np.linspace(spread, -spread, len(real_slots))
    for slot, mu in zip(real_slots, mus, strict=True):
        assert slot.player_id is not None
        states[slot.player_id] = PlayerState(
            player_id=slot.player_id,
            mu=float(mu),
            sigma=float(sigma),
            last_match_ordinal=20_300,
            n_matches=40,
        )
    return states


@pytest.mark.parametrize(
    ("draw_size", "bye_slots"),
    [
        (8, ()),
        (8, (1, 5)),
        (16, (3,)),
        (32, (1, 17)),
        (64, (1,)),
    ],
)
def test_probability_conservation_invariants_dp_and_mc(
    draw_size: int,
    bye_slots: tuple[int, ...],
) -> None:
    draw = _make_synthetic_draw(draw_size, bye_slots=bye_slots)
    model = _synthetic_meta_model()
    states = _synthetic_states(draw)
    mat = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=model.state_space_params,
        tier3_model=model,
        model="tier3",
        scoring_format="3x21",
    )

    dp = simulate_bracket_dp(mat)
    mc = simulate_bracket_mc(mat, n_sims=10_000, correlated=True, seed=77)
    n_rounds = draw.n_rounds

    # Exact DP invariants: sum(P_champ) == 1 and sum(P_reach_round_r) == 2^(R - r) for r >= 1
    assert sum(p.title_prob for p in dp.players) == pytest.approx(1.0, abs=1e-12)
    for r in range(1, n_rounds + 1):
        expected_survivors = float(2 ** (n_rounds - r))
        assert float(np.sum(dp.reach_matrix[r, :])) == pytest.approx(expected_survivors, abs=1e-12)
        assert float(np.sum(mc.reach_matrix[r, :])) == pytest.approx(expected_survivors, abs=1e-9)

    assert sum(p.title_prob for p in mc.players) == pytest.approx(1.0, abs=1e-9)

    # Every player's finish distribution sums to 1.0
    for p in dp.players:
        assert sum(p.finish_probs) == pytest.approx(1.0, abs=1e-12)
    for p in mc.players:
        assert sum(p.finish_probs) == pytest.approx(1.0, abs=1e-12)


def test_fixed_skill_mc_converges_to_exact_dp() -> None:
    draw = _make_synthetic_draw(16, bye_slots=(1,))
    model = _synthetic_meta_model()
    states = _synthetic_states(draw, spread=1.4, sigma=0.25)
    mat = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=model.state_space_params,
        tier3_model=model,
        model="tier3",
        scoring_format="3x21",
    )

    dp = simulate_bracket_dp(mat)
    mc_fixed = simulate_bracket_mc(mat, n_sims=50_000, correlated=False, seed=42)

    # Every entry in reach_matrix should agree with exact DP within 4 sigma (<= 0.009)
    diff = np.abs(mc_fixed.reach_matrix - dp.reach_matrix)
    assert float(np.max(diff)) < 0.010


def test_correlated_mc_amplifies_high_uncertainty_dark_horse_tail() -> None:
    """High-sigma dark horse should have strictly higher title odds under correlated skill draws."""
    draw = _make_synthetic_draw(8)
    model = _synthetic_meta_model()
    # 7 established veterans (mu=+1.2, sigma=0.10) vs 1 high-sigma dark horse (mu=-0.8, sigma=2.2)
    states: dict[int, PlayerState] = {}
    for slot in draw.slots:
        assert slot.player_id is not None
        if slot.slot_index == 0:
            states[slot.player_id] = PlayerState(
                player_id=slot.player_id, mu=-0.8, sigma=2.2, last_match_ordinal=20_300, n_matches=3
            )
        else:
            states[slot.player_id] = PlayerState(
                player_id=slot.player_id,
                mu=1.2,
                sigma=0.10,
                last_match_ordinal=20_300,
                n_matches=80,
            )

    mat = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=model.state_space_params,
        tier3_model=model,
        model="tier3",
        scoring_format="3x21",
    )
    mc_indep = simulate_bracket_mc(mat, n_sims=50_000, correlated=False, seed=99)
    mc_corr = simulate_bracket_mc(mat, n_sims=50_000, correlated=True, seed=99)

    dark_horse_id = draw.slots[0].player_id
    assert dark_horse_id is not None
    p_indep = mc_indep.player_by_id(dark_horse_id)
    p_corr = mc_corr.player_by_id(dark_horse_id)
    assert p_indep is not None and p_corr is not None
    # Single positive latent-form draw carries across QF -> SF -> Final, boosting multi-round tail!
    assert p_corr.title_prob > p_indep.title_prob * 2.0


def test_pickem_bracket_validity_and_winner_propagation() -> None:
    draw = _make_synthetic_draw(16, bye_slots=(1, 9))
    model = _synthetic_meta_model()
    states = _synthetic_states(draw, spread=1.8)
    mat = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=model.state_space_params,
        tier3_model=model,
        model="tier3",
        scoring_format="3x21",
    )

    pickem = simulate_bracket_pickem(mat)
    # Exact N - 1 - n_byes played matches
    assert len(pickem.matches) == draw.draw_size - 1 - draw.n_byes

    # Verify round-by-round winner propagation
    by_round: dict[int, list[int]] = {}
    for m in pickem.matches:
        by_round.setdefault(m.round_index, []).append(m.predicted_winner_id)
        assert m.p_win_a_ci_low <= m.p_win_a <= m.p_win_a_ci_high
        assert m.most_likely_score in {"2-0", "2-1"}

    # Round 1 winners + Round 1 BYE advancers must match Round 2 participants
    r1_winners = set(by_round[0]) | {draw.slots[0].player_id, draw.slots[8].player_id}
    r2_participants = {
        pid
        for m in pickem.matches
        if m.round_index == 1
        for pid in (m.player_a_id, m.player_b_id)
    }
    assert r2_participants == r1_winners

    final_match = [m for m in pickem.matches if m.round_index == draw.n_rounds - 1][0]
    assert pickem.champion_id == final_match.predicted_winner_id


@pytest.mark.parametrize("bad_size", [4, 12, 24, 48, 128])
def test_invalid_draw_sizes_rejected(bad_size: int) -> None:
    slots = tuple(
        DrawSlot(slot_index=i, player_id=100 + i, name=f"P{i}") for i in range(bad_size)
    )
    with pytest.raises(ValueError, match="Invalid draw_size"):
        BracketDraw(
            draw_id="bad",
            name="Bad Draw",
            tier="S1000",
            date="2025-05-01",
            draw_size=bad_size,
            slots=slots,
        )


def test_group_stage_and_malformed_draws_rejected() -> None:
    slots8 = tuple(DrawSlot(slot_index=i, player_id=100 + i, name=f"P{i}") for i in range(8))
    with pytest.raises(ValueError, match="group-stage"):
        BracketDraw(
            draw_id="og",
            name="Olympics",
            tier="OG",
            date="2024-08-01",
            draw_size=8,
            slots=slots8,
        )
    # Double BYE in Round 1 pair
    bad_byes = list(slots8)
    bad_byes[0] = DrawSlot(slot_index=0, player_id=None, name=None)
    bad_byes[1] = DrawSlot(slot_index=1, player_id=None, name=None)
    with pytest.raises(ValueError, match="both are BYE"):
        BracketDraw(
            draw_id="dbl_bye",
            name="Bad BYE",
            tier="S500",
            date="2025-05-01",
            draw_size=8,
            slots=tuple(bad_byes),
        )


def test_cold_start_slot_handling_and_json_roundtrip(tmp_path: Path) -> None:
    draw = _make_synthetic_draw(8)
    out_file = tmp_path / "draw.json"
    draw.save_json(out_file)
    reloaded = BracketDraw.load_json(out_file)
    assert reloaded == draw

    model = _synthetic_meta_model()
    # Provide states for only half the players -> unseen players get cold-start fallback
    partial_states = {
        s.player_id: PlayerState(
            s.player_id, mu=0.5, sigma=0.3, last_match_ordinal=20_300, n_matches=20
        )
        for s in draw.slots[:4]
        if s.player_id is not None
    }
    mat = build_pairwise_matrices(
        reloaded,
        states=partial_states,
        state_space_params=model.state_space_params,
        tier3_model=model,
        model="tier3",
    )
    dp = simulate_bracket_dp(mat)
    assert sum(p.title_prob for p in dp.players) == pytest.approx(1.0, abs=1e-12)
    assert sum(1 for p in dp.players if p.cold_start) == 4

    # Custom probability matrix helper also conserves probabilities
    custom_p = np.full((8, 8), 0.5, dtype=np.float64)
    custom_mat = build_pairwise_from_custom_probs(reloaded, custom_p)
    custom_dp = simulate_bracket_dp(custom_mat)
    for p in custom_dp.players:
        assert p.title_prob == pytest.approx(1.0 / 8.0, abs=1e-12)
