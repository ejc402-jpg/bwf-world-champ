"""Tournament-agnostic Single-Elimination Knockout Engine (DP, Correlated MC, Pick-'Em)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit

from bwf_world_champ.config import HOST_COUNTRY_TO_ASSOCIATIONS, SCORING_3X15, SCORING_3X21
from bwf_world_champ.data.draws import BracketDraw, DrawSlot
from bwf_world_champ.models.markov import (
    MatchDistribution,
    expected_game_rallies_vec,
    game_win_prob_vec,
    invert_match_win_prob,
    match_outcome_probs,
    match_win_prob,
    match_win_prob_vec,
)
from bwf_world_champ.models.meta import (
    MarkovMetaModel,
    MatchupContext,
    PlayerContextState,
    TrainedModelBundle,
)
from bwf_world_champ.models.state_space import (
    PlayerState,
    StateSpaceParams,
    apply_inactivity_drift,
    cold_start_player_state,
    predict_pair_from_states,
)

_MC_GRID_SIZE: int = 10_001


def parse_scoring_format(scoring_format: str) -> tuple[int, int]:
    """Convert ``'3x21'`` or ``'3x15'`` to ``(target, cap)`` tuple."""
    fmt = scoring_format.strip().lower()
    if fmt == "3x21":
        return SCORING_3X21
    if fmt == "3x15":
        return SCORING_3X15
    raise ValueError(f"Unsupported scoring_format={scoring_format!r}; use '3x21' or '3x15'.")


@lru_cache(maxsize=8)
def _markov_lookup_table(
    target: int, cap: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Precompute dense 1D lookup grid for ultra-fast (<1e-7 err) vectorized MC propagation."""
    p_grid = np.linspace(0.0, 1.0, _MC_GRID_SIZE, dtype=np.float64)
    m_grid = match_win_prob_vec(p_grid, target=target, cap=cap)
    return p_grid, m_grid


def _fast_markov_match_prob(
    p_rally: NDArray[np.float64],
    scoring: tuple[int, int],
) -> NDArray[np.float64]:
    p_grid, m_grid = _markov_lookup_table(scoring[0], scoring[1])
    return np.asarray(np.interp(p_rally, p_grid, m_grid), dtype=np.float64)


def _date_to_ordinal(date_str: str) -> int:
    arr = np.asarray(pd.Timestamp(date_str).to_numpy(), dtype="datetime64[D]")
    return int(arr.astype(np.int64))


def _is_home_country(tournament_country: str | None, association: str | None) -> bool:
    if not tournament_country or not association:
        return False
    c = tournament_country.strip()
    a = association.strip()
    if c.casefold() == a.casefold():
        return True
    mapped = HOST_COUNTRY_TO_ASSOCIATIONS.get(c)
    return mapped is not None and a in mapped


@dataclass(frozen=True)
class ResolvedSlot:
    """Draw slot resolved to pre-tournament Bayesian state & context."""

    slot: DrawSlot
    state: PlayerState | None
    context: PlayerContextState | None
    sigma_pre: float
    cold_start: bool
    is_home: bool


@dataclass(frozen=True)
class PairwiseModelMatrices:
    """N x N slot-indexed pairwise matrices for DP, MC, and Pick-'Em simulation."""

    draw: BracketDraw
    scoring: tuple[int, int]
    model_name: str
    resolved_slots: tuple[ResolvedSlot, ...]
    is_bye: NDArray[np.bool_]
    p_match: NDArray[np.float64]  # (N, N) P(i beats j)
    p_rally: NDArray[np.float64]  # (N, N) P(i wins rally vs j)
    eta_rally: NDArray[np.float64]  # (N, N) logit(p_rally)
    d_eta_d_theta: NDArray[np.float64]  # (N, N) sensitivity of rally logit to skill shock
    sigma_pre: NDArray[np.float64]  # (N,) pre-tournament skill std-dev


@dataclass(frozen=True)
class PlayerAdvancementOdds:
    """Round-by-round reaching probabilities and finish distribution for a single player."""

    slot_index: int
    player_id: int
    name: str
    seed: int | None
    association: str | None
    cold_start: bool
    mu: float
    sigma: float
    reach_probs: dict[str, float]  # e.g. {"QF": ..., "SF": ..., "Final": ..., "Champion": ...}
    finish_probs: tuple[float, ...]  # length R+1: exact finish at stage 0..R (Champion=R)
    title_prob: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "player_id": self.player_id,
            "name": self.name,
            "seed": self.seed,
            "association": self.association,
            "cold_start": self.cold_start,
            "mu": self.mu,
            "sigma": self.sigma,
            "reach_probs": dict(self.reach_probs),
            "finish_probs": list(self.finish_probs),
            "title_prob": self.title_prob,
        }


@dataclass(frozen=True)
class BracketSimulationResult:
    """Outputs of Mode A (MC) or Mode B (Exact DP) single-elimination simulation."""

    draw_id: str
    tournament_name: str
    draw_size: int
    scoring_format: str
    mode: str  # "dp" | "mc_correlated" | "mc_fixed"
    model_name: str
    n_sims: int | None
    stage_labels: tuple[str, ...]
    players: tuple[PlayerAdvancementOdds, ...]  # sorted descending by title_prob
    reach_matrix: NDArray[np.float64]  # (R + 1, N)
    champion_entropy_bits: float
    expected_tournament_rallies: float

    def player_by_id(self, player_id: int) -> PlayerAdvancementOdds | None:
        for p in self.players:
            if p.player_id == player_id:
                return p
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "draw_id": self.draw_id,
            "tournament_name": self.tournament_name,
            "draw_size": self.draw_size,
            "scoring_format": self.scoring_format,
            "mode": self.mode,
            "model_name": self.model_name,
            "n_sims": self.n_sims,
            "stage_labels": list(self.stage_labels),
            "champion_entropy_bits": self.champion_entropy_bits,
            "expected_tournament_rallies": self.expected_tournament_rallies,
            "players": [p.to_dict() for p in self.players],
        }


@dataclass(frozen=True)
class PickEmMatch:
    """Single deterministic predicted match in a Pick-'Em bracket."""

    round_index: int
    round_name: str
    match_index: int
    slot_a: int
    slot_b: int
    player_a_id: int
    player_a_name: str
    player_b_id: int
    player_b_name: str
    p_win_a: float
    p_win_a_ci_low: float
    p_win_a_ci_high: float
    p_2_0_winner: float
    p_2_1_winner: float
    p_three_sets: float
    expected_rallies: float
    predicted_winner_id: int
    predicted_winner_name: str
    most_likely_score: str  # "2-0" or "2-1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "round_name": self.round_name,
            "match_index": self.match_index,
            "slot_a": self.slot_a,
            "slot_b": self.slot_b,
            "player_a_id": self.player_a_id,
            "player_a_name": self.player_a_name,
            "player_b_id": self.player_b_id,
            "player_b_name": self.player_b_name,
            "p_win_a": self.p_win_a,
            "p_win_a_ci_low": self.p_win_a_ci_low,
            "p_win_a_ci_high": self.p_win_a_ci_high,
            "p_2_0_winner": self.p_2_0_winner,
            "p_2_1_winner": self.p_2_1_winner,
            "p_three_sets": self.p_three_sets,
            "expected_rallies": self.expected_rallies,
            "predicted_winner_id": self.predicted_winner_id,
            "predicted_winner_name": self.predicted_winner_name,
            "most_likely_score": self.most_likely_score,
        }


@dataclass(frozen=True)
class PickEmResult:
    """Full deterministic match-by-match Pick-'Em bracket output (Mode C)."""

    draw_id: str
    tournament_name: str
    draw_size: int
    scoring_format: str
    model_name: str
    champion_id: int
    champion_name: str
    runner_up_id: int
    runner_up_name: str
    matches: tuple[PickEmMatch, ...]
    total_expected_rallies: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "draw_id": self.draw_id,
            "tournament_name": self.tournament_name,
            "draw_size": self.draw_size,
            "scoring_format": self.scoring_format,
            "model_name": self.model_name,
            "champion_id": self.champion_id,
            "champion_name": self.champion_name,
            "runner_up_id": self.runner_up_id,
            "runner_up_name": self.runner_up_name,
            "n_matches": len(self.matches),
            "total_expected_rallies": self.total_expected_rallies,
            "matches": [m.to_dict() for m in self.matches],
        }


def resolve_draw_slots(
    draw: BracketDraw,
    *,
    states: dict[int, PlayerState],
    contexts: dict[int, PlayerContextState] | None,
    state_space_params: StateSpaceParams,
) -> tuple[ResolvedSlot, ...]:
    """Resolve all draw slots to pre-tournament states with automatic cold-start fallback."""
    match_day = _date_to_ordinal(draw.date)
    ctx_map = contexts if contexts is not None else {}
    resolved: list[ResolvedSlot] = []

    for slot in draw.slots:
        if slot.player_id is None:
            resolved.append(
                ResolvedSlot(
                    slot=slot,
                    state=None,
                    context=None,
                    sigma_pre=0.0,
                    cold_start=False,
                    is_home=False,
                )
            )
            continue

        pid = int(slot.player_id)
        st = states.get(pid)
        cold_start = st is None or st.n_matches < 5
        if st is None:
            st = cold_start_player_state(pid, state_space_params, ranking_level=draw.tier)
        sig_pre = apply_inactivity_drift(
            st.sigma, st.last_match_ordinal, match_day, state_space_params
        )
        ctx = ctx_map.get(pid)
        assoc = slot.association or (ctx.association if ctx is not None else None)
        resolved.append(
            ResolvedSlot(
                slot=slot,
                state=st,
                context=ctx,
                sigma_pre=sig_pre,
                cold_start=cold_start,
                is_home=_is_home_country(draw.country, assoc),
            )
        )
    return tuple(resolved)


def _h2h_lookup(
    h2h_records: dict[tuple[int, int], tuple[int, int]] | None,
    pid_a: int,
    pid_b: int,
) -> tuple[int, int]:
    if not h2h_records:
        return 0, 0
    if pid_a < pid_b:
        rec = h2h_records.get((pid_a, pid_b))
        return (rec[0], rec[1]) if rec is not None else (0, 0)
    rec = h2h_records.get((pid_b, pid_a))
    return (rec[1], rec[0]) if rec is not None else (0, 0)


def build_pairwise_matrices(
    draw: BracketDraw,
    *,
    states: dict[int, PlayerState],
    state_space_params: StateSpaceParams,
    tier3_model: MarkovMetaModel | None = None,
    contexts: dict[int, PlayerContextState] | None = None,
    h2h_records: dict[tuple[int, int], tuple[int, int]] | None = None,
    model: str = "tier3",
    scoring_format: str | None = None,
) -> PairwiseModelMatrices:
    """Build exact N x N pairwise match/rally probability and sensitivity matrices."""
    scoring_str = scoring_format or draw.scoring_format
    scoring = parse_scoring_format(scoring_str)
    model_key = model.strip().lower()
    if model_key not in {"tier3", "tier2"}:
        raise ValueError(f"Unsupported model={model!r}; use 'tier3' or 'tier2'.")
    if model_key == "tier3" and tier3_model is None:
        raise ValueError("tier3_model must be provided when model='tier3'.")

    n = draw.draw_size
    match_day = _date_to_ordinal(draw.date)
    resolved = resolve_draw_slots(
        draw,
        states=states,
        contexts=contexts,
        state_space_params=state_space_params,
    )

    is_bye = np.array([r.slot.is_bye for r in resolved], dtype=np.bool_)
    sigma_pre = np.array([r.sigma_pre for r in resolved], dtype=np.float64)
    p_match = np.full((n, n), 0.5, dtype=np.float64)
    p_rally = np.full((n, n), 0.5, dtype=np.float64)
    eta_rally = np.zeros((n, n), dtype=np.float64)
    d_eta_d_theta = np.zeros((n, n), dtype=np.float64)

    beta = float(state_space_params.beta)

    for i in range(n):
        ri = resolved[i]
        for j in range(i + 1, n):
            rj = resolved[j]
            if ri.slot.is_bye and rj.slot.is_bye:
                continue
            if ri.slot.is_bye:
                p_match[i, j], p_match[j, i] = 0.0, 1.0
                p_rally[i, j], p_rally[j, i] = 0.0, 1.0
                eta_rally[i, j], eta_rally[j, i] = -20.0, 20.0
                continue
            if rj.slot.is_bye:
                p_match[i, j], p_match[j, i] = 1.0, 0.0
                p_rally[i, j], p_rally[j, i] = 1.0, 0.0
                eta_rally[i, j], eta_rally[j, i] = 20.0, -20.0
                continue

            assert ri.state is not None and rj.state is not None
            pid_i = ri.state.player_id
            pid_j = rj.state.player_id

            if model_key == "tier3":
                assert tier3_model is not None
                wa, wb = _h2h_lookup(h2h_records, pid_i, pid_j)
                mc = MatchupContext(
                    match_ordinal_day=match_day,
                    h2h_wins_a=wa,
                    h2h_wins_b=wb,
                    is_home_a=ri.is_home,
                    is_home_b=rj.is_home,
                )
                vec, sig_i, sig_j = tier3_model.build_pair_features(
                    ri.state, rj.state, ctx_a=ri.context, ctx_b=rj.context, context=mc
                )
                eta = float(np.dot(vec, tier3_model.weights_raw) / tier3_model.temperature)
                pr = float(expit(eta))
                denom = math.sqrt(beta * beta + sig_i * sig_i + sig_j * sig_j)
                sens = (
                    float(tier3_model.weights_raw[0]) / denom
                    + float(tier3_model.weights_raw[1]) / beta
                ) / tier3_model.temperature
                p_rally[i, j] = pr
                p_rally[j, i] = 1.0 - pr
                eta_rally[i, j] = eta
                eta_rally[j, i] = -eta
                d_eta_d_theta[i, j] = sens
                d_eta_d_theta[j, i] = sens
            else:
                pm_21 = predict_pair_from_states(
                    ri.state, rj.state, state_space_params, match_ordinal_day=match_day
                )
                pm_21_clip = min(1.0 - 1e-12, max(1e-12, pm_21))
                pr = invert_match_win_prob(pm_21_clip, *SCORING_3X21)
                eta = math.log(pr / (1.0 - pr))
                denom = math.sqrt(beta * beta + ri.sigma_pre**2 + rj.sigma_pre**2)
                sens = 0.24 / denom
                p_match[i, j] = pm_21
                p_match[j, i] = 1.0 - pm_21
                p_rally[i, j] = pr
                p_rally[j, i] = 1.0 - pr
                eta_rally[i, j] = eta
                eta_rally[j, i] = -eta
                d_eta_d_theta[i, j] = sens
                d_eta_d_theta[j, i] = sens

    # Vectorized Markov mapping across the full N x N matrix (< 0.005s for N=64)
    if model_key == "tier3" or scoring != SCORING_3X21:
        real_mask = (~is_bye[:, None]) & (~is_bye[None, :])
        np.fill_diagonal(real_mask, False)
        if np.any(real_mask):
            p_match[real_mask] = match_win_prob_vec(
                p_rally[real_mask], target=scoring[0], cap=scoring[1]
            )

    return PairwiseModelMatrices(
        draw=draw,
        scoring=scoring,
        model_name=model_key,
        resolved_slots=resolved,
        is_bye=is_bye,
        p_match=p_match,
        p_rally=p_rally,
        eta_rally=eta_rally,
        d_eta_d_theta=d_eta_d_theta,
        sigma_pre=sigma_pre,
    )


def build_pairwise_from_custom_probs(
    draw: BracketDraw,
    p_match: NDArray[np.float64],
    *,
    model_name: str = "custom",
    scoring_format: str | None = None,
) -> PairwiseModelMatrices:
    """Wrap an arbitrary antisymmetric N x N match probability matrix for DP / MC simulation."""
    n = draw.draw_size
    if p_match.shape != (n, n):
        raise ValueError(f"Expected p_match shape {(n, n)}, got {p_match.shape}")
    scoring = parse_scoring_format(scoring_format or draw.scoring_format)
    resolved: list[ResolvedSlot] = []
    is_bye = np.zeros(n, dtype=np.bool_)
    pm = np.array(p_match, dtype=np.float64, copy=True)

    for i, slot in enumerate(draw.slots):
        is_bye[i] = slot.is_bye
        st = (
            None
            if slot.player_id is None
            else PlayerState(
                player_id=slot.player_id,
                mu=0.0,
                sigma=0.0,
                last_match_ordinal=None,
                n_matches=10,
            )
        )
        resolved.append(
            ResolvedSlot(
                slot=slot,
                state=st,
                context=None,
                sigma_pre=0.0,
                cold_start=False,
                is_home=False,
            )
        )

    # Enforce BYE advancement probabilities cleanly
    for i in range(n):
        if is_bye[i]:
            for j in range(n):
                if not is_bye[j]:
                    pm[i, j] = 0.0
                    pm[j, i] = 1.0

    p_rally = np.full((n, n), 0.5, dtype=np.float64)
    eta_rally = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if is_bye[i] or is_bye[j]:
                continue
            val = float(min(1.0 - 1e-12, max(1e-12, pm[i, j])))
            pr = invert_match_win_prob(val, target=scoring[0], cap=scoring[1])
            p_rally[i, j] = pr
            p_rally[j, i] = 1.0 - pr
            eta = math.log(pr / (1.0 - pr))
            eta_rally[i, j] = eta
            eta_rally[j, i] = -eta

    return PairwiseModelMatrices(
        draw=draw,
        scoring=scoring,
        model_name=model_name,
        resolved_slots=tuple(resolved),
        is_bye=is_bye,
        p_match=pm,
        p_rally=p_rally,
        eta_rally=eta_rally,
        d_eta_d_theta=np.zeros((n, n), dtype=np.float64),
        sigma_pre=np.zeros(n, dtype=np.float64),
    )


def _shannon_entropy_bits(probs: NDArray[np.float64]) -> float:
    p = probs[probs > 1e-15]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def _expected_tournament_rallies_from_dp(
    matrices: PairwiseModelMatrices,
    reach: NDArray[np.float64],
) -> float:
    """Exact expected total rallies across all non-BYE matches in the knockout tree."""
    draw = matrices.draw
    n = draw.draw_size
    n_rounds = draw.n_rounds
    target, cap = matrices.scoring
    is_bye = matrices.is_bye

    # Vectorized pairwise expected match rallies (< 0.002s for N=64)
    real_mask = (~is_bye[:, None]) & (~is_bye[None, :])
    np.fill_diagonal(real_mask, False)
    exp_r_mat = np.zeros((n, n), dtype=np.float64)
    if np.any(real_mask):
        pr_real = matrices.p_rally[real_mask]
        g_real = game_win_prob_vec(pr_real, target=target, cap=cap)
        r_game = expected_game_rallies_vec(pr_real, target=target, cap=cap)
        exp_r_mat[real_mask] = (2.0 + 2.0 * g_real * (1.0 - g_real)) * r_game

    total_expected = 0.0
    for r in range(n_rounds):
        block = 1 << (r + 1)
        half = 1 << r
        for start in range(0, n, block):
            left = slice(start, start + half)
            right = slice(start + half, start + block)
            total_expected += float(reach[r, left] @ exp_r_mat[left, right] @ reach[r, right])
    return float(total_expected)


def _package_simulation_result(
    matrices: PairwiseModelMatrices,
    reach: NDArray[np.float64],
    *,
    mode: str,
    n_sims: int | None,
) -> BracketSimulationResult:
    draw = matrices.draw
    n = draw.draw_size
    n_rounds = draw.n_rounds
    labels = draw.stage_labels
    scoring_str = "3x21" if matrices.scoring == SCORING_3X21 else "3x15"

    players: list[PlayerAdvancementOdds] = []
    for i in range(n):
        rs = matrices.resolved_slots[i]
        if rs.slot.player_id is None or rs.state is None:
            continue
        reach_dict = {labels[r]: float(reach[r, i]) for r in range(n_rounds + 1)}
        finishes: list[float] = []
        for r in range(n_rounds):
            finishes.append(max(0.0, float(reach[r, i] - reach[r + 1, i])))
        finishes.append(max(0.0, float(reach[n_rounds, i])))
        # Normalize minor float rounding so finishes sum strictly to 1.0
        f_sum = sum(finishes)
        if f_sum > 0.0:
            finishes = [f / f_sum for f in finishes]
        players.append(
            PlayerAdvancementOdds(
                slot_index=i,
                player_id=rs.slot.player_id,
                name=rs.slot.name or f"Player {rs.slot.player_id}",
                seed=rs.slot.seed,
                association=rs.slot.association,
                cold_start=rs.cold_start,
                mu=float(rs.state.mu),
                sigma=float(rs.sigma_pre),
                reach_probs=reach_dict,
                finish_probs=tuple(finishes),
                title_prob=float(reach[n_rounds, i]),
            )
        )

    players.sort(key=lambda item: (-item.title_prob, item.slot_index))
    champ_probs = np.array([p.title_prob for p in players], dtype=np.float64)
    entropy_bits = _shannon_entropy_bits(champ_probs)
    exp_rallies = _expected_tournament_rallies_from_dp(matrices, reach)

    return BracketSimulationResult(
        draw_id=draw.draw_id,
        tournament_name=draw.name,
        draw_size=n,
        scoring_format=scoring_str,
        mode=mode,
        model_name=matrices.model_name,
        n_sims=n_sims,
        stage_labels=labels,
        players=tuple(players),
        reach_matrix=reach,
        champion_entropy_bits=entropy_bits,
        expected_tournament_rallies=exp_rallies,
    )


def simulate_bracket_dp(matrices: PairwiseModelMatrices) -> BracketSimulationResult:
    """Mode B — Exact O(N^2) bottom-up tree dynamic programming."""
    draw = matrices.draw
    n = draw.draw_size
    n_rounds = draw.n_rounds
    p_match = matrices.p_match

    reach = np.zeros((n_rounds + 1, n), dtype=np.float64)
    reach[0, :] = 1.0  # Including BYE at round 0; BYEs have P(win)=0 so reach[r>=1, bye]=0.

    for r in range(n_rounds):
        block = 1 << (r + 1)
        half = 1 << r
        for start in range(0, n, block):
            left_slice = slice(start, start + half)
            right_slice = slice(start + half, start + block)
            r_left = reach[r, left_slice]
            r_right = reach[r, right_slice]
            p_lr = p_match[left_slice, right_slice]
            p_rl = p_match[right_slice, left_slice]

            reach[r + 1, left_slice] = r_left * (p_lr @ r_right)
            reach[r + 1, right_slice] = r_right * (p_rl @ r_left)

    # Zero out BYEs in round 0 display so only real players count in round-0 reach
    reach[0, matrices.is_bye] = 0.0
    return _package_simulation_result(matrices, reach, mode="dp", n_sims=None)


def simulate_bracket_mc(
    matrices: PairwiseModelMatrices,
    *,
    n_sims: int = 50_000,
    correlated: bool = True,
    seed: int = 2025,
    common_skill_z: NDArray[np.float64] | None = None,
    common_uniforms: NDArray[np.float64] | None = None,
) -> BracketSimulationResult:
    """Mode A — Vectorized Correlated Latent-Skill (or Fixed-Skill) Monte Carlo."""
    if n_sims < 1:
        raise ValueError(f"n_sims must be >= 1, got {n_sims}")

    draw = matrices.draw
    n = draw.draw_size
    n_rounds = draw.n_rounds
    is_bye = matrices.is_bye
    scoring = matrices.scoring

    rng = np.random.default_rng(seed)

    if correlated:
        if common_skill_z is not None:
            if common_skill_z.shape != (n_sims, n):
                raise ValueError(
                    f"common_skill_z shape {common_skill_z.shape} != {(n_sims, n)}"
                )
            z_skill = common_skill_z
        else:
            z_skill = rng.standard_normal((n_sims, n))
        delta_theta = z_skill * matrices.sigma_pre[None, :]
    else:
        delta_theta = None

    if common_uniforms is not None:
        if common_uniforms.shape != (n_sims, n - 1):
            raise ValueError(
                f"common_uniforms shape {common_uniforms.shape} != {(n_sims, n - 1)}"
            )
        uniforms = common_uniforms
    else:
        uniforms = rng.random((n_sims, n - 1))

    reach = np.zeros((n_rounds + 1, n), dtype=np.float64)
    reach[0, ~is_bye] = 1.0

    alive = np.broadcast_to(np.arange(n, dtype=np.int32)[None, :], (n_sims, n)).copy()
    sim_idx = np.arange(n_sims, dtype=np.int32)[:, None]

    u_offset = 0
    for r in range(n_rounds):
        n_matches = alive.shape[1] // 2
        ia = alive[:, 0::2]
        ib = alive[:, 1::2]

        if correlated and delta_theta is not None:
            eta_base = matrices.eta_rally[ia, ib]
            sens = matrices.d_eta_d_theta[ia, ib]
            eta_sim = eta_base + sens * (delta_theta[sim_idx, ia] - delta_theta[sim_idx, ib])
            p_rally = expit(eta_sim)
            p_win_a = _fast_markov_match_prob(p_rally, scoring)
            # Enforce exact BYE advancement
            bye_a = is_bye[ia]
            bye_b = is_bye[ib]
            if np.any(bye_a):
                p_win_a = np.where(bye_a, 0.0, p_win_a)
            if np.any(bye_b):
                p_win_a = np.where(bye_b, 1.0, p_win_a)
        else:
            p_win_a = matrices.p_match[ia, ib]

        u_round = uniforms[:, u_offset : u_offset + n_matches]
        u_offset += n_matches

        alive = np.where(u_round < p_win_a, ia, ib)
        counts = np.bincount(alive.ravel(), minlength=n)
        reach[r + 1, :] = counts.astype(np.float64) / float(n_sims)

    mode = "mc_correlated" if correlated else "mc_fixed"
    return _package_simulation_result(matrices, reach, mode=mode, n_sims=n_sims)


def simulate_bracket_pickem(matrices: PairwiseModelMatrices) -> PickEmResult:
    """Mode C — Deterministic match-by-match Pick-'Em bracket."""
    draw = matrices.draw
    n = draw.draw_size
    n_rounds = draw.n_rounds
    labels = draw.match_round_labels
    target, cap = matrices.scoring
    scoring_str = "3x21" if matrices.scoring == SCORING_3X21 else "3x15"
    z90 = 1.6448536269514722

    current_slots = list(range(n))
    matches: list[PickEmMatch] = []
    total_rallies = 0.0
    runner_up_slot = -1

    for r in range(n_rounds):
        next_slots: list[int] = []
        match_counter = 0
        for pos in range(0, len(current_slots), 2):
            sa = current_slots[pos]
            sb = current_slots[pos + 1]
            ra = matrices.resolved_slots[sa]
            rb = matrices.resolved_slots[sb]

            if ra.slot.is_bye:
                next_slots.append(sb)
                continue
            if rb.slot.is_bye:
                next_slots.append(sa)
                continue

            assert ra.slot.player_id is not None and rb.slot.player_id is not None
            pr = float(matrices.p_rally[sa, sb])
            eta = float(matrices.eta_rally[sa, sb])
            dist: MatchDistribution = match_outcome_probs(pr, target=target, cap=cap)
            p_win_a = dist.p_win

            # 90% credible interval on p_win_a via skill uncertainty propagation
            sigma_delta = math.sqrt(ra.sigma_pre**2 + rb.sigma_pre**2)
            half_w = z90 * abs(float(matrices.d_eta_d_theta[sa, sb])) * sigma_delta
            ci_low = match_win_prob(float(expit(eta - half_w)), target=target, cap=cap)
            ci_high = match_win_prob(float(expit(eta + half_w)), target=target, cap=cap)

            if p_win_a >= 0.5:
                win_slot, lose_slot = sa, sb
                p_2_0_w = dist.p_2_0
                p_2_1_w = dist.p_2_1
            else:
                win_slot, lose_slot = sb, sa
                p_2_0_w = dist.p_0_2
                p_2_1_w = dist.p_1_2

            winner_res = matrices.resolved_slots[win_slot]
            assert winner_res.slot.player_id is not None
            most_likely = "2-0" if p_2_0_w >= p_2_1_w else "2-1"

            matches.append(
                PickEmMatch(
                    round_index=r,
                    round_name=labels[r],
                    match_index=match_counter,
                    slot_a=sa,
                    slot_b=sb,
                    player_a_id=ra.slot.player_id,
                    player_a_name=ra.slot.name or f"Player {ra.slot.player_id}",
                    player_b_id=rb.slot.player_id,
                    player_b_name=rb.slot.name or f"Player {rb.slot.player_id}",
                    p_win_a=p_win_a,
                    p_win_a_ci_low=ci_low,
                    p_win_a_ci_high=ci_high,
                    p_2_0_winner=p_2_0_w,
                    p_2_1_winner=p_2_1_w,
                    p_three_sets=dist.p_three_sets,
                    expected_rallies=dist.expected_rallies,
                    predicted_winner_id=winner_res.slot.player_id,
                    predicted_winner_name=winner_res.slot.name
                    or f"Player {winner_res.slot.player_id}",
                    most_likely_score=most_likely,
                )
            )
            total_rallies += dist.expected_rallies
            match_counter += 1
            next_slots.append(win_slot)
            if r == n_rounds - 1:
                runner_up_slot = lose_slot
        current_slots = next_slots

    champ_res = matrices.resolved_slots[current_slots[0]]
    ru_res = matrices.resolved_slots[runner_up_slot]
    assert champ_res.slot.player_id is not None and ru_res.slot.player_id is not None

    return PickEmResult(
        draw_id=draw.draw_id,
        tournament_name=draw.name,
        draw_size=n,
        scoring_format=scoring_str,
        model_name=matrices.model_name,
        champion_id=champ_res.slot.player_id,
        champion_name=champ_res.slot.name or f"Player {champ_res.slot.player_id}",
        runner_up_id=ru_res.slot.player_id,
        runner_up_name=ru_res.slot.name or f"Player {ru_res.slot.player_id}",
        matches=tuple(matches),
        total_expected_rallies=total_rallies,
    )


def simulate_draw_with_bundle(
    draw: BracketDraw,
    bundle: TrainedModelBundle,
    *,
    snapshot: str = "latest_2025",
    model: str = "tier3",
    scoring_format: str | None = None,
    mode: str = "mc",
    n_sims: int = 50_000,
    correlated: bool = True,
    seed: int = 2025,
) -> BracketSimulationResult | PickEmResult:
    """Convenience entrypoint to simulate any BracketDraw from a persisted TrainedModelBundle."""
    if snapshot == "pre_wc2025":
        states = bundle.pre_wc2025_states
        contexts = bundle.pre_wc2025_contexts
        h2h = bundle.pre_wc2025_h2h
    elif snapshot == "latest_2025":
        states = bundle.latest_2025_states
        contexts = bundle.latest_2025_contexts
        h2h = bundle.latest_2025_h2h
    else:
        raise ValueError(f"Unknown snapshot={snapshot!r}; use 'latest_2025' or 'pre_wc2025'.")

    matrices = build_pairwise_matrices(
        draw,
        states=states,
        state_space_params=bundle.tier2_params,
        tier3_model=bundle.tier3_model_calibrated,
        contexts=contexts,
        h2h_records=h2h,
        model=model,
        scoring_format=scoring_format,
    )
    mode_key = mode.strip().lower()
    if mode_key == "dp":
        return simulate_bracket_dp(matrices)
    if mode_key == "mc":
        return simulate_bracket_mc(matrices, n_sims=n_sims, correlated=correlated, seed=seed)
    if mode_key == "pickem":
        return simulate_bracket_pickem(matrices)
    raise ValueError(f"Unsupported mode={mode!r}; use 'mc', 'dp', or 'pickem'.")
