"""Tournament-agnostic knockout draw schema and automatic bracket reconstructor."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from bwf_world_champ.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    REPO_ROOT,
    ROUND_ORDER,
    WC_2025_TOURNAMENT_ID,
)

VALID_DRAW_SIZES: frozenset[int] = frozenset({8, 16, 32, 64})
VALID_SCORING_FORMATS: frozenset[str] = frozenset({"3x21", "3x15"})
GROUP_STAGE_TIERS: frozenset[str] = frozenset({"OG", "WTF", "SSF"})
DRAWS_DIR: Path = REPO_ROOT / "draws"
ALL_ENGLAND_2025_TOURNAMENT_ID: int = 14410

_ROUND_LABELS_BY_SIZE: dict[int, tuple[str, ...]] = {
    8: ("QF", "SF", "Final", "Champion"),
    16: ("R16", "QF", "SF", "Final", "Champion"),
    32: ("R32", "R16", "QF", "SF", "Final", "Champion"),
    64: ("R64", "R32", "R16", "QF", "SF", "Final", "Champion"),
}


def round_labels_for_draw_size(draw_size: int) -> tuple[str, ...]:
    """Return ordered stage labels ``(R_start, ..., Final, Champion)`` for a valid draw size."""
    if draw_size not in VALID_DRAW_SIZES:
        raise ValueError(
            f"Unsupported draw_size={draw_size}; must be a power of 2 in {sorted(VALID_DRAW_SIZES)}"
        )
    return _ROUND_LABELS_BY_SIZE[draw_size]


@dataclass(frozen=True)
class DrawSlot:
    """A single Round-1 slot in a single-elimination bracket (player_id=None denotes BYE)."""

    slot_index: int
    player_id: int | None
    name: str | None
    seed: int | None = None
    association: str | None = None
    world_rank: float | None = None

    @property
    def is_bye(self) -> bool:
        return self.player_id is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "player_id": self.player_id,
            "name": self.name,
            "seed": self.seed,
            "association": self.association,
            "world_rank": self.world_rank,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DrawSlot:
        pid = data.get("player_id")
        rank = data.get("world_rank")
        seed = data.get("seed")
        return cls(
            slot_index=int(data["slot_index"]),
            player_id=int(pid) if pid is not None else None,
            name=str(data["name"]) if data.get("name") is not None else None,
            seed=int(seed) if seed is not None else None,
            association=str(data["association"]) if data.get("association") is not None else None,
            world_rank=float(rank) if rank is not None else None,
        )


@dataclass(frozen=True)
class ActualMatchRecord:
    """Observed match inside a historical draw (used for backtesting & case studies)."""

    round_index: int
    round_name: str
    winner_id: int
    loser_id: int
    score: str | None = None
    score_format: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "round_name": self.round_name,
            "winner_id": self.winner_id,
            "loser_id": self.loser_id,
            "score": self.score,
            "score_format": self.score_format,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActualMatchRecord:
        return cls(
            round_index=int(data["round_index"]),
            round_name=str(data["round_name"]),
            winner_id=int(data["winner_id"]),
            loser_id=int(data["loser_id"]),
            score=str(data["score"]) if data.get("score") is not None else None,
            score_format=(
                str(data["score_format"]) if data.get("score_format") is not None else None
            ),
        )


@dataclass(frozen=True)
class BracketDraw:
    """Validated tournament-agnostic single-elimination bracket draw."""

    draw_id: str
    name: str
    tier: str
    date: str
    draw_size: int
    slots: tuple[DrawSlot, ...]
    scoring_format: str = "3x21"
    tournament_id: int | None = None
    country: str | None = None
    actual_finishes: dict[int, int] | None = None
    actual_matches: tuple[ActualMatchRecord, ...] | None = None

    def __post_init__(self) -> None:
        validate_bracket_draw(self)

    @property
    def n_rounds(self) -> int:
        return int(round(math.log2(self.draw_size)))

    @property
    def stage_labels(self) -> tuple[str, ...]:
        return round_labels_for_draw_size(self.draw_size)

    @property
    def match_round_labels(self) -> tuple[str, ...]:
        return self.stage_labels[:-1]

    @property
    def n_byes(self) -> int:
        return sum(1 for s in self.slots if s.is_bye)

    def to_dict(self) -> dict[str, Any]:
        return {
            "draw_id": self.draw_id,
            "tournament_id": self.tournament_id,
            "name": self.name,
            "tier": self.tier,
            "country": self.country,
            "date": self.date,
            "draw_size": self.draw_size,
            "scoring_format": self.scoring_format,
            "slots": [s.to_dict() for s in self.slots],
            "actual_finishes": (
                {str(k): int(v) for k, v in self.actual_finishes.items()}
                if self.actual_finishes is not None
                else None
            ),
            "actual_matches": (
                [m.to_dict() for m in self.actual_matches]
                if self.actual_matches is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BracketDraw:
        finishes_raw = data.get("actual_finishes")
        finishes = (
            {int(k): int(v) for k, v in finishes_raw.items()}
            if finishes_raw is not None
            else None
        )
        matches_raw = data.get("actual_matches")
        matches = (
            tuple(ActualMatchRecord.from_dict(m) for m in matches_raw)
            if matches_raw is not None
            else None
        )
        tid = data.get("tournament_id")
        return cls(
            draw_id=str(data["draw_id"]),
            tournament_id=int(tid) if tid is not None else None,
            name=str(data["name"]),
            tier=str(data["tier"]),
            country=str(data["country"]) if data.get("country") is not None else None,
            date=str(data["date"]),
            draw_size=int(data["draw_size"]),
            scoring_format=str(data.get("scoring_format", "3x21")),
            slots=tuple(DrawSlot.from_dict(s) for s in data["slots"]),
            actual_finishes=finishes,
            actual_matches=matches,
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> BracketDraw:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def validate_bracket_draw(draw: BracketDraw) -> None:
    """Validate single-elimination bracket invariants and reject unsupported formats."""
    if draw.draw_size not in VALID_DRAW_SIZES:
        raise ValueError(
            f"Invalid draw_size={draw.draw_size}. Supported single-elimination draw sizes: "
            f"{sorted(VALID_DRAW_SIZES)}."
        )
    if draw.tier.strip() in GROUP_STAGE_TIERS:
        raise ValueError(
            f"Tournament tier {draw.tier!r} uses a group-stage format and is not supported by "
            f"the pure single-elimination knockout engine."
        )
    if draw.scoring_format not in VALID_SCORING_FORMATS:
        raise ValueError(
            f"Invalid scoring_format={draw.scoring_format!r}. Must be one of "
            f"{sorted(VALID_SCORING_FORMATS)}."
        )
    if len(draw.slots) != draw.draw_size:
        raise ValueError(
            f"Expected {draw.draw_size} Round-1 slots, got {len(draw.slots)}."
        )

    seen_pids: set[int] = set()
    real_players = 0
    for idx, slot in enumerate(draw.slots):
        if slot.slot_index != idx:
            raise ValueError(f"Slot at position {idx} has mismatched slot_index={slot.slot_index}")
        if slot.player_id is not None:
            if slot.player_id in seen_pids:
                raise ValueError(f"Duplicate player_id={slot.player_id} in draw slots.")
            seen_pids.add(slot.player_id)
            real_players += 1

    if real_players < 2:
        raise ValueError(f"Bracket draw must contain at least 2 real players, got {real_players}.")

    # Ensure no Round-1 pair is (BYE, BYE)
    for pair_idx in range(0, draw.draw_size, 2):
        if draw.slots[pair_idx].is_bye and draw.slots[pair_idx + 1].is_bye:
            raise ValueError(
                f"Invalid Round-1 pairing at slots ({pair_idx}, {pair_idx + 1}): both are BYE."
            )


def reconstruct_draw_from_matches(
    *,
    tournament_id: int,
    raw_matches_df: pd.DataFrame,
    players_df: pd.DataFrame,
    tournaments_df: pd.DataFrame,
    draw_id: str | None = None,
) -> BracketDraw:
    """Reconstruct a verified single-elimination draw top-down from raw MS tournament matches."""
    t_rows = tournaments_df.loc[tournaments_df["tournament_id"] == tournament_id]
    if len(t_rows) == 0:
        raise ValueError(f"tournament_id={tournament_id} not found in tournaments table.")
    t_row = t_rows.iloc[0]
    tier = str(t_row["ranking_level"]).strip()
    if tier in GROUP_STAGE_TIERS:
        raise ValueError(
            f"Tournament {tournament_id} ({t_row['name']}) has group-stage tier {tier!r}."
        )

    t_matches = raw_matches_df.loc[
        (raw_matches_df["tournament_id"] == tournament_id)
        & (raw_matches_df["type"].astype(str).str.strip() == "MS")
    ].copy()
    if len(t_matches) == 0:
        raise ValueError(f"No MS matches found for tournament_id={tournament_id}.")

    t_matches["round"] = t_matches["round"].astype(str).str.strip()
    if any(r.startswith("Group") for r in t_matches["round"].unique()):
        raise ValueError(f"Tournament {tournament_id} contains group-stage rounds.")

    # Restrict strictly to main knockout draw rounds (round_order > 0, excluding Rank / P.O.3/4)
    t_matches["round_order"] = t_matches["round"].map(ROUND_ORDER)
    main_df = t_matches.loc[
        (t_matches["round_order"] > 0) & (~t_matches["round"].isin({"Rank", "P.O.3/4"}))
    ].copy()
    if len(main_df) == 0:
        raise ValueError(f"No main-draw knockout matches found for tournament_id={tournament_id}.")

    ordered_rounds = sorted(
        main_df["round"].unique().tolist(),
        key=lambda r: ROUND_ORDER[r],
    )
    n_rounds = len(ordered_rounds)
    draw_size = 2**n_rounds
    if draw_size not in VALID_DRAW_SIZES:
        raise ValueError(
            f"Tournament {tournament_id} has {n_rounds} main rounds (draw_size={draw_size}), "
            f"outside supported {sorted(VALID_DRAW_SIZES)}."
        )

    # Index matches by (round_idx, winner_id) -> match row
    round_to_idx = {r: idx for idx, r in enumerate(ordered_rounds)}
    by_round_winner: dict[tuple[int, int], Any] = {}
    matches_by_round: list[dict[frozenset[int], Any]] = [{} for _ in range(n_rounds)]
    player_first_rank: dict[int, float] = {}

    for row in main_df.itertuples(index=False):
        r_idx = round_to_idx[str(row.round)]
        w_id = int(row.winner_id)
        l_id = int(row.loser_id)
        key = (r_idx, w_id)
        if key in by_round_winner:
            raise ValueError(
                f"Duplicate winner {w_id} in round {row.round} of tournament {tournament_id}."
            )
        by_round_winner[key] = row
        matches_by_round[r_idx][frozenset({w_id, l_id})] = row

        w_rank = getattr(row, "winner_rank", float("nan"))
        l_rank = getattr(row, "loser_rank", float("nan"))
        if w_id not in player_first_rank and pd.notna(w_rank):
            player_first_rank[w_id] = float(w_rank)
        if l_id not in player_first_rank and pd.notna(l_rank):
            player_first_rank[l_id] = float(l_rank)

    final_matches = matches_by_round[n_rounds - 1]
    if len(final_matches) != 1:
        raise ValueError(
            f"Expected exactly 1 Final match in tournament {tournament_id}, "
            f"found {len(final_matches)}."
        )
    final_row = next(iter(final_matches.values()))
    champion_id = int(final_row.winner_id)
    runner_up_id = int(final_row.loser_id)

    # Top-down recursive expansion from Final -> Round 1 leaves
    def expand(expected_winner: int | None, round_idx: int) -> list[int | None]:
        if round_idx < 0:
            return [expected_winner]
        if expected_winner is None:
            return [None] * (2 ** (round_idx + 1))
        match_row = by_round_winner.get((round_idx, expected_winner))
        if match_row is None:
            # Player received a BYE at this round
            return expand(expected_winner, round_idx - 1) + expand(None, round_idx - 1)
        loser_id = int(match_row.loser_id)
        return expand(expected_winner, round_idx - 1) + expand(loser_id, round_idx - 1)

    leaf_ids = expand(champion_id, n_rounds - 2) + expand(runner_up_id, n_rounds - 2)
    if len(leaf_ids) != draw_size:
        raise ValueError(f"Reconstructed {len(leaf_ids)} leaves, expected {draw_size}.")

    # Bottom-up tree consistency verification & actual finish extraction
    stage_labels = round_labels_for_draw_size(draw_size)
    current = list(leaf_ids)
    actual_finishes: dict[int, int] = {}
    actual_matches: list[ActualMatchRecord] = []
    verified_match_count = 0

    for r_idx in range(n_rounds):
        next_round: list[int | None] = []
        round_map = matches_by_round[r_idx]
        for pair_pos in range(0, len(current), 2):
            p1, p2 = current[pair_pos], current[pair_pos + 1]
            if p1 is None and p2 is None:
                raise ValueError(f"Invalid double-BYE node at round {r_idx}, pair {pair_pos}.")
            if p1 is None:
                next_round.append(p2)
                continue
            if p2 is None:
                next_round.append(p1)
                continue
            pair_key = frozenset({p1, p2})
            m_row = round_map.get(pair_key)
            if m_row is None:
                raise ValueError(
                    f"Tree consistency failed at round {ordered_rounds[r_idx]}: "
                    f"expected match between {p1} and {p2} not found."
                )
            w_id = int(m_row.winner_id)
            l_id = int(m_row.loser_id)
            actual_finishes[l_id] = r_idx
            actual_matches.append(
                ActualMatchRecord(
                    round_index=r_idx,
                    round_name=stage_labels[r_idx],
                    winner_id=w_id,
                    loser_id=l_id,
                    score=str(m_row.score) if pd.notna(m_row.score) else None,
                    score_format=(
                        str(m_row.score_format) if pd.notna(m_row.score_format) else None
                    ),
                )
            )
            verified_match_count += 1
            next_round.append(w_id)
        current = next_round

    if len(current) != 1 or current[0] != champion_id:
        raise ValueError("Tree consistency failed: root winner does not match Final winner.")
    actual_finishes[champion_id] = n_rounds

    if verified_match_count != len(main_df):
        raise ValueError(
            f"Tree verification matched {verified_match_count} matches, but main draw has "
            f"{len(main_df)} rows."
        )

    # Enrich slots with player name, association, and pre-tournament rank
    p_lookup: dict[int, tuple[str, str | None]] = {}
    for prow in players_df.itertuples(index=False):
        pid = int(prow.player_id)
        pname = str(prow.name) if pd.notna(prow.name) else f"Player {pid}"
        passoc = str(prow.association) if pd.notna(prow.association) else None
        p_lookup[pid] = (pname, passoc)

    # Assign implicit seed order (1..16 for 64-draw, 1..8 for 32-draw) by pre-tournament rank
    n_seeds = 16 if draw_size == 64 else (8 if draw_size == 32 else 4)
    ranked_entrants = sorted(
        (
            (player_first_rank[pid], pid)
            for pid in leaf_ids
            if pid is not None and pid in player_first_rank
        ),
        key=lambda item: item[0],
    )
    seed_map = {pid: idx + 1 for idx, (_, pid) in enumerate(ranked_entrants[:n_seeds])}

    slots: list[DrawSlot] = []
    for idx, slot_pid in enumerate(leaf_ids):
        if slot_pid is None:
            slots.append(DrawSlot(slot_index=idx, player_id=None, name=None))
        else:
            pname, passoc = p_lookup.get(slot_pid, (f"Player {slot_pid}", None))
            slots.append(
                DrawSlot(
                    slot_index=idx,
                    player_id=slot_pid,
                    name=pname,
                    seed=seed_map.get(slot_pid),
                    association=passoc,
                    world_rank=player_first_rank.get(slot_pid),
                )
            )

    resolved_draw_id = draw_id or f"bwf_{tournament_id}_ms"
    return BracketDraw(
        draw_id=resolved_draw_id,
        tournament_id=int(tournament_id),
        name=str(t_row["name"]).strip(),
        tier=tier,
        country=str(t_row["country"]).strip() if pd.notna(t_row["country"]) else None,
        date=pd.Timestamp(t_row["start_date"]).strftime("%Y-%m-%d"),
        draw_size=draw_size,
        scoring_format="3x21",
        slots=tuple(slots),
        actual_finishes=actual_finishes,
        actual_matches=tuple(actual_matches),
    )


def build_canonical_2025_draws(
    *,
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    draws_dir: Path = DRAWS_DIR,
) -> tuple[BracketDraw, BracketDraw]:
    """Build and persist draws/wc_2025_ms.json (64-draw) and draws/all_england_2025_ms.json (32)."""
    raw_matches = pd.read_excel(raw_dir / "matches.xlsx")
    players_df = pd.read_parquet(processed_dir / "players.parquet")
    tournaments_df = pd.read_parquet(processed_dir / "tournaments.parquet")

    wc_draw = reconstruct_draw_from_matches(
        tournament_id=WC_2025_TOURNAMENT_ID,
        raw_matches_df=raw_matches,
        players_df=players_df,
        tournaments_df=tournaments_df,
        draw_id="wc_2025_ms",
    )
    ae_draw = reconstruct_draw_from_matches(
        tournament_id=ALL_ENGLAND_2025_TOURNAMENT_ID,
        raw_matches_df=raw_matches,
        players_df=players_df,
        tournaments_df=tournaments_df,
        draw_id="all_england_2025_ms",
    )

    wc_draw.save_json(draws_dir / "wc_2025_ms.json")
    ae_draw.save_json(draws_dir / "all_england_2025_ms.json")
    return wc_draw, ae_draw
