"""Chronological Men's Singles preprocessing pipeline for Sun & Zhang (2006-2025)."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bwf_world_champ.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    ELITE_LEVELS,
    HOST_COUNTRY_TO_ASSOCIATIONS,
    LEAKAGE_COLUMNS,
    METRICS_DIR,
    RARE_ROUNDS,
    ROUND_ORDER,
    SCORING_3X21,
    TEST_YEAR,
    TRAIN_END_YEAR,
    VAL_YEAR,
)

_SET_PATTERN = re.compile(r"^(\d+)-(\d+)$")


@dataclass(frozen=True)
class ParsedScore:
    """Validated BWF21 match score totals from winner/loser perspective."""

    n_sets: int
    winner_points: int
    loser_points: int
    total_points: int
    point_diff: int
    point_share: float


@dataclass(frozen=True)
class ScoreParseOutcome:
    """Result of parsing a single score string."""

    parsed: ParsedScore | None
    error: str | None


def is_valid_bwf21_set(
    points_winner: int,
    points_loser: int,
    *,
    target: int = SCORING_3X21[0],
    cap: int = SCORING_3X21[1],
) -> bool:
    """Validate a single completed rally-point set under BWF21 (target=21, cap=30) rules."""
    if points_winner < 0 or points_loser < 0:
        return False
    hi = max(points_winner, points_loser)
    lo = min(points_winner, points_loser)
    if hi == target and lo <= target - 2:
        return True
    if target < hi < cap and (hi - lo) == 2:
        return True
    if hi == cap and lo in (cap - 2, cap - 1):
        return True
    return False


def parse_bwf21_score(score: object) -> ScoreParseOutcome:
    """Parse and validate a completed BWF21 best-of-3 score string.

    Expects strings like ``"21-12 / 20-22 / 21-16"`` (or whitespace-separated
    ``"21-18 21-15"``) where the first number in each set is the match winner's
    points and the second number is the match loser's points.
    """
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return ScoreParseOutcome(parsed=None, error="missing_score")
    if not isinstance(score, str):
        return ScoreParseOutcome(parsed=None, error="non_string_score")

    text = score.strip()
    if not text:
        return ScoreParseOutcome(parsed=None, error="empty_score")

    if "/" in text:
        tokens = [part.strip() for part in text.split("/")]
    else:
        tokens = [part.strip() for part in text.split()]

    if len(tokens) not in (2, 3):
        return ScoreParseOutcome(parsed=None, error=f"invalid_n_sets_{len(tokens)}")

    winner_points = 0
    loser_points = 0
    set_winners: list[int] = []

    for token in tokens:
        match = _SET_PATTERN.fullmatch(token)
        if match is None:
            return ScoreParseOutcome(parsed=None, error="malformed_set_token")
        w_pts = int(match.group(1))
        l_pts = int(match.group(2))
        if not is_valid_bwf21_set(w_pts, l_pts):
            return ScoreParseOutcome(parsed=None, error="invalid_bwf21_set_score")
        winner_points += w_pts
        loser_points += l_pts
        set_winners.append(1 if w_pts > l_pts else 0)

    n_sets = len(tokens)
    winner_sets_won = sum(set_winners)
    loser_sets_won = n_sets - winner_sets_won

    if winner_sets_won != 2:
        return ScoreParseOutcome(
            parsed=None,
            error=f"invalid_sets_won_{winner_sets_won}_{loser_sets_won}",
        )
    if n_sets == 3 and set_winners[-1] != 1:
        return ScoreParseOutcome(parsed=None, error="winner_lost_deciding_set")

    total_points = winner_points + loser_points
    if total_points <= 0:
        return ScoreParseOutcome(parsed=None, error="zero_total_points")

    return ScoreParseOutcome(
        parsed=ParsedScore(
            n_sets=n_sets,
            winner_points=winner_points,
            loser_points=loser_points,
            total_points=total_points,
            point_diff=winner_points - loser_points,
            point_share=winner_points / total_points,
        ),
        error=None,
    )


def compute_is_home(
    tournament_country: pd.Series,
    player_association: pd.Series,
) -> pd.Series:
    """Return a boolean Series indicating whether a player represents the host country."""
    countries = tournament_country.fillna("").astype(str).str.strip()
    associations = player_association.fillna("").astype(str).str.strip()

    result = np.zeros(len(countries), dtype=bool)
    for idx, (country, assoc) in enumerate(zip(countries, associations, strict=True)):
        if not country or not assoc:
            continue
        if country.casefold() == assoc.casefold():
            result[idx] = True
            continue
        mapped = HOST_COUNTRY_TO_ASSOCIATIONS.get(country)
        if mapped is not None and assoc in mapped:
            result[idx] = True
    return pd.Series(result, index=tournament_country.index, dtype=bool)


def assign_split(start_dates: pd.Series) -> pd.Series:
    """Assign chronological train/val/test split labels based on tournament start year."""
    years = pd.to_datetime(start_dates).dt.year
    splits = np.where(
        years <= TRAIN_END_YEAR,
        "train",
        np.where(
            years == VAL_YEAR,
            "val",
            np.where(years == TEST_YEAR, "test", "future"),
        ),
    )
    return pd.Series(splits, index=start_dates.index, dtype="string")


def _clean_tournaments(tournaments_df: pd.DataFrame) -> pd.DataFrame:
    df = tournaments_df.copy()
    df["tournament_id"] = pd.to_numeric(df["tournament_id"], errors="raise").astype("int64")
    df["name"] = df["name"].astype("string").str.strip()
    df["country"] = df["country"].astype("string").str.strip()
    df["start_date"] = pd.to_datetime(df["start_date"], errors="raise")
    df["end_date"] = pd.to_datetime(df["end_date"], errors="raise")
    df["ranking_level"] = df["ranking_level"].astype("string").str.strip()
    return df


def _clean_players(players_df: pd.DataFrame) -> pd.DataFrame:
    df = players_df.copy()
    df["player_id"] = pd.to_numeric(df["player_id"], errors="raise").astype("int64")
    for col in ("name", "gender", "association", "bwf_id", "handed"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
    if "birthday" in df.columns:
        df["birthday"] = pd.to_datetime(df["birthday"], errors="coerce")
    for col in ("height", "weight"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def preprocess_tables(
    tournaments_df: pd.DataFrame,
    players_df: pd.DataFrame,
    matches_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run the full leak-free Men's Singles preprocessing pipeline in memory.

    Returns
    -------
    tuple
        ``(ms_matches, players_clean, tournaments_clean, audit_dict)``
    """
    tournaments = _clean_tournaments(tournaments_df)
    players = _clean_players(players_df)
    matches = matches_df.copy()

    raw_match_count = int(len(matches))

    # 1. Immediately drop post-match leakage columns
    dropped_leakage_cols = [col for col in LEAKAGE_COLUMNS if col in matches.columns]
    matches = matches.drop(columns=dropped_leakage_cols)

    # 2. Filter to Men's Singles (MS)
    matches["type"] = matches["type"].astype("string").str.strip()
    discipline_counts = {
        str(k): int(v) for k, v in matches["type"].value_counts(dropna=False).items()
    }
    ms = matches.loc[matches["type"] == "MS"].copy()
    ms_total_count = int(len(ms))

    # 3. Audit score_format and retain completed BWF21 matches only
    ms["score_format"] = ms["score_format"].astype("string").str.strip()
    score_format_counts = {
        str(k): int(v) for k, v in ms["score_format"].value_counts(dropna=False).items()
    }
    ms = ms.loc[ms["score_format"] == "BWF21"].copy()
    ms_bwf21_count = int(len(ms))

    # Drop any self-match errors if present
    ms["winner_id"] = pd.to_numeric(ms["winner_id"], errors="raise").astype("int64")
    ms["loser_id"] = pd.to_numeric(ms["loser_id"], errors="raise").astype("int64")
    self_match_mask = ms["winner_id"] == ms["loser_id"]
    dropped_self_matches = int(self_match_mask.sum())
    if dropped_self_matches > 0:
        ms = ms.loc[~self_match_mask].copy()

    # 4. Validate and map rounds (zero silent NaNs)
    ms["round"] = ms["round"].astype("string").str.strip()
    observed_rounds = {
        str(k): int(v) for k, v in ms["round"].value_counts(dropna=False).items()
    }
    unmapped_rounds = {
        rnd: cnt for rnd, cnt in observed_rounds.items() if rnd not in ROUND_ORDER
    }
    rare_rounds_observed = {
        rnd: cnt for rnd, cnt in observed_rounds.items() if rnd in RARE_ROUNDS
    }
    if unmapped_rounds:
        ms = ms.loc[ms["round"].isin(ROUND_ORDER)].copy()
    ms["round_order"] = ms["round"].map(ROUND_ORDER).astype("int64")

    # 5. Parse & validate BWF21 score strings
    n_sets_arr: list[int] = []
    w_pts_arr: list[int] = []
    l_pts_arr: list[int] = []
    tot_pts_arr: list[int] = []
    diff_arr: list[int] = []
    share_arr: list[float] = []
    valid_mask: list[bool] = []
    score_error_counts: Counter[str] = Counter()
    score_error_samples: dict[str, list[str]] = {}

    for raw_score in ms["score"].tolist():
        outcome = parse_bwf21_score(raw_score)
        if outcome.parsed is None:
            valid_mask.append(False)
            err = outcome.error or "unknown_score_error"
            score_error_counts[err] += 1
            sample_list = score_error_samples.setdefault(err, [])
            if len(sample_list) < 5:
                sample_list.append(str(raw_score))
        else:
            valid_mask.append(True)
            n_sets_arr.append(outcome.parsed.n_sets)
            w_pts_arr.append(outcome.parsed.winner_points)
            l_pts_arr.append(outcome.parsed.loser_points)
            tot_pts_arr.append(outcome.parsed.total_points)
            diff_arr.append(outcome.parsed.point_diff)
            share_arr.append(outcome.parsed.point_share)

    dropped_bad_scores = int(len(valid_mask) - sum(valid_mask))
    ms = ms.loc[valid_mask].copy()
    ms["score"] = ms["score"].astype("string").str.strip()
    ms["n_sets"] = np.array(n_sets_arr, dtype=np.int64)
    ms["winner_points"] = np.array(w_pts_arr, dtype=np.int64)
    ms["loser_points"] = np.array(l_pts_arr, dtype=np.int64)
    ms["total_points"] = np.array(tot_pts_arr, dtype=np.int64)
    ms["point_diff"] = np.array(diff_arr, dtype=np.int64)
    ms["point_share"] = np.array(share_arr, dtype=np.float64)

    # Coerce numeric/date match columns
    ms["match_date"] = pd.to_datetime(ms["match_date"], errors="raise")
    ms["tournament_id"] = pd.to_numeric(ms["tournament_id"], errors="raise").astype("int64")
    for col in ("duration", "winner_rank", "loser_rank", "winner_elo", "loser_elo"):
        if col in ms.columns:
            ms[col] = pd.to_numeric(ms[col], errors="coerce").astype("float64")

    # 6. Join tournament metadata
    tourn_meta = tournaments[
        ["tournament_id", "name", "country", "start_date", "end_date", "ranking_level"]
    ].rename(
        columns={
            "name": "tournament_name",
            "country": "tournament_country",
        }
    )
    ms = ms.merge(tourn_meta, on="tournament_id", how="left", validate="many_to_one")
    missing_tournament_joins = int(ms["start_date"].isna().sum())
    if missing_tournament_joins > 0:
        ms = ms.loc[ms["start_date"].notna()].copy()

    # 7. Deterministic chronological sort BEFORE constructing sequence-dependent views
    ms = ms.sort_values(
        by=[
            "start_date",
            "tournament_id",
            "round_order",
            "match_date",
            "winner_id",
            "loser_id",
        ],
        ascending=True,
        kind="mergesort",
    ).reset_index(drop=True)

    # 8. Canonical symmetric A/B orientation (player_a_id < player_b_id)
    a_is_winner = ms["winner_id"] < ms["loser_id"]
    ms["player_a_id"] = np.where(a_is_winner, ms["winner_id"], ms["loser_id"]).astype(np.int64)
    ms["player_b_id"] = np.where(a_is_winner, ms["loser_id"], ms["winner_id"]).astype(np.int64)
    ms["y"] = a_is_winner.astype(np.int64)

    ms["points_a"] = np.where(a_is_winner, ms["winner_points"], ms["loser_points"]).astype(np.int64)
    ms["points_b"] = np.where(a_is_winner, ms["loser_points"], ms["winner_points"]).astype(np.int64)
    ms["point_share_a"] = np.where(
        a_is_winner, ms["point_share"], 1.0 - ms["point_share"]
    ).astype(np.float64)

    ms["rank_a"] = np.where(a_is_winner, ms["winner_rank"], ms["loser_rank"]).astype(np.float64)
    ms["rank_b"] = np.where(a_is_winner, ms["loser_rank"], ms["winner_rank"]).astype(np.float64)
    ms["ext_elo_a"] = np.where(a_is_winner, ms["winner_elo"], ms["loser_elo"]).astype(np.float64)
    ms["ext_elo_b"] = np.where(a_is_winner, ms["loser_elo"], ms["winner_elo"]).astype(np.float64)

    # 9. Join player metadata for player_a and player_b
    player_meta_cols = ["player_id", "name", "association", "birthday", "handed"]
    player_meta = players[player_meta_cols]

    ms = ms.merge(
        player_meta.rename(
            columns={
                "player_id": "player_a_id",
                "name": "player_a_name",
                "association": "association_a",
                "birthday": "birthday_a",
                "handed": "handed_a",
            }
        ),
        on="player_a_id",
        how="left",
        validate="many_to_one",
    )
    ms = ms.merge(
        player_meta.rename(
            columns={
                "player_id": "player_b_id",
                "name": "player_b_name",
                "association": "association_b",
                "birthday": "birthday_b",
                "handed": "handed_b",
            }
        ),
        on="player_b_id",
        how="left",
        validate="many_to_one",
    )

    missing_player_a = int(ms["player_a_name"].isna().sum())
    missing_player_b = int(ms["player_b_name"].isna().sum())

    # Ages at match date (years)
    age_a = (ms["match_date"] - ms["birthday_a"]).dt.days / 365.25
    age_b = (ms["match_date"] - ms["birthday_b"]).dt.days / 365.25
    ms["age_a"] = age_a.where((age_a >= 10.0) & (age_a <= 80.0), np.nan).astype("float64")
    ms["age_b"] = age_b.where((age_b >= 10.0) & (age_b <= 80.0), np.nan).astype("float64")

    # Home advantage indicators
    ms["is_home_a"] = compute_is_home(ms["tournament_country"], ms["association_a"])
    ms["is_home_b"] = compute_is_home(ms["tournament_country"], ms["association_b"])

    # Elite tier flag & chronological split
    ms["is_elite"] = ms["ranking_level"].isin(ELITE_LEVELS)
    ms["split"] = assign_split(ms["start_date"])

    # Safety assertions (anti-leakage & orientation invariants)
    for col in LEAKAGE_COLUMNS:
        if col in ms.columns:
            raise AssertionError(f"Leakage column {col!r} leaked into processed output")
    if len(ms) > 0 and not bool((ms["player_a_id"] < ms["player_b_id"]).all()):
        raise AssertionError("Canonical ordering violated: player_a_id < player_b_id failed")

    # Reorder columns cleanly
    ordered_columns = [
        "tournament_id",
        "tournament_name",
        "tournament_country",
        "ranking_level",
        "is_elite",
        "start_date",
        "end_date",
        "match_date",
        "round",
        "round_order",
        "split",
        "winner_id",
        "loser_id",
        "player_a_id",
        "player_b_id",
        "y",
        "score",
        "score_format",
        "duration",
        "n_sets",
        "winner_points",
        "loser_points",
        "total_points",
        "point_diff",
        "point_share",
        "points_a",
        "points_b",
        "point_share_a",
        "rank_a",
        "rank_b",
        "ext_elo_a",
        "ext_elo_b",
        "player_a_name",
        "player_b_name",
        "association_a",
        "association_b",
        "birthday_a",
        "birthday_b",
        "handed_a",
        "handed_b",
        "age_a",
        "age_b",
        "is_home_a",
        "is_home_b",
    ]
    existing_ordered = [c for c in ordered_columns if c in ms.columns]
    ms = ms[existing_ordered]

    split_counts = {str(k): int(v) for k, v in ms["split"].value_counts().items()}
    elite_split_counts = {
        str(k): int(v) for k, v in ms.loc[ms["is_elite"], "split"].value_counts().items()
    }
    year_counts = {
        int(k): int(v)
        for k, v in ms["start_date"].dt.year.value_counts().sort_index().items()
    }

    audit: dict[str, Any] = {
        "raw_counts": {
            "tournaments": int(len(tournaments)),
            "players": int(len(players)),
            "matches_all": raw_match_count,
            "matches_by_discipline": discipline_counts,
        },
        "leakage_columns_dropped": dropped_leakage_cols,
        "ms_filter": {
            "ms_total": ms_total_count,
            "score_format_counts": score_format_counts,
            "ms_bwf21_raw": ms_bwf21_count,
            "dropped_self_matches": dropped_self_matches,
            "dropped_unmapped_rounds": int(sum(unmapped_rounds.values())),
            "dropped_bad_scores": dropped_bad_scores,
            "score_error_breakdown": dict(score_error_counts),
            "score_error_samples": score_error_samples,
            "dropped_missing_tournament_joins": missing_tournament_joins,
            "final_ms_matches": int(len(ms)),
        },
        "rounds": {
            "observed_ms_bwf21_rounds": observed_rounds,
            "unmapped_rounds": unmapped_rounds,
            "rare_rounds_documented": rare_rounds_observed,
        },
        "joins_and_missingness": {
            "missing_player_a_metadata": missing_player_a,
            "missing_player_b_metadata": missing_player_b,
            "missing_rank_a_rate": float(ms["rank_a"].isna().mean()) if len(ms) else 0.0,
            "missing_rank_b_rate": float(ms["rank_b"].isna().mean()) if len(ms) else 0.0,
            "missing_age_a_rate": float(ms["age_a"].isna().mean()) if len(ms) else 0.0,
            "missing_age_b_rate": float(ms["age_b"].isna().mean()) if len(ms) else 0.0,
        },
        "symmetry_check": {
            "y_mean": float(ms["y"].mean()) if len(ms) else 0.0,
            "mean_point_share_a": float(ms["point_share_a"].mean()) if len(ms) else 0.0,
            "all_player_a_lt_player_b": bool((ms["player_a_id"] < ms["player_b_id"]).all())
            if len(ms)
            else True,
        },
        "splits": {
            "all_ms_by_split": split_counts,
            "elite_ms_by_split": elite_split_counts,
            "matches_by_start_year": year_counts,
            "unique_ms_players": int(
                pd.Index(ms["player_a_id"]).union(pd.Index(ms["player_b_id"])).nunique()
            )
            if len(ms)
            else 0,
            "unique_tournaments": int(ms["tournament_id"].nunique()) if len(ms) else 0,
        },
    }

    return ms, players, tournaments, audit


def run_preprocess(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    """Load raw Excel files, run preprocessing, and persist Parquet outputs + audit JSON."""
    tournaments_df = pd.read_excel(raw_dir / "tournaments.xlsx")
    players_df = pd.read_excel(raw_dir / "players.xlsx")
    matches_df = pd.read_excel(raw_dir / "matches.xlsx")

    ms_matches, players_clean, tournaments_clean, audit = preprocess_tables(
        tournaments_df, players_df, matches_df
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ms_matches.to_parquet(processed_dir / "ms_matches.parquet", index=False)
    players_clean.to_parquet(processed_dir / "players.parquet", index=False)
    tournaments_clean.to_parquet(processed_dir / "tournaments.parquet", index=False)

    audit_path = metrics_dir / "preprocess_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return audit
