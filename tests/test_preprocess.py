"""Unit tests for Phase 1 data ingestion and Men's Singles preprocessing."""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd
import pytest

from bwf_world_champ.config import LEAKAGE_COLUMNS, ROUND_ORDER
from bwf_world_champ.data.ingest import download_file
from bwf_world_champ.data.preprocess import (
    compute_is_home,
    is_valid_bwf21_set,
    parse_bwf21_score,
    preprocess_tables,
)


def _sample_tournaments() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tournament_id": 1001,
                "name": "All England Open 2023",
                "country": "Great Britain",
                "start_date": "2023-03-14",
                "end_date": "2023-03-19",
                "ranking_level": "S1000",
            },
            {
                "tournament_id": 1002,
                "name": "Malaysia Open 2024",
                "country": "Malaysia",
                "start_date": "2024-01-09",
                "end_date": "2024-01-14",
                "ranking_level": "S1000",
            },
            {
                "tournament_id": 1003,
                "name": "Vientiane International 2025",
                "country": "Vientiane",
                "start_date": "2025-05-01",
                "end_date": "2025-05-04",
                "ranking_level": "IC",
            },
        ]
    )


def _sample_players() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "player_id": 100,
                "name": "Player Alpha",
                "gender": "M",
                "association": "England",
                "birthday": "1996-05-10",
                "bwf_id": 50001,
                "height": 182.0,
                "weight": 74.0,
                "handed": "Right",
            },
            {
                "player_id": 200,
                "name": "Player Beta",
                "gender": "M",
                "association": "Malaysia",
                "birthday": "1998-08-20",
                "bwf_id": "50002",
                "height": 178.0,
                "weight": 70.0,
                "handed": "Left",
            },
            {
                "player_id": 300,
                "name": "Player Gamma",
                "gender": "M",
                "association": "Lao",
                "birthday": "2000-01-15",
                "bwf_id": 50003,
                "height": 175.0,
                "weight": 68.0,
                "handed": "Right",
            },
        ]
    )


class TestScoreParsing:
    def test_two_set_match(self) -> None:
        outcome = parse_bwf21_score("21-15 / 21-12")
        assert outcome.error is None
        assert outcome.parsed is not None
        assert outcome.parsed.n_sets == 2
        assert outcome.parsed.winner_points == 42
        assert outcome.parsed.loser_points == 27
        assert outcome.parsed.total_points == 69
        assert outcome.parsed.point_diff == 15
        assert outcome.parsed.point_share == pytest.approx(42 / 69)

    def test_two_set_whitespace_delimited(self) -> None:
        outcome = parse_bwf21_score("21-18 21-15")
        assert outcome.error is None
        assert outcome.parsed is not None
        assert outcome.parsed.n_sets == 2
        assert outcome.parsed.winner_points == 42
        assert outcome.parsed.loser_points == 33

    def test_three_set_match(self) -> None:
        outcome = parse_bwf21_score("21-12 / 20-22 / 21-16")
        assert outcome.error is None
        assert outcome.parsed is not None
        assert outcome.parsed.n_sets == 3
        assert outcome.parsed.winner_points == 62
        assert outcome.parsed.loser_points == 50
        assert outcome.parsed.total_points == 112
        assert outcome.parsed.point_diff == 12
        assert outcome.parsed.point_share == pytest.approx(62 / 112)

    def test_deuce_and_cap_30_29(self) -> None:
        outcome = parse_bwf21_score("30-29 / 28-30 / 30-28")
        assert outcome.error is None
        assert outcome.parsed is not None
        assert outcome.parsed.n_sets == 3
        assert outcome.parsed.winner_points == 88
        assert outcome.parsed.loser_points == 87
        assert outcome.parsed.total_points == 175
        assert outcome.parsed.point_diff == 1
        assert outcome.parsed.point_share == pytest.approx(88 / 175)

        deuce_outcome = parse_bwf21_score("22-20 / 27-25")
        assert deuce_outcome.error is None
        assert deuce_outcome.parsed is not None
        assert deuce_outcome.parsed.n_sets == 2

    @pytest.mark.parametrize(
        "bad_score",
        [
            None,
            float("nan"),
            "",
            "   ",
            "21-15",
            "21-0 / 21-0 / 21-0",
            "0-21 / 0-21 / 0-21",
            "21-17 / 13-2",
            "16-21 / 14-21",
            "9-21 / 21-9 / 19-21",
            "21-18 / 21-15 / 15-21",
            "31-29 / 21-10",
            "21-20 / 21-10",
            "25-27 / 18-18 / 21-21",
            "21-15 / abc",
        ],
    )
    def test_malformed_and_invalid_scores_rejected(self, bad_score: object) -> None:
        outcome = parse_bwf21_score(bad_score)
        assert outcome.parsed is None
        assert outcome.error is not None

    def test_set_validator_boundaries(self) -> None:
        assert is_valid_bwf21_set(21, 0)
        assert is_valid_bwf21_set(21, 19)
        assert is_valid_bwf21_set(22, 20)
        assert is_valid_bwf21_set(30, 29)
        assert is_valid_bwf21_set(28, 30)
        assert not is_valid_bwf21_set(21, 20)
        assert not is_valid_bwf21_set(30, 27)
        assert not is_valid_bwf21_set(31, 29)
        assert not is_valid_bwf21_set(15, 10)


class TestWithinTournamentRoundOrdering:
    def test_semifinal_dated_after_final_still_sorts_before_final(self) -> None:
        matches = pd.DataFrame(
            [
                {
                    "match_date": "2023-03-18",
                    "tournament_id": 1001,
                    "type": "MS",
                    "round": "Final",
                    "winner_id": 100,
                    "loser_id": 200,
                    "score": "21-18 / 21-16",
                    "score_format": "BWF21",
                    "duration": 48.0,
                    "winner_rank": 5.0,
                    "loser_rank": 8.0,
                    "winner_elo": 2100,
                    "loser_elo": 2050,
                    "winner_next_elo": 2112,
                    "loser_next_elo": 2038,
                },
                {
                    "match_date": "2023-03-19",  # Inverted date: SF dated AFTER Final!
                    "tournament_id": 1001,
                    "type": "MS",
                    "round": "Semi-final",
                    "winner_id": 100,
                    "loser_id": 300,
                    "score": "21-14 / 21-15",
                    "score_format": "BWF21",
                    "duration": 42.0,
                    "winner_rank": 5.0,
                    "loser_rank": 15.0,
                    "winner_elo": 2090,
                    "loser_elo": 1980,
                    "winner_next_elo": 2100,
                    "loser_next_elo": 1970,
                },
                {
                    "match_date": "2023-03-19",
                    "tournament_id": 1001,
                    "type": "MS",
                    "round": "Q-Round 1",
                    "winner_id": 300,
                    "loser_id": 200,
                    "score": "21-19 / 19-21 / 21-17",
                    "score_format": "BWF21",
                    "duration": 65.0,
                    "winner_rank": 15.0,
                    "loser_rank": 8.0,
                    "winner_elo": 1960,
                    "loser_elo": 2060,
                    "winner_next_elo": 1980,
                    "loser_next_elo": 2040,
                },
            ]
        )

        ms, _, _, audit = preprocess_tables(_sample_tournaments(), _sample_players(), matches)
        assert list(ms["round"]) == ["Q-Round 1", "Semi-final", "Final"]
        assert list(ms["round_order"]) == [
            ROUND_ORDER["Q-Round 1"],
            ROUND_ORDER["Semi-final"],
            ROUND_ORDER["Final"],
        ]
        assert not ms["round_order"].isna().any()
        assert audit["rounds"]["unmapped_rounds"] == {}


class TestCanonicalSymmetryAndAntiLeakage:
    def test_canonical_ab_orientation_and_symmetry(self) -> None:
        matches = pd.DataFrame(
            [
                # Match 1: lower ID (100) beats higher ID (200) -> y = 1
                {
                    "match_date": "2023-03-16",
                    "tournament_id": 1001,
                    "type": "MS",
                    "round": "Quarter-final",
                    "winner_id": 100,
                    "loser_id": 200,
                    "score": "21-12 / 21-15",
                    "score_format": "BWF21",
                    "duration": 39.0,
                    "winner_rank": 4.0,
                    "loser_rank": 12.0,
                    "winner_elo": 2200,
                    "loser_elo": 2010,
                    "winner_next_elo": 2208,
                    "loser_next_elo": 2002,
                },
                # Match 2: higher ID (200) beats lower ID (100) -> y = 0
                {
                    "match_date": "2024-01-12",
                    "tournament_id": 1002,
                    "type": "MS",
                    "round": "Semi-final",
                    "winner_id": 200,
                    "loser_id": 100,
                    "score": "21-12 / 21-15",
                    "score_format": "BWF21",
                    "duration": 41.0,
                    "winner_rank": 9.0,
                    "loser_rank": 5.0,
                    "winner_elo": 2120,
                    "loser_elo": 2180,
                    "winner_next_elo": 2135,
                    "loser_next_elo": 2165,
                },
            ]
        )

        ms, _, _, audit = preprocess_tables(_sample_tournaments(), _sample_players(), matches)
        assert len(ms) == 2

        # Anti-leakage guarantee
        for col in LEAKAGE_COLUMNS:
            assert col not in ms.columns
        assert set(audit["leakage_columns_dropped"]) == set(LEAKAGE_COLUMNS)

        # Canonical ordering: player_a_id < player_b_id always
        assert (ms["player_a_id"] == 100).all()
        assert (ms["player_b_id"] == 200).all()

        row0, row1 = ms.iloc[0], ms.iloc[1]
        assert row0["y"] == 1
        assert row1["y"] == 0

        # Exact orientation symmetry on point_share_a
        assert row0["point_share_a"] == pytest.approx(42 / 69)
        assert row1["point_share_a"] == pytest.approx(27 / 69)
        assert row0["point_share_a"] + row1["point_share_a"] == pytest.approx(1.0)

        # Ranks and external Elo map to canonical players A (100) and B (200)
        assert row0["rank_a"] == 4.0 and row0["rank_b"] == 12.0
        assert row0["ext_elo_a"] == 2200.0 and row0["ext_elo_b"] == 2010.0
        assert row1["rank_a"] == 5.0 and row1["rank_b"] == 9.0
        assert row1["ext_elo_a"] == 2180.0 and row1["ext_elo_b"] == 2120.0

        # Home advantage: Match 1 in Great Britain -> England player (A) is home
        assert bool(row0["is_home_a"]) is True
        assert bool(row0["is_home_b"]) is False
        # Match 2 in Malaysia -> Malaysia player (B) is home
        assert bool(row1["is_home_a"]) is False
        assert bool(row1["is_home_b"]) is True

        # Splits
        assert row0["split"] == "train"
        assert row1["split"] == "val"

    def test_discipline_and_format_filtering_and_audit(self) -> None:
        matches = pd.DataFrame(
            [
                # Valid MS BWF21 in 2025 (non-elite IC, host Vientiane -> Lao)
                {
                    "match_date": "2025-05-03",
                    "tournament_id": 1003,
                    "type": "MS",
                    "round": "Final",
                    "winner_id": 300,
                    "loser_id": 100,
                    "score": "21-19 / 21-18",
                    "score_format": "BWF21",
                    "duration": 44.0,
                    "winner_rank": 50.0,
                    "loser_rank": 30.0,
                    "winner_elo": 1800,
                    "loser_elo": 1850,
                    "winner_next_elo": 1815,
                    "loser_next_elo": 1835,
                },
                # Excluded WS match
                {
                    "match_date": "2025-05-03",
                    "tournament_id": 1003,
                    "type": "WS",
                    "round": "Final",
                    "winner_id": 100,
                    "loser_id": 200,
                    "score": "21-10 / 21-10",
                    "score_format": "BWF21",
                    "duration": 30.0,
                    "winner_rank": 10.0,
                    "loser_rank": 20.0,
                    "winner_elo": 1900,
                    "loser_elo": 1800,
                    "winner_next_elo": 1905,
                    "loser_next_elo": 1795,
                },
                # Excluded walkover
                {
                    "match_date": "2025-05-02",
                    "tournament_id": 1003,
                    "type": "MS",
                    "round": "Semi-final",
                    "winner_id": 100,
                    "loser_id": 200,
                    "score": "Walkover",
                    "score_format": "walkover",
                    "duration": None,
                    "winner_rank": 30.0,
                    "loser_rank": 40.0,
                    "winner_elo": 1850,
                    "loser_elo": 1820,
                    "winner_next_elo": 1850,
                    "loser_next_elo": 1820,
                },
                # Excluded retirement
                {
                    "match_date": "2025-05-02",
                    "tournament_id": 1003,
                    "type": "MS",
                    "round": "Semi-final",
                    "winner_id": 300,
                    "loser_id": 200,
                    "score": "21-15 / 8-3 Retired",
                    "score_format": "retirement",
                    "duration": 22.0,
                    "winner_rank": 50.0,
                    "loser_rank": 40.0,
                    "winner_elo": 1800,
                    "loser_elo": 1820,
                    "winner_next_elo": 1810,
                    "loser_next_elo": 1810,
                },
                # Bad score inside BWF21
                {
                    "match_date": "2025-05-01",
                    "tournament_id": 1003,
                    "type": "MS",
                    "round": "Quarter-final",
                    "winner_id": 100,
                    "loser_id": 200,
                    "score": "21-0 / 21-0 / 21-0",
                    "score_format": "BWF21",
                    "duration": 10.0,
                    "winner_rank": 30.0,
                    "loser_rank": 40.0,
                    "winner_elo": 1850,
                    "loser_elo": 1820,
                    "winner_next_elo": 1855,
                    "loser_next_elo": 1815,
                },
            ]
        )

        ms, _, _, audit = preprocess_tables(_sample_tournaments(), _sample_players(), matches)
        assert len(ms) == 1
        assert ms.iloc[0]["split"] == "test"
        assert bool(ms.iloc[0]["is_elite"]) is False
        assert bool(ms.iloc[0]["is_home_b"]) is True  # player_b_id=300 (Lao) in Vientiane
        assert audit["ms_filter"]["ms_total"] == 4
        assert audit["ms_filter"]["score_format_counts"]["walkover"] == 1
        assert audit["ms_filter"]["score_format_counts"]["retirement"] == 1
        assert audit["ms_filter"]["dropped_bad_scores"] == 1
        assert audit["ms_filter"]["final_ms_matches"] == 1

    def test_home_advantage_normalization(self) -> None:
        countries = pd.Series(["Great Britain", "Macau China", "Vientiane", "Denmark"])
        assocs = pd.Series(["Scotland", "Macau", "Lao", "Malaysia"])
        flags = compute_is_home(countries, assocs)
        assert flags.tolist() == [True, True, True, False]


class TestIngestIdempotency:
    def test_download_file_skips_when_cached_and_overwrites_when_forced(
        self, tmp_path: Path
    ) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, content=b"fresh-payload")

        transport = httpx.MockTransport(handler)
        dest = tmp_path / "sample.txt"
        with httpx.Client(transport=transport) as client:
            first = download_file("https://example.test/1", dest, force=False, client=client)
            assert first.status == "downloaded"
            assert dest.read_bytes() == b"fresh-payload"
            assert calls == 1

            second = download_file("https://example.test/1", dest, force=False, client=client)
            assert second.status == "skipped"
            assert calls == 1

            third = download_file("https://example.test/1", dest, force=True, client=client)
            assert third.status == "downloaded"
            assert calls == 2
