"""Central configuration for paths, Dataverse IDs, round ordering, splits, and scoring rules."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Repository & Artifact Paths (relative to REPO_ROOT; zero hardcoded Colab paths)
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = REPO_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"

ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"
FIGURES_DIR: Path = ARTIFACTS_DIR / "figures"
METRICS_DIR: Path = ARTIFACTS_DIR / "metrics"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
WEB_EXPORT_DIR: Path = ARTIFACTS_DIR / "web"

# ---------------------------------------------------------------------------
# Harvard Dataverse (Sun & Zhang, Nature Scientific Data, doi:10.7910/DVN/RSAYV5)
# ---------------------------------------------------------------------------
DATAVERSE_DOI: str = "doi:10.7910/DVN/RSAYV5"
DATAVERSE_BASE_URL: str = "https://dataverse.harvard.edu/api/access/datafile"
DATAVERSE_FILES: dict[str, int] = {
    "README.txt": 14100339,
    "codebook.tab": 13898738,
    "tournaments.xlsx": 13898739,
    "players.xlsx": 13898737,
    "matches.xlsx": 13898740,
}

# ---------------------------------------------------------------------------
# Anti-Leakage Columns (dropped immediately upon loading matches)
# ---------------------------------------------------------------------------
LEAKAGE_COLUMNS: tuple[str, ...] = ("winner_next_elo", "loser_next_elo")

# ---------------------------------------------------------------------------
# Chronological Split Boundaries (by tournament.start_date year)
# ---------------------------------------------------------------------------
TRAIN_END_YEAR: int = 2023
INTERNAL_VAL_YEARS: tuple[int, int] = (2022, 2023)
VAL_YEAR: int = 2024
TEST_YEAR: int = 2025
WC_2025_TOURNAMENT_ID: int = 14522

# ---------------------------------------------------------------------------
# Tournament Tiers (Modern & Historical Era Harmonization)
# ---------------------------------------------------------------------------
ELITE_LEVELS: frozenset[str] = frozenset(
    {"OG", "WC", "WTF", "S1000", "S750", "S500", "S300", "S100"}
)
HISTORICAL_ELITE_LEVELS: frozenset[str] = ELITE_LEVELS | frozenset(
    {"SSF", "SSP", "SS", "GPG", "GP"}
)

# Harmonized tier groups spanning 2006-2017 (Super Series / Grand Prix) and
# 2018-2025 (HSBC BWF World Tour) tournament hierarchies.
TIER_GROUP: dict[str, str] = {
    "OG": "majors",
    "WC": "majors",
    "WTF": "tour_finals",
    "SSF": "tour_finals",
    "S1000": "top_tier",
    "SSP": "top_tier",
    "S750": "upper_tier",
    "S500": "upper_tier",
    "SS": "upper_tier",
    "S300": "mid_tier",
    "GPG": "mid_tier",
    "S100": "lower_tier",
    "GP": "lower_tier",
    "IC": "circuit",
    "IS": "circuit",
    "FS": "circuit",
}

DEFAULT_TIER_GROUP: str = "circuit"

TIER_GROUP_WEIGHTS: dict[str, float] = {
    "majors": 1.35,
    "tour_finals": 1.25,
    "top_tier": 1.20,
    "upper_tier": 1.10,
    "mid_tier": 1.00,
    "lower_tier": 0.90,
    "circuit": 0.80,
}

TOURNAMENT_TIER_WEIGHTS: dict[str, float] = {
    tier: TIER_GROUP_WEIGHTS[group] for tier, group in TIER_GROUP.items()
}


def get_tier_group(ranking_level: str | None) -> str:
    """Map a BWF ranking_level code to its harmonized tier group with circuit fallback."""
    if ranking_level is None:
        return DEFAULT_TIER_GROUP
    return TIER_GROUP.get(str(ranking_level).strip(), DEFAULT_TIER_GROUP)


def get_tier_weight(ranking_level: str | None) -> float:
    """Return the harmonized tournament weight for a BWF ranking_level code."""
    return TIER_GROUP_WEIGHTS[get_tier_group(ranking_level)]

# ---------------------------------------------------------------------------
# Scoring Presets: (target_points, cap_points)
# ---------------------------------------------------------------------------
SCORING_3X21: tuple[int, int] = (21, 30)
SCORING_3X15: tuple[int, int] = (15, 21)

# ---------------------------------------------------------------------------
# Explicit Within-Tournament Round Ordering
#
# Covers every observed Men's Singles round in Sun & Zhang (2006-2025):
# - Qualifying rounds (< 0): Q-Round 1..4 -> Q-Quarter-final -> Q-Semi-final -> Q-Final
# - Group stages (0): Group A .. Group P (Olympics & World Tour Finals pools)
# - Main knockout draw (> 0):
#     Round 1 (10) -> Round 2 (20) -> Round 3 (30) -> Round 4 (40) ->
#     Round 5 (45; rare 256-draw event, e.g. tournament_id=13683) ->
#     Quarter-final (50) -> Semi-final (60) ->
#     Rank (62; rare consolation/placement classification matches in early Oceania FS/IS events) ->
#     P.O.3/4 (65; Olympic bronze-medal play-off) ->
#     Final (70)
# ---------------------------------------------------------------------------
ROUND_ORDER: dict[str, int] = {
    "Q-Round 1": -70,
    "Q-Round 2": -60,
    "Q-Round 3": -50,
    "Q-Round 4": -40,
    "Q-Quarter-final": -30,
    "Q-Semi-final": -20,
    "Q-Final": -10,
    **{f"Group {letter}": 0 for letter in "ABCDEFGHIJKLMNOP"},
    "Round 1": 10,
    "Round 2": 20,
    "Round 3": 30,
    "Round 4": 40,
    "Round 5": 45,
    "Quarter-final": 50,
    "Semi-final": 60,
    "Rank": 62,
    "P.O.3/4": 65,
    "Final": 70,
}

# Rare/non-standard rounds documented explicitly in preprocessing audits
RARE_ROUNDS: frozenset[str] = frozenset({"Round 5", "Rank", "P.O.3/4"})

# Host country -> canonical player association(s) for accurate home-advantage matching
# where tournament host labels use city/region or alternate country names.
HOST_COUNTRY_TO_ASSOCIATIONS: dict[str, frozenset[str]] = {
    "Czechia": frozenset({"Czech Republic"}),
    "Great Britain": frozenset({"England", "Scotland", "Wales", "Northern Ireland"}),
    "Jeollabukdo": frozenset({"Korea"}),
    "Macau China": frozenset({"Macau"}),
    "Northern Marianas": frozenset({"Northern Mariana Islands"}),
    "Republique du Bénin": frozenset({"Benin"}),
    "Rome": frozenset({"Italy"}),
    "Saarland": frozenset({"Germany"}),
    "Sarawak": frozenset({"Malaysia"}),
    "Timisoara": frozenset({"Romania"}),
    "Toronto": frozenset({"Canada"}),
    "Vientiane": frozenset({"Lao"}),
}
