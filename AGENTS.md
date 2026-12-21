# AGENTS.md — BWF Men's Singles Probabilistic Rating & Bracket Engine (`bwf-world-champ`)

## Mission & Standards
Build a research-grade, reproducible Python package (`src/bwf_world_champ`) implementing:
1. Strict chronological Men's Singles (MS) match modeling on Sun & Zhang (*Nature Scientific Data*, 2006–2025).
2. A 4-tier probabilistic model ladder culminating in a **Bayesian State-Space (Glicko-2 + Point-Margin) Rating Engine** coupled with an **Exact Absorbing Markov Chain** for BWF rally-point scoring (`3x21` cap 30 and `3x15` cap 21).
3. A tournament-agnostic **Single-Elimination Knockout Bracket Engine** supporting any draw size $N \in \{8, 16, 32, 64\}$ (with `BYE` slots and seeding) via both correlated-skill Monte Carlo and exact $O(N^2)$ bracket DP, plus deterministic match-by-match Pick-'Em output.
4. Static JSON/Plotly exports powering an embedded interactive **Matchup & Bracket Simulator** on `ejc402-jpg.github.io`.

## Hard Engineering & Math Guardrails
- **NEVER touch `_legacy/`**: Keep Summer 2025 legacy files read-only for reference only.
- **ZERO Google Colab artifacts**: Never import `google.colab` or rely on manual file uploads. All paths come from `src/bwf_world_champ/config.py` relative to `REPO_ROOT`.
- **ZERO Temporal Leakage**:
  - Drop `winner_next_elo` and `loser_next_elo` immediately in preprocessing.
  - Sort all matches by `(tournament_start_date, tournament_id, round_order, match_date, winner_id, loser_id)` before sequential rating or rolling-feature computation.
  - Every pre-match feature for match $t$ must use ONLY matches strictly preceding match $t$ (or preceding the current tournament for static pre-tournament ratings when simulating a full bracket).
  - Never fit scalers, calibrators, or hyperparameters on validation/test splits (`train`: 2006–2023, `val/calibrate`: 2024, `test`: 2025).
- **Exact Orientation Symmetry**:
  - Every supervised match row uses canonical ordering (`player_a_id = min(winner_id, loser_id)`, `player_b_id = max(winner_id, loser_id)`, `y = int(winner_id == player_a_id)`).
  - Model predictions must satisfy $\vert{}P(A \succ B) + P(B \succ A) - 1\vert{} < 10^{-9}$ (enforced by unit tests).
- **Exact Markov Chain Verification**:
  - Implement exact dynamic programming on the $(a, b)$ score grid for `(target=21, cap=30)` and `(target=15, cap=21)` best-of-3 matches.
  - Unit tests must verify boundary conditions ($p=0, 0.5, 1$), strict monotonicity in $p$, exact symmetry $M(1-p) = 1 - M(p)$, and agreement with naive Monte Carlo rally simulation within $3\sigma$.
- **Bracket Invariants**:
  - Across any valid draw ($N \in \{8, 16, 32, 64\}$ with optional `BYE`s), $\sum_i P(\text{player } i \text{ wins title}) = 1$, $\sum_i P(\text{player } i \text{ reaches round } r) = 2^{R-r}$, and fixed-skill Monte Carlo must converge to exact $O(N^2)$ tree DP.
- **Code Quality Gates (Run Before Every Commit)**:
  - `uv run pytest` (all tests green)
  - `uv run ruff check .` (zero lint warnings)
  - `uv run mypy src` (strict type checking passes)
- **File Discipline**: Keep functions modular, pure where possible, type-annotated, and vectorized (`numpy`/`scipy`). Never commit large `.xlsx`, `.parquet`, or `.csv` datasets under `data/`.
