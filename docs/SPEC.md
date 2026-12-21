# Technical Specification: BWF Men's Singles Rating & Knockout Simulation Engine (`bwf-world-champ`)

## 1. Repository Layout

    src/bwf_world_champ/
    ├── __init__.py
    ├── config.py                     # Paths, Dataverse file IDs, splits, tier weights, scoring presets
    ├── data/
    │   ├── ingest.py                 # Idempotent Harvard Dataverse pull -> data/raw/
    │   ├── preprocess.py             # MS filter, score parsing, chronological sort, canonical A/B orientation -> Parquet
    │   └── draws.py                  # Draw schema (N in {8,16,32,64} + BYEs) & automatic 2025 WC draw extractor
    ├── models/
    │   ├── baselines.py              # Tier 0 (BWF Rank logistic), Sun & Zhang external Elo check, Tier 1 (Sequential Elo)
    │   ├── state_space.py            # Tier 2 Bayesian State-Space (Glicko-2 + Inactivity Decay + Point-Margin MOV)
    │   ├── markov.py                 # Exact Absorbing Markov Chain DP for 3x21 (cap 30) & 3x15 (cap 21) + inverse solver
    │   └── meta.py                   # Tier 3 Feature-enhanced rally-probability model + Markov propagation + Isotonic/Platt calibration
    ├── simulation/
    │   └── bracket.py                # Exact O(N^2) tree DP, Correlated-Skill Monte Carlo (N=50k), Deterministic Pick-'Em
    ├── evaluation/
    │   ├── metrics.py                # Log-Loss, Brier, ECE, ROC-AUC, Accuracy, Upset Recall, Tournament RPS
    │   ├── backtest.py               # 2025 full-season & World Tour slice backtest + 2025 Paris WC spotlight
    │   └── counterfactual_3x15.py    # 2027 3x15 vs 3x21 upset-rate & bracket-entropy counterfactual analysis
    ├── viz/
    │   ├── plots.py                  # Static PNGs + interactive Plotly JSON/HTML for Astro MDX
    │   └── web_export.py             # Compact static JSON payload for client-side Astro Matchup & Bracket Simulator
    └── cli.py                        # Typer CLI: ingest, preprocess, train, evaluate, predict, simulate-bracket, export-viz, export-web

---

## 2. Data Source, Schema & Preprocessing (Sun & Zhang, 2006–2025)
- **Source:** Harvard Dataverse `doi:10.7910/DVN/RSAYV5` (*Nature Scientific Data*, 2026):
  - `tournaments.xlsx` (`14100339` README, `13898738` codebook, `13898739` tournaments: 1,847 rows)
  - `players.xlsx` (`13898737`: 19,164 rows)
  - `matches.xlsx` (`13898740`: 178,896 rows)
- **Discipline & Format Filtering:**
  - Filter `type == "MS"`.
  - Keep `score_format == "BWF21"` for standard rating updates and model training/evaluation (log counts of `walkover`, `retirement`, `pt15`, `pt11`, `unknown` in preprocessing audit JSON).
  - Exclude `walkover` and `retirement` from rating updates and performance metrics (injury/forfeit non-merit outcomes).
- **Leakage Removal:** Immediately drop `winner_next_elo` and `loser_next_elo`.
- **Deterministic Chronological Ordering (Fixes Within-Tournament Date Inversions):**
  - Join `matches` with `tournaments` on `tournament_id`.
  - Map `round` strings to an explicit integer `round_order` (Qualifying rounds `< 0` in sequence `Q-Round 1..4, Q-Quarter-final, Q-Semi-final, Q-Final`; Group stages `0`; Main draw `Round 1=10, Round 2=20, Round 3=30, Round 4=40, Quarter-final=50, Semi-final=60, Bronze/3rd=65, Final=70`).
  - Sort globally by `(start_date, tournament_id, round_order, match_date, winner_id, loser_id)`.
- **Score String Parsing (`score`, e.g., `"21-12 / 20-22 / 21-16"`):**
  - Parse into `n_sets` (2 or 3), `winner_points`, `loser_points`, `total_points`, `point_diff = winner_points - loser_points`, and `point_share = winner_points / total_points`.
  - Validate that every `BWF21` set score obeys valid 21-point rules (or flag malformed rows cleanly without crashing).
- **Canonical Symmetric Orientation (For All Modeling & Evaluation):**
  - `player_a_id = min(winner_id, loser_id)`, `player_b_id = max(winner_id, loser_id)`.
  - `y = 1` if `winner_id == player_a_id` else `0`.
  - Store `point_share_a`, `rank_a`, `rank_b`, `ext_elo_a`, `ext_elo_b`, `age_a`, `age_b`, `is_home_a`, `is_home_b`.
- **Strict Chronological Splits (by `tournament.start_date` year):**
  - **Train / Sequential Warmup & Hyperparameter Tuning:** `2006–2023` (with `2022–2023` as internal rolling validation for hyperparameter tuning).
  - **Calibration Split:** `2024`.
  - **Holdout Test Split:** `2025` (reported on both **All MS BWF21 Matches** and **Elite World Tour + Majors Slice**: `OG, WC, WTF, S1000, S750, S500, S300, S100`), plus dedicated spotlight on **2025 BWF World Championships (`tournament_id = 14522`, Paris)**.

---

## 3. Mathematical Formulation & 4-Tier Model Ladder

### Tier 0 — Official BWF Ranking Baseline (Domain Benchmark)
- Transform pre-match rank $r$ via $z(r) = -\log(r + c)$ (with missing-rank indicator $m_r = \mathbb{I}(\text{rank is NaN})$ and imputed tail rank for unranked players).
- Antisymmetric logistic model with zero intercept:
  $$P(A \succ B) = \sigma\!\big(w_1 (z(r_A) - z(r_B)) + w_2 (m_{r_A} - m_{r_B})\big)$$
- Also report **Sun & Zhang Precomputed Elo** (`ext_elo_a - ext_elo_b`) as an external published reference.

### Tier 1 — Sequential Match-Outcome Elo (From Scratch)
- Initialize $\text{Elo}_i = 1500$. For each match chronologically:
  $$E_{AB} = \frac{1}{1 + 10^{-(\text{Elo}_A - \text{Elo}_B)/400}}, \qquad \text{Elo}_A \leftarrow \text{Elo}_A + K(L)\,(y - E_{AB})$$
- Tune $K$ (constant vs. tournament-tier weighted $K(L)$) strictly on 2022–2023 validation Log-Loss.

### Tier 2 — Bayesian State-Space Rating Engine (Glicko-2 + Inactivity Drift + Point-Margin)
Each player $i$ carries a time-varying Gaussian skill belief $\theta_{i,t} \sim \mathcal{N}(\mu_{i,t}, \sigma_{i,t}^2)$ plus volatility $\nu_{i,t}$:
1. **Inactivity Variance Inflation (State Transition):** Between match dates $t_{\text{prev}}$ and $t$ (elapsed days $\Delta t$):
   $$\sigma_{i,t^-}^2 = \min\!\Big(\sigma_{\max}^2,\; \sigma_{i,t_{\text{prev}}}^2 + \tau_{\text{drift}}^2 \cdot \Delta t\Big)$$
   Automatically widens uncertainty for injured or returning players (e.g., Momota, Ginting, Axelsen) and handles unseen/debutant players cleanly via a tournament-tier debut prior $(\mu_{\text{debut}}(L), \sigma_{\max}^2)$.
2. **Uncertainty-Aware Win Probability (Probit / Glicko Integral):**
   $$P(A \succ B) = \Phi\!\left(\frac{\mu_{A,t^-} - \mu_{B,t^-}}{\sqrt{\beta^2 + \sigma_{A,t^-}^2 + \sigma_{B,t^-}^2}}\right)$$
3. **Tournament-Tier & Margin-of-Victory (MOV) Observation Update:**
   Combine binary match outcome $y$ with shrunk rally point-share $s_A = \text{pts}_A / (\text{pts}_A + \text{pts}_B)$ via a convex combination target $\tilde{y} = (1 - \alpha_{\text{mov}})\, y + \alpha_{\text{mov}}\, s_A$ (weighted by tournament tier $w(L)$), updating $(\mu_i, \sigma_i^2)$ via closed-form Laplace/EKF Gaussian filtering steps. Tune $(\beta, \tau_{\text{drift}}, \alpha_{\text{mov}}, w(L))$ strictly on 2022–2023 validation Log-Loss.

### Tier 3 — Exact Absorbing Markov Chain + Feature-Enhanced Meta-Model
1. **Exact Badminton Scoring Propagator (`markov.py`):**
   Given per-rally win probability $p \in [0, 1]$ and rules $(T, C) \in \{(21, 30), (15, 21)\}$:
   - Solve the absorbing Markov chain on score grid $(a, b) \in \{0,\dots,C\}^2$ by exact backward DP:
     - $G(a, b) = 1$ if $(a \ge T \text{ and } a - b \ge 2)$ or $a = C$.
     - $G(a, b) = 0$ if $(b \ge T \text{ and } b - a \ge 2)$ or $b = C$.
     - $G(a, b) = p\, G(a+1, b) + (1-p)\, G(a, b+1)$ otherwise.
   - Single-game win probability $g(p) = G(0, 0)$ and expected rallies $\mathbb{E}[R_{\text{game}}(p)]$.
   - Best-of-3 match win probability and set-count distribution:
     $$P(\text{2-0}) = g^2, \quad P(\text{2-1}) = 2g^2(1-g), \quad M(p; T, C) = g^2(3 - 2g)$$
     $$P(\text{3 sets}) = 2g(1-g)$$
   - Provide exact monotone inverse $p = M^{-1}(P_{\text{match}}; T, C)$ via Brent's method (`scipy.optimize.brentq`) to map rally-level and match-level probabilities interchangeably.
2. **Pre-Match Context & Rally-Skill Meta-Model (`meta.py`):**
   Predict antisymmetric logit of per-rally win probability $p_{AB} = \sigma(\eta_{AB})$ using strictly pre-match antisymmetric features:
   - `mu_diff` ($\mu_A - \mu_B$) and uncertainty-scaled `z_skill = (\mu_A - \mu_B) / \sqrt{\beta^2 + \sigma_A^2 + \sigma_B^2}$
   - `recent_point_share_diff` (exponentially decayed pre-match rally win share over past matches)
   - `h2h_shrunk_diff` (Empirical-Bayes shrunk pre-match H2H differential: $\frac{W_{AB} - L_{AB}}{W_{AB} + L_{AB} + \kappa_{\text{h2h}}}$)
   - `fatigue_diff` (matches & total points played in the prior 7 days / current tournament)
   - `days_since_last_match_diff` (log-transformed rust/rest indicator)
   - `age_diff` & `home_adv_diff` (host country == player association)
   Train a zero-intercept regularized logistic / L2 model (preserving exact antisymmetry $p_{BA} = 1 - p_{AB}$) directly minimizing **match-outcome negative log-likelihood** through the exact differentiable Markov map $M(\sigma(w^\top \Delta x); 21, 30)$ via `scipy.optimize.minimize` (L-BFGS-B), followed by temperature/Platt calibration verified on 2024 validation.

---

## 4. Tournament-Agnostic Single-Elimination Knockout Engine (`simulation/bracket.py`)
Supports **any regular BWF knockout draw** of size $N \in \{8, 16, 32, 64\}$ (e.g., Super 300/500/750/1000 Round of 32 and World Championships Round of 64; explicitly excludes group-stage events like Olympics / HSBC World Tour Finals):
- **Draw JSON Schema:** Ordered list of $N$ Round-1 slots (`player_id`, `name`, `seed`, or `null`/`BYE`), tournament metadata (`name`, `tier`, `date`, `scoring_format`: `"3x21"` or `"3x15"`).
- **Mode A — Correlated Latent-Skill Monte Carlo (`n_sims = 50,000`):**
  - For each simulation $m$, draw every player's tournament skill $\tilde{\theta}_i^{(m)} \sim \mathcal{N}(\mu_i, \sigma_i^2)$ **once per draw**, compute round-by-round match probabilities via the Markov chain (optionally updating in-tournament fatigue), and play out the knockout tree.
  - Outputs exact reaching probabilities $P(\text{R32}), P(\text{R16}), P(\text{QF}), P(\text{SF}), P(\text{Final}), P(\text{Champion})$ per player.
- **Mode B — Exact $O(N^2)$ Tree Dynamic Programming:**
  - Computes analytical advancement probabilities using plug-in match probabilities $P_{ij}$; used both as a fast browser/CLI preview and as a mathematical convergence check for Monte Carlo.
- **Mode C — Deterministic Match-by-Match Pick-'Em Bracket:**
  - Advances the higher-probability winner at every node from Round 1 through Final, outputting every predicted match, win probability, 90% credible interval, and most likely set score (`2-0` vs `2-1`).
- **2025 Paris World Championships Backtest (`tournament_id = 14522`):**
  - Reconstruct the real 64-slot Paris 2025 draw strictly using pre-tournament ratings as of `2025-08-24` (zero leakage).
  - Evaluate predicted round distributions against actual Paris 2025 finishes using **Tournament Rank Probability Score (RPS)**, Champion/Finalist/Semifinalist log-likelihood, and a case-study diagnostic on unseeded bronze medalist **Victor Lai**.

---

## 5. 2027 $3 \times 15$ Scoring Counterfactual (`evaluation/counterfactual_3x15.py`)
- Holding player rally-level win probabilities $p_{ij}$ fixed (*ceteris paribus*, explicitly documenting unmodeled tactical/physiological adaptations as a limitation):
  1. Compare theoretical and empirical upset rates across all 2025 MS matches under $(21, 30)$ vs. $(15, 21)$.
  2. Re-simulate the 2025 Paris World Championships (64-draw) and a representative 2025 Super 1000 (32-draw, e.g., All England 2025) under `3x21` vs. `3x15`, quantifying title-probability compression for top seeds, bracket Shannon entropy gain, and expected match rally reduction.

---

## 6. CLI & Embedded Portfolio Web Export
### Typer CLI (`uv run bwf ...` or `uv run python -m bwf_world_champ.cli ...`)
1. `ingest` — Downloads Sun & Zhang files from Harvard Dataverse (idempotent, skips if cached unless `--force`).
2. `preprocess` — Cleans MS matches, parses scores, sorts chronologically, writes `data/processed/{ms_matches,players,tournaments}.parquet` + audit summary JSON.
3. `train` — Runs sequential Tier 0–3 pipeline (`2006–2023` train, `2024` calibrate), persists fitted model state & player ratings snapshots to `artifacts/models/`.
4. `evaluate` — Evaluates all tiers + Sun & Zhang external Elo on `2025` holdout (overall & elite slice), runs 2025 Paris WC bracket backtest + `3x15` counterfactual, writes JSON tables to `artifacts/metrics/`.
5. `predict <player_a> <player_b> [--scoring 3x21|3x15] [--tier S1000]` — Head-to-head prediction with calibrated win probability, 90% credible band, 2-set vs 3-set split, and cold-start tag for unseen players.
6. `simulate-bracket <draw.json> [--scoring 3x21|3x15] [--n-sims 50000] [--mode mc|dp|pickem]` — Simulates any 8/16/32/64 single-elimination tournament bracket.
7. `export-viz` — Generates static PNGs (`artifacts/figures/*.png`) and interactive Plotly JSONs (`artifacts/figures/*.plotly.json`) for the Astro MDX write-up:
   - `skill_trajectories.plotly.json` (Multi-era MS legends & 2025 contenders: Lin Dan, Lee Chong Wei, Chen Long, Kento Momota, Viktor Axelsen, Shi Yuqi, Kunlavut Vitidsarn, Anders Antonsen, Alex Lanier)
   - `calibration_and_tiers.plotly.json` (Tier 0–3 Log-Loss/Brier/ECE comparison + reliability curve)
   - `wc2025_bracket_odds.plotly.json` (2025 Paris WC predicted round-reaching heatmap vs. actual results)
   - `counterfactual_3x15.plotly.json` ($3 \times 21$ vs. 2027 $3 \times 15$ upset-rate curve & title-odds shift)
8. `export-web` — Exports a compact static JSON payload (`artifacts/web/bwf_ms_simulator_data.json`, <150 KB) containing active top ~150 MS players' latest $(\mu_i, \sigma_i$, recent point share, association, latest rank, top H2H pairs), meta-model weights, and preset draws (`wc_2025_ms` 64-draw + `all_england_2025_ms` 32-draw) so the Astro site (`ejc402-jpg.github.io`) can run an **interactive client-side Matchup & Knockout Bracket Simulator** (with live `3x21` vs. `3x15` toggle) at zero server cost.
