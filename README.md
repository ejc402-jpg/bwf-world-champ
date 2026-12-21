# BWF Men's Singles Probabilistic Rating, Markov Scoring & Knockout Bracket Engine

A reproducible, strictly leak-free probabilistic forecasting and knockout tournament simulation package (`bwf-world-champ`) built on **100,975 international BWF Men's Singles matches (2006–2025)** across 1,806 tournaments and 11,321 players.

### Headline 2025 Holdout Results
- **4-Tier Model Progression (Strict Holdout `2025`, trained `2006–2023`, calibrated `2024`):**
  - **All MS (`n = 7,253`):** Log-Loss drops from **`0.6508`** (Tier 0 BWF Rank) and **`0.6024`** (Sun & Zhang published Elo) to **`0.5435`** (Tier 1 Sequential Elo) → **`0.4988`** (Tier 2 Bayesian State-Space) → **`0.4957`** (**Tier 3 Markov Meta**, **`74.6%`** accuracy, **`0.0225`** ECE).
  - **Elite MS World Tour + Majors (`n = 1,733`):** Tier 2 (**`0.5656`** LL, **`70.5%`** Acc, **`0.0341`** ECE) and Tier 3 (**`0.5698`** LL, **`70.2%`** Acc, **`0.0412`** ECE) resolve constant-$K$ Elo's overconfidence (`0.6167` LL, `0.0699` ECE) and beat Sun & Zhang Elo (`0.6030` LL) by **`-0.037` nats**.
- **Zero-Leakage 2025 Paris World Championships (`64`-Draw) Backtest:** Frozen strictly on `2025-08-24`, Tier 3 Pick-'Em predicts the exact final and champion (**SHI Yu Qi** def. **Kunlavut VITIDSARN**, `29.8%` pre-tournament title odds via 50,000 correlated MC draws; `0.75` Top-4 SF and Top-8 QF recall).
- **2027 BWF `3×15` (cap 21) vs. `3×21` (cap 30) Counterfactual:** Holding calibrated per-rally probabilities fixed (*ceteris paribus*), `3×15` increases favorite upset rates by **`+2.9 pp`** (`+13–15%` relative), compresses top-seed World Championships title odds by **`-4.0 pp`** (`-13.2%` relative), increases champion Shannon entropy by **`+0.19`–`+0.20` bits**, and cuts match rallies by **`-29.1%`**.

---

## Summer 2025 Legacy Notebook vs. Refactored Engine

The read-only [`_legacy/`](_legacy/) directory preserves the original Summer 2025 exploratory Google Colab notebook for historical transparency. This refactor resolves five concrete methodological and engineering defects while scaling 540× in sample size:

| Dimension | Summer 2025 Legacy (`_legacy/`) | Refactored `bwf-world-champ` Engine |
|---|---|---|
| **Data & Scope** | 187 player-year summary rows (`all_championship_stats.csv`); manual `google.colab.files.upload()` & hardcoded 2025 `win_rate` overrides | **100,975** validated `MS` `BWF21` matches (`2006–2025`, Sun & Zhang *Nature Scientific Data*); idempotent `httpx` Dataverse pull & Parquet pipeline |
| **Temporal Hygiene** | Random `train_test_split(test_size=0.2)` across 2018–2023 (leaking future seasons & same-year peers) | Strict chronological ordering `(start_date, tournament_id, round_order, match_date, winner_id, loser_id)`, immediate drop of `winner_next_elo`/`loser_next_elo`, strict `2006–2023` / `2024` / `2025` splits |
| **Scaler Mismatch Bug** | `LogisticRegression` trained on **unscaled** `X_train`, then evaluated on **`StandardScaler`-transformed** 2025 `X_new` | Zero-intercept antisymmetric feature scaling fitted strictly on train; verified by unit tests (`|P(A>B) + P(B>A) - 1| < 1e-9`) |
| **Multiclass Ranking Bug** | `predict_tournament` ranked contenders by `probs.max(axis=1)` across 7 classes (a 98%-confident R64 loser ranked #1 for Winner!) | Calibrated pairwise rally probabilities propagated through exact absorbing Markov DP & binary knockout tree |
| **Bracket Topology** | Ignored draw structure completely; sliced sorted list into fixed `1/1/2/4/8/16/32` buckets | Tournament-agnostic single-elimination engine ($N \in \{8, 16, 32, 64\}$ + `BYE`s) via 50k Correlated MC, exact $O(N^2)$ DP, and Pick-'Em |

---

## Mathematical Architecture

1. **Tier 2 — Bayesian State-Space Rating Engine (`models/state_space.py`):**
   - Each player $i$ carries a Gaussian latent skill belief $\theta_{i,t} \sim \mathcal{N}(\mu_{i,t}, \sigma_{i,t}^2)$ initialized on debut with a harmonized tournament-tier prior $(\mu_{\text{debut}}(L), \sigma_{\max}^2)$.
   - **Inactivity variance drift:** $\sigma_{i,t^-}^2 = \min(\sigma_{\max}^2,\, \sigma_{i,t_{\text{prev}}}^2 + \tau_{\text{drift}}^2 \Delta t)$, automatically expanding uncertainty during injuries/layoffs.
   - **Uncertainty-aware Probit win probability:** $P(A \succ B) = \Phi\!\big((\mu_A - \mu_B) / \sqrt{\beta^2 + \sigma_A^2 + \sigma_B^2}\big)$.
   - **Closed-form Gaussian Laplace / EKF update with Markov-mapped MOV:** Combines match result $y$ with exact Markov-mapped rally share $M(s_A; 21, 30)$ via $y_{\text{obs}} = (1 - \alpha_{\text{mov}}) y + \alpha_{\text{mov}} M(s_A)$, assigning strictly larger belief updates to high-$\sigma$ rookies than low-$\sigma$ veterans.
2. **Exact Absorbing Markov Chain (`models/markov.py`):**
   - Exact dynamic programming on the $(a, b)$ score grid for both `3×21` (cap 30) and `3×15` (cap 21), computing single-game win probability $g(p)$, exact best-of-3 match probability $M(p) = g^2(3 - 2g)$, set-score splits (`2-0`, `2-1`, `1-2`, `0-2`), expected rallies $(2 + 2g(1-g))\mathbb{E}[R_{\text{game}}(p)]$, exact analytical derivative $dM/dp$, and Brent's-method inverse $M^{-1}(P_{\text{match}})$.
3. **Tier 3 — Differentiable Markov-Coupled Meta-Model (`models/meta.py`):**
   - Predicts antisymmetric per-rally logit $\eta_{AB} = (w^\top \Delta x_{AB}) / T_{\text{cal}}$ from strictly pre-match features (`z_skill`, `mu_diff`, `recent_point_share_diff`, `h2h_shrunk_diff`, `fatigue_7d_diff`, `rest_log_diff`, `age_diff`, `home_adv_diff`), minimizing L2-regularized match NLL directly through $M(\sigma(\eta); 21, 30)$ via `L-BFGS-B` with exact cancelled gradients, followed by 2024 temperature calibration (`T_cal = 1.0324`).
4. **Tournament-Agnostic Knockout Simulator (`simulation/bracket.py`):**
   - Supports any single-elimination draw $N \in \{8, 16, 32, 64\}$ with optional `BYE`s via **Mode A** vectorized Correlated Latent-Skill Monte Carlo (`50,000` 64-player draws in `0.66s`), **Mode B** exact $O(N^2)$ tree DP (`0.007s`), and **Mode C** deterministic Pick-'Em with 90% credible bands.

---

## Key Empirical Results

### 2025 Holdout Model Ladder (`artifacts/metrics/model_comparison_2025.json`)

| Model | All MS LL (`n=7,253`) | All MS Acc | All MS ECE | Elite MS LL (`n=1,733`) | Elite MS Acc | Elite MS ECE | WC 2025 LL (`n=62`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier 0: Official BWF Rank | `0.6508` | `58.8%` | `0.0370` | `0.6300` | `63.8%` | `0.0316` | `0.4494` |
| External: Sun & Zhang Elo (`400`) | `0.6024` | `69.7%` | `0.0807` | `0.6030` | `67.3%` | `0.0246` | `0.4477` |
| External: Sun & Zhang Elo (Cal 2024) | `0.5930` | `69.7%` | `0.0547` | `0.6205` | `67.3%` | `0.0662` | `0.4567` |
| Tier 1: Sequential Elo (`K=96`) | `0.5435` | `71.7%` | `0.0227` | `0.6167` | `67.9%` | `0.0699` | **`0.4298`** |
| **Tier 2: Bayesian State-Space** | `0.4988` | **`74.6%`** | `0.0239` | **`0.5656`** | **`70.5%`** | **`0.0341`** | `0.4543` |
| **Tier 3: Markov Meta (Cal 2024)** | **`0.4957`** | **`74.6%`** | **`0.0225`** | `0.5698` | `70.2%` | `0.0412` | `0.4447` |

### Tier 2 Component Ablation (Tuned Strictly on `2022–2023` Internal Validation)

| Component Added | `2022–23` Int. Val LL | `2024` Val All LL | `2025` Test All LL (Acc) | `2025` Test Elite LL (Acc / ECE) |
|---|---:|---:|---:|---:|
| `(a)` Base Probit / Laplace EKF | `0.5169` | `0.5356` | `0.5275` (`72.8%`) | `0.5893` (`69.8%` / `0.0559`) |
| `(b)` + Inactivity Variance Drift | `0.5087` | `0.5233` | `0.5180` (`73.4%`) | `0.5765` (`70.3%` / `0.0485`) |
| `(c)` + Tier Debut Priors & Weighting | `0.5049` | `0.5184` | `0.5153` (`73.5%`) | `0.5740` (`69.8%` / `0.0483`) |
| `(d)` **Full Tier 2 (+ Markov MOV)** | **`0.4884`** | **`0.5012`** | **`0.4988` (`74.6%`)** | **`0.5656` (`70.5%` / `0.0341`)** |

![Model Ladder and Calibration](artifacts/figures/calibration_and_tiers.png)

### Multi-Era Bayesian Skill Trajectories (2006–2025)

![Multi-Era Skill Trajectories](artifacts/figures/skill_trajectories.png)

### 2025 Knockout Bracket Backtests & Victor Lai Dark-Horse Case Study

- **2025 Paris World Championships (`64`-draw, frozen `2025-08-24`):** Tier 3 achieves `0.0547` Mean RPS (DP) / `0.0569` (MC), `0.75` Top-4 SF and Top-8 QF recall, and predicts the exact **SHI Yu Qi vs. Kunlavut VITIDSARN** final (`SHI Yu Qi` `29.8%` title odds MC / `39.3%` DP).
- **Victor Lai (`#51`, Canada, `μ = +4.18 ± 0.42`, `n = 75`) Bronze-Medal Diagnostic:** Independent DP assigns only `0.73%` SF probability across his upset path (`#11` Lu Guang Zu `25.6%`, `#38` Jeon Hyeok Jin `35.1%`, `#9` Loh Kean Yew `14.4%`, before pushing `#1` Shi Yu Qi to `13-21 / 22-20 / 21-16`). Correlated latent-skill MC nearly **doubles** his SF odds (`1.44%`) and boosts his Final odds **5×** (`0.05% → 0.25%`) because elevated tournament-form draws persist across rounds.
- **2025 All England Open S1000 (`32`-draw, frozen `2025-03-10`):** Actual champion **SHI Yu Qi** ranked `#2` pre-tournament (`17.9%` MC / `22.3%` DP title odds, `0.1168` Mean RPS) in an upset-heavy draw featuring unseeded finalist **LEE Chia Hao** (`1.07%` final odds).

![2025 Paris World Championships Pre-Tournament Odds](artifacts/figures/wc2025_bracket_odds.png)

### 2027 `3×15` vs. `3×21` Scoring Counterfactual (`artifacts/metrics/counterfactual_3x15.json`)

| Slice / Bracket | Metric | `3×21` (cap 30) | `3×15` (cap 21) | Shift |
|---|---|---:|---:|---:|
| **2025 All MS** (`n=7,253`) | Expected Upset Rate (Fav $\ge 60\%$) | `19.87%` | `22.80%` | **`+2.93 pp`** (`+14.7%` rel) |
| **2025 All MS** (`n=7,253`) | Expected Rallies / Match | `87.6` | `62.1` | **`-29.1%`** |
| **2025 Elite MS** (`n=1,733`) | Expected Upset Rate (Fav $\ge 60\%$) | `22.41%` | `25.33%` | **`+2.92 pp`** (`+13.0%` rel) |
| **Paris WC 2025 (`64`-draw)** | Top Favorite (`SHI Yu Qi`) Title Odds | `30.15%` | `26.17%` | **`-3.98 pp`** (`-13.2%` rel) |
| **Paris WC 2025 (`64`-draw)** | Champion Shannon Entropy $H$ (MC / DP) | `3.749` / `3.148` | `3.937` / `3.504` | **`+0.188`** / **`+0.355` bits** |
| **All England 2025 (`32`-draw)** | Top Favorite (`Viktor AXELSEN`) Title Odds | `28.31%` | `24.85%` | **`-3.46 pp`** (`-12.2%` rel) |
| **All England 2025 (`32`-draw)** | Champion Shannon Entropy $H$ (MC / DP) | `3.562` / `3.021` | `3.764` / `3.378` | **`+0.202`** / **`+0.357` bits** |

![2027 3x15 Scoring Counterfactual](artifacts/figures/counterfactual_3x15.png)

---

## Reproducible CLI Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install locked dependencies
uv sync --locked --dev

# 2. Download Sun & Zhang (2006-2025) raw tables from Harvard Dataverse (idempotent)
uv run bwf ingest

# 3. Clean MS BWF21 matches, parse scores, sort chronologically -> data/processed/
uv run bwf preprocess

# 4. Train full Tier 0-3 model ladder, run Tier 2 ablation & 2024 calibration -> artifacts/models/
uv run bwf train

# 5. Run zero-leakage 2025 Paris WC + All England S1000 backtests & 2027 3x15 counterfactual
uv run bwf evaluate

# 6. Head-to-head matchup forecast (3x21 vs 3x15, fuzzy lookup + cold-start fallback)
uv run bwf predict "SHI Yuqi" "Kunlavut VITIDSARN" --scoring 3x21
uv run bwf predict "SHI Yuqi" "Kunlavut VITIDSARN" --scoring 3x15

# 7. Simulate any valid 8/16/32/64 knockout draw JSON (mc | dp | pickem)
uv run bwf simulate-bracket draws/wc_2025_ms.json --mode mc --n-sims 50000
uv run bwf simulate-bracket draws/wc_2025_ms.json --mode pickem
uv run bwf simulate-bracket draws/all_england_2025_ms.json --scoring 3x15 --mode dp

# 8. Export publication PNG/Plotly JSON figures & compact static Astro web simulator payload
uv run bwf export-viz
uv run bwf export-web

# 9. Quality gates
uv run ruff check . && uv run mypy src && uv run pytest
```

---

## Repository Layout

```text
bwf-world-champ/
├── draws/                          # Canonical verified 2025 knockout draw JSONs (64-draw WC & 32-draw S1000)
├── src/bwf_world_champ/
│   ├── config.py                   # Paths, Dataverse IDs, harmonized tiers, round ordering, scoring presets
│   ├── cli.py                      # Typer CLI (ingest, preprocess, baselines, train, evaluate, predict, simulate-bracket, export-viz, export-web)
│   ├── data/
│   │   ├── ingest.py               # Idempotent Harvard Dataverse downloader
│   │   ├── preprocess.py           # Leak-free MS BWF21 cleaner, score validator, canonical A/B orientation
│   │   └── draws.py                # Single-elimination draw schema & verified top-down reconstructor
│   ├── models/
│   │   ├── markov.py               # Exact absorbing Markov chain DP (3x21 & 3x15), analytical grads & inverse
│   │   ├── baselines.py            # Tier 0 BWF Rank logistic, Sun & Zhang external Elo, Tier 1 Sequential Elo
│   │   ├── state_space.py          # Tier 2 Bayesian State-Space (Probit/Laplace EKF + drift + tier priors + MOV)
│   │   └── meta.py                 # Tier 3 pre-match context + differentiable Markov-coupled meta-model
│   ├── simulation/
│   │   └── bracket.py              # Vectorized Correlated MC, exact O(N^2) tree DP, deterministic Pick-'Em
│   ├── evaluation/
│   │   ├── metrics.py              # Log-Loss, Brier, ECE, ROC-AUC, upset metrics, Tournament RPS
│   │   ├── backtest.py             # Zero-leakage 2025 Paris WC & All England S1000 bracket backtests
│   │   └── counterfactual_3x15.py  # 2027 3x15 vs 3x21 match-level & paired CRN bracket counterfactual
│   └── viz/
│       ├── plots.py                # Publication PNG + compact Plotly JSON figure builders
│       └── web_export.py           # Compact (<200 KB) static JSON bundle for client-side Astro simulator
├── tests/                          # Unit tests covering preprocessing, Markov DP, baselines, Tier 2/3, brackets, counterfactual & viz/web
├── artifacts/
│   ├── figures/                    # Flagship PNG & interactive .plotly.json charts
│   ├── metrics/                    # Audit, model comparison, bracket backtest, and 3x15 counterfactual JSONs
│   └── web/                        # bwf_ms_simulator_data.json (static client-side Astro simulator payload)
└── _legacy/                        # Read-only Summer 2025 Colab exploratory prototype
```

---

## Dataset Citation

Match, tournament, and player records are sourced from:

> Mingchao Sun and Fengkai Zhang (2026). *A Relational Dataset of International Badminton Singles Matches with Ranking and Elo Measures, 2006–2025*. *Nature Scientific Data* / Harvard Dataverse, [`doi:10.7910/DVN/RSAYV5`](https://doi.org/10.7910/DVN/RSAYV5).
