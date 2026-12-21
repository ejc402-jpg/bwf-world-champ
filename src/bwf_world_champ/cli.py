"""Command-line interface for bwf-world-champ."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from bwf_world_champ.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    WEB_EXPORT_DIR,
)
from bwf_world_champ.data.draws import DRAWS_DIR, BracketDraw
from bwf_world_champ.data.ingest import ingest_dataverse
from bwf_world_champ.data.preprocess import run_preprocess
from bwf_world_champ.evaluation.backtest import run_bracket_backtests
from bwf_world_champ.evaluation.counterfactual_3x15 import run_counterfactual_3x15
from bwf_world_champ.models.baselines import run_baselines_benchmark
from bwf_world_champ.models.meta import (
    MatchupContext,
    PlayerContextState,
    TrainedModelBundle,
    run_training_pipeline,
)
from bwf_world_champ.models.state_space import PlayerState, cold_start_player_state
from bwf_world_champ.simulation.bracket import (
    BracketSimulationResult,
    PickEmResult,
    parse_scoring_format,
    simulate_draw_with_bundle,
)
from bwf_world_champ.viz.plots import export_all_figures
from bwf_world_champ.viz.web_export import export_web_simulator_data

app = typer.Typer(
    name="bwf",
    help="BWF Men's Singles Probabilistic Rating & Knockout Bracket Simulation Engine.",
    no_args_is_help=True,
)
console = Console()


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def _resolve_player_query(
    query: str,
    bundle: TrainedModelBundle,
    *,
    tier: str,
) -> tuple[PlayerState, PlayerContextState | None, str, str | None, bool]:
    """Resolve a player name or numeric ID against the bundle, falling back to cold-start."""
    stripped = query.strip()
    if stripped.isdigit():
        pid = int(stripped)
        if pid in bundle.latest_2025_states:
            info = bundle.player_directory.get(pid, {})
            return (
                bundle.latest_2025_states[pid],
                bundle.latest_2025_contexts.get(pid),
                str(info.get("name", f"Player {pid}")),
                info.get("association"),
                False,
            )

    norm_q = _normalize_name(stripped)
    exact_matches: list[tuple[int, int, str, str | None]] = []
    fuzzy_candidates: list[tuple[float, int, int, str, str | None]] = []

    for pid, st in bundle.latest_2025_states.items():
        info = bundle.player_directory.get(pid, {})
        pname = str(info.get("name", f"Player {pid}"))
        assoc = info.get("association")
        norm_p = _normalize_name(pname)
        if norm_p == norm_q:
            exact_matches.append((st.n_matches, pid, pname, assoc))
            continue
        score = difflib.SequenceMatcher(None, norm_q, norm_p).ratio()
        if norm_q and norm_q in norm_p:
            score = max(score, 0.88)
        if score >= 0.78:
            fuzzy_candidates.append((score, st.n_matches, pid, pname, assoc))

    if exact_matches:
        exact_matches.sort(key=lambda item: -item[0])
        _, pid, pname, assoc = exact_matches[0]
        return (
            bundle.latest_2025_states[pid],
            bundle.latest_2025_contexts.get(pid),
            pname,
            assoc,
            False,
        )

    if fuzzy_candidates:
        fuzzy_candidates.sort(key=lambda item: (-item[0], -item[1]))
        _, _, pid, pname, assoc = fuzzy_candidates[0]
        return (
            bundle.latest_2025_states[pid],
            bundle.latest_2025_contexts.get(pid),
            pname,
            assoc,
            False,
        )

    # Unseen player -> tournament-tier debut cold-start prior
    synthetic_id = -abs(hash(norm_q)) % 10_000_000 - 1
    cold_state = cold_start_player_state(
        synthetic_id, bundle.tier2_params, ranking_level=tier
    )
    return cold_state, None, f"{stripped} (Unseen Cold-Start)", None, True


@app.command()
def ingest(
    raw_dir: Annotated[
        Path,
        typer.Option(
            "--raw-dir",
            help="Destination directory for raw Harvard Dataverse files.",
        ),
    ] = DATA_RAW_DIR,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Re-download and overwrite existing cached files.",
        ),
    ] = False,
) -> None:
    """Download Sun & Zhang (2006-2025) dataset files from Harvard Dataverse."""
    results = ingest_dataverse(raw_dir=raw_dir, force=force)
    table = Table(title="Dataverse Ingestion Summary")
    table.add_column("File", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Bytes", justify="right")
    for res in results:
        table.add_row(res.filename, res.status, f"{res.bytes_written:,}")
    console.print(table)


@app.command()
def preprocess(
    raw_dir: Annotated[
        Path,
        typer.Option(
            "--raw-dir",
            help="Directory containing raw Excel files.",
        ),
    ] = DATA_RAW_DIR,
    processed_dir: Annotated[
        Path,
        typer.Option(
            "--processed-dir",
            help="Directory where processed Parquet files will be written.",
        ),
    ] = DATA_PROCESSED_DIR,
    metrics_dir: Annotated[
        Path,
        typer.Option(
            "--metrics-dir",
            help="Directory where preprocess_audit.json will be written.",
        ),
    ] = METRICS_DIR,
) -> None:
    """Clean MS BWF21 matches, parse scores, sort chronologically, and export Parquet."""
    console.print(f"[bold]Loading raw Excel files from[/bold] {raw_dir} ...")
    audit = run_preprocess(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        metrics_dir=metrics_dir,
    )
    ms_info = audit["ms_filter"]
    splits = audit["splits"]["all_ms_by_split"]
    console.print(
        f"[green]Done.[/green] Saved {ms_info['final_ms_matches']:,} MS BWF21 matches "
        f"(train={splits.get('train', 0):,}, val={splits.get('val', 0):,}, "
        f"test={splits.get('test', 0):,}) to {processed_dir}"
    )
    console.print(f"Audit written to {metrics_dir / 'preprocess_audit.json'}")


@app.command()
def baselines(
    processed_dir: Annotated[
        Path,
        typer.Option(
            "--processed-dir",
            help="Directory containing ms_matches.parquet.",
        ),
    ] = DATA_PROCESSED_DIR,
    metrics_dir: Annotated[
        Path,
        typer.Option(
            "--metrics-dir",
            help="Directory where baselines_2025.json will be written.",
        ),
    ] = METRICS_DIR,
) -> None:
    """Run Tier 0 (BWF Rank), Sun & Zhang External Elo, and Tier 1 (Sequential Elo)."""
    console.print(f"[bold]Running Phase 2 baselines on[/bold] {processed_dir} ...")
    report = run_baselines_benchmark(
        processed_dir=processed_dir,
        metrics_dir=metrics_dir,
    )

    table = Table(title="2025 Holdout Test Summary (Log-Loss / Brier / Accuracy)")
    table.add_column("Model", style="cyan")
    table.add_column("All MS LL", justify="right")
    table.add_column("All MS Acc", justify="right")
    table.add_column("Elite MS LL", justify="right")
    table.add_column("Elite MS Acc", justify="right")
    table.add_column("WC 2025 LL", justify="right")

    for label, key in (
        ("Tier 0: BWF Rank", "tier0_bwf_rank"),
        ("Ext: Sun & Zhang Elo (400)", "external_sun_zhang_elo_standard"),
        ("Ext: Sun & Zhang Elo (Cal 2024)", "external_sun_zhang_elo_calibrated_2024"),
        ("Tier 1: Sequential Elo", "tier1_sequential_elo"),
    ):
        m = report[key]["metrics"]
        table.add_row(
            label,
            f"{m['test_2025_all']['log_loss']:.4f}",
            f"{m['test_2025_all']['accuracy']:.3f}",
            f"{m['test_2025_elite']['log_loss']:.4f}",
            f"{m['test_2025_elite']['accuracy']:.3f}",
            f"{m['wc_2025_paris']['log_loss']:.4f}",
        )
    console.print(table)
    console.print(f"Report written to {metrics_dir / 'baselines_2025.json'}")


@app.command()
def train(
    processed_dir: Annotated[
        Path,
        typer.Option(
            "--processed-dir",
            help="Directory containing ms_matches.parquet and players.parquet.",
        ),
    ] = DATA_PROCESSED_DIR,
    models_dir: Annotated[
        Path,
        typer.Option(
            "--models-dir",
            help="Directory where bwf_ms_model_bundle.pkl will be written.",
        ),
    ] = MODELS_DIR,
    metrics_dir: Annotated[
        Path,
        typer.Option(
            "--metrics-dir",
            help="Directory where model_comparison_2025.json will be written.",
        ),
    ] = METRICS_DIR,
) -> None:
    """Train Tier 0-3 model ladder, run Tier 2 ablation, calibrate on 2024, and persist bundle."""
    console.print(f"[bold]Running full Tier 0-3 training pipeline on[/bold] {processed_dir} ...")
    _, comparison = run_training_pipeline(
        processed_dir=processed_dir,
        models_dir=models_dir,
        metrics_dir=metrics_dir,
    )

    table = Table(title="2025 Holdout Test Ladder (Log-Loss / Brier / ECE / Accuracy)")
    table.add_column("Model", style="cyan")
    table.add_column("All LL", justify="right")
    table.add_column("All Acc", justify="right")
    table.add_column("All ECE", justify="right")
    table.add_column("Elite LL", justify="right")
    table.add_column("Elite Acc", justify="right")
    table.add_column("Elite ECE", justify="right")
    table.add_column("WC25 LL", justify="right")

    for label, key in (
        ("Tier 0: BWF Rank", "tier0_bwf_rank"),
        ("Ext: Sun & Zhang Elo (400)", "external_sun_zhang_elo_standard"),
        ("Ext: Sun & Zhang Elo (Cal 2024)", "external_sun_zhang_elo_calibrated_2024"),
        ("Tier 1: Sequential Elo", "tier1_sequential_elo"),
        ("Tier 2: Bayesian State-Space", "tier2_bayesian_state_space"),
        ("Tier 3: Markov Meta (Raw)", "tier3_markov_meta_raw"),
        ("Tier 3: Markov Meta (Cal 2024)", "tier3_markov_meta_calibrated"),
    ):
        m = comparison["models"][key]["metrics"]
        table.add_row(
            label,
            f"{m['test_2025_all']['log_loss']:.4f}",
            f"{m['test_2025_all']['accuracy']:.3f}",
            f"{m['test_2025_all']['ece']:.4f}",
            f"{m['test_2025_elite']['log_loss']:.4f}",
            f"{m['test_2025_elite']['accuracy']:.3f}",
            f"{m['test_2025_elite']['ece']:.4f}",
            f"{m['wc_2025_paris']['log_loss']:.4f}",
        )
    console.print(table)
    console.print(f"Model bundle written to {models_dir / 'bwf_ms_model_bundle.pkl'}")
    console.print(f"Comparison report written to {metrics_dir / 'model_comparison_2025.json'}")


@app.command()
def evaluate(
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Directory containing raw Excel files."),
    ] = DATA_RAW_DIR,
    processed_dir: Annotated[
        Path,
        typer.Option("--processed-dir", help="Directory containing processed Parquet files."),
    ] = DATA_PROCESSED_DIR,
    models_dir: Annotated[
        Path,
        typer.Option("--models-dir", help="Directory containing bwf_ms_model_bundle.pkl."),
    ] = MODELS_DIR,
    metrics_dir: Annotated[
        Path,
        typer.Option("--metrics-dir", help="Directory for evaluation JSON outputs."),
    ] = METRICS_DIR,
    draws_dir: Annotated[
        Path,
        typer.Option("--draws-dir", help="Directory containing canonical bracket draw JSONs."),
    ] = DRAWS_DIR,
    n_sims: Annotated[
        int,
        typer.Option("--n-sims", help="Monte Carlo simulations per bracket."),
    ] = 50_000,
) -> None:
    """Run 2025 Paris WC + All England S1000 bracket backtests and 2027 3x15 counterfactual."""
    console.print("[bold]Running zero-leakage 2025 bracket backtests ...[/bold]")
    bt = run_bracket_backtests(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        models_dir=models_dir,
        metrics_dir=metrics_dir,
        draws_dir=draws_dir,
        n_sims=n_sims,
    )

    for key, title in (
        ("wc_2025_paris", "2025 Paris World Championships (64-Draw) Backtest"),
        ("all_england_2025_s1000", "2025 All England Open S1000 (32-Draw) Backtest"),
    ):
        t_rep = bt[key]
        table = Table(title=title)
        table.add_column("Model", style="cyan")
        table.add_column("Mean RPS", justify="right")
        table.add_column("Champ P(Win)", justify="right")
        table.add_column("Top-4 Rec", justify="right")
        table.add_column("Top-8 Rec", justify="right")
        table.add_column("Pick-'Em Acc", justify="right")
        for m_name, m_data in t_rep["models"].items():
            table.add_row(
                m_name,
                f"{m_data['mean_tournament_rps']:.4f}",
                f"{100.0 * m_data['actual_champion']['predicted_title_prob']:.1f}%",
                f"{m_data['top4_sf_recall']:.2f}",
                f"{m_data['top8_qf_recall']:.2f}",
                f"{100.0 * m_data['pickem_bracket_match_accuracy']:.1f}%",
            )
        console.print(table)

    console.print("[bold]Running 2027 3x15 vs 3x21 scoring counterfactual ...[/bold]")
    cf = run_counterfactual_3x15(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        models_dir=models_dir,
        metrics_dir=metrics_dir,
        draws_dir=draws_dir,
        n_sims=n_sims,
    )
    cf_table = Table(title="2027 3x15 vs 3x21 Counterfactual Summary")
    cf_table.add_column("Slice / Bracket", style="cyan")
    cf_table.add_column("Metric", style="white")
    cf_table.add_column("3x21", justify="right")
    cf_table.add_column("3x15", justify="right")
    cf_table.add_column("Delta", justify="right")

    for slice_label, skey in (("2025 All MS", "all_ms"), ("2025 Elite MS", "elite_ms")):
        sm = cf["match_level_2025"][skey]
        cf_table.add_row(
            slice_label,
            "Expected Upset Rate (Fav>=60%)",
            f"{100.0 * sm['expected_upset_rate_3x21']:.2f}%",
            f"{100.0 * sm['expected_upset_rate_3x15']:.2f}%",
            f"+{sm['expected_upset_rate_delta_pp']:.2f} pp",
        )
        cf_table.add_row(
            slice_label,
            "Expected Rallies / Match",
            f"{sm['expected_rallies_per_match_3x21']:.1f}",
            f"{sm['expected_rallies_per_match_3x15']:.1f}",
            f"-{sm['expected_rallies_saved_pct']:.1f}%",
        )

    for b_label, bkey in (
        ("Paris WC 2025 (64)", "wc_2025_paris_64"),
        ("All England 2025 (32)", "all_england_2025_s1000_32"),
    ):
        bm = cf["brackets"][bkey]
        cf_table.add_row(
            b_label,
            f"Top Favorite ({bm['top_favorite']['name']})",
            f"{100.0 * bm['top_favorite']['title_prob_3x21']:.2f}%",
            f"{100.0 * bm['top_favorite']['title_prob_3x15']:.2f}%",
            f"{bm['top_favorite']['delta_pp']:+.2f} pp",
        )
        cf_table.add_row(
            b_label,
            "Champion Entropy H (bits)",
            f"{bm['champion_entropy_bits']['mc_3x21']:.3f}",
            f"{bm['champion_entropy_bits']['mc_3x15']:.3f}",
            f"{bm['champion_entropy_bits']['mc_delta_bits']:+.3f} bits",
        )
    console.print(cf_table)
    console.print(f"Wrote {metrics_dir / 'bracket_backtest_2025.json'}")
    console.print(f"Wrote {metrics_dir / 'counterfactual_3x15.json'}")


@app.command()
def predict(
    player_a: Annotated[str, typer.Argument(help="Player A name or player_id.")],
    player_b: Annotated[str, typer.Argument(help="Player B name or player_id.")],
    scoring: Annotated[
        str,
        typer.Option("--scoring", help="Scoring format: 3x21 or 3x15."),
    ] = "3x21",
    tier: Annotated[
        str,
        typer.Option("--tier", help="Tournament tier (used for cold-start debut priors)."),
    ] = "S1000",
    models_dir: Annotated[
        Path,
        typer.Option("--models-dir", help="Directory containing bwf_ms_model_bundle.pkl."),
    ] = MODELS_DIR,
) -> None:
    """Predict a head-to-head Men's Singles matchup with calibrated CI and set splits."""
    scoring_tuple = parse_scoring_format(scoring)
    bundle = TrainedModelBundle.load(models_dir / "bwf_ms_model_bundle.pkl")

    st_a, ctx_a, name_a, assoc_a, cold_a = _resolve_player_query(player_a, bundle, tier=tier)
    st_b, ctx_b, name_b, assoc_b, cold_b = _resolve_player_query(player_b, bundle, tier=tier)

    # Historical H2H lookup
    if not cold_a and not cold_b:
        if st_a.player_id < st_b.player_id:
            wa, wb = bundle.latest_2025_h2h.get((st_a.player_id, st_b.player_id), (0, 0))
        else:
            wb, wa = bundle.latest_2025_h2h.get((st_b.player_id, st_a.player_id), (0, 0))
    else:
        wa, wb = 0, 0

    pred = bundle.tier3_model_calibrated.predict_matchup(
        st_a,
        st_b,
        ctx_a=ctx_a,
        ctx_b=ctx_b,
        context=MatchupContext(h2h_wins_a=wa, h2h_wins_b=wb),
        scoring=scoring_tuple,
    )
    d = pred.distribution
    lines = [
        f"[bold cyan]{name_a}[/bold cyan] ({assoc_a or 'N/A'})  vs  "
        f"[bold magenta]{name_b}[/bold magenta] ({assoc_b or 'N/A'})",
        f"Scoring Format: [bold]{scoring.lower()}[/bold] (target={scoring_tuple[0]}, "
        f"cap={scoring_tuple[1]})  |  Tier: {tier}  |  "
        f"Coverage: [yellow]{pred.cold_start_tag}[/yellow]",
        "",
        f"Win Prob ({name_a}): [bold green]{100.0 * pred.p_win:.2f}%[/bold green]  "
        f"(90% CI: [{100.0 * pred.p_win_ci_low:.1f}%, {100.0 * pred.p_win_ci_high:.1f}%])",
        f"Win Prob ({name_b}): [bold]{100.0 * (1.0 - pred.p_win):.2f}%[/bold]",
        f"Per-Rally Win Prob ({name_a}): {100.0 * pred.p_rally:.2f}%",
        "",
        f"Set Score Splits ({name_a} perspective):  "
        f"2-0: {100.0 * d.p_2_0:.1f}%  |  2-1: {100.0 * d.p_2_1:.1f}%  |  "
        f"1-2: {100.0 * d.p_1_2:.1f}%  |  0-2: {100.0 * d.p_0_2:.1f}%",
        f"3-Set Match Prob: {100.0 * d.p_three_sets:.1f}%  |  "
        f"Expected Rallies: {d.expected_rallies:.1f}",
        "",
        f"Skill State ({name_a}): mu={st_a.mu:+.3f} ± {st_a.sigma:.3f} (n={st_a.n_matches})",
        f"Skill State ({name_b}): mu={st_b.mu:+.3f} ± {st_b.sigma:.3f} (n={st_b.n_matches})",
        f"Recorded H2H ({name_a} - {name_b}): {wa} - {wb}",
    ]
    console.print(Panel("\n".join(lines), title="BWF Men's Singles Matchup Forecast"))


@app.command("simulate-bracket")
def simulate_bracket(
    draw_path: Annotated[Path, typer.Argument(help="Path to a valid draw JSON (N in 8,16,32,64).")],
    scoring: Annotated[
        str,
        typer.Option("--scoring", help="Scoring format: 3x21 or 3x15."),
    ] = "3x21",
    n_sims: Annotated[
        int,
        typer.Option("--n-sims", help="Number of Monte Carlo draws when --mode mc."),
    ] = 50_000,
    mode: Annotated[
        str,
        typer.Option("--mode", help="Simulation mode: mc | dp | pickem."),
    ] = "mc",
    model: Annotated[
        str,
        typer.Option("--model", help="Rating model: tier3 | tier2."),
    ] = "tier3",
    snapshot: Annotated[
        str | None,
        typer.Option(
            "--snapshot",
            help="Rating snapshot: latest_2025 or pre_wc2025 (auto pre_wc2025 for wc_2025_ms).",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional path to save full JSON output."),
    ] = None,
    models_dir: Annotated[
        Path,
        typer.Option("--models-dir", help="Directory containing bwf_ms_model_bundle.pkl."),
    ] = MODELS_DIR,
) -> None:
    """Simulate any 8/16/32/64 single-elimination knockout bracket (MC, Exact DP, or Pick-'Em)."""
    draw = BracketDraw.load_json(draw_path)
    bundle = TrainedModelBundle.load(models_dir / "bwf_ms_model_bundle.pkl")
    resolved_snapshot = (
        snapshot
        if snapshot is not None
        else ("pre_wc2025" if draw.draw_id == "wc_2025_ms" else "latest_2025")
    )

    res = simulate_draw_with_bundle(
        draw,
        bundle,
        snapshot=resolved_snapshot,
        model=model,
        scoring_format=scoring,
        mode=mode,
        n_sims=n_sims,
    )

    if isinstance(res, PickEmResult):
        table = Table(
            title=(
                f"Pick-'Em Bracket: {res.tournament_name} ({res.scoring_format}, "
                f"{res.model_name}, snapshot={resolved_snapshot})"
            )
        )
        table.add_column("Round", style="cyan")
        table.add_column("Matchup")
        table.add_column("Winner", style="green")
        table.add_column("Win Prob", justify="right")
        table.add_column("90% CI", justify="right")
        table.add_column("Likely", justify="center")
        table.add_column("E[Rallies]", justify="right")

        # Show QF onward cleanly for large 64-draws, or all matches for <= 16 draws
        display_matches = (
            [m for m in res.matches if m.round_index >= draw.n_rounds - 3]
            if draw.draw_size >= 32
            else list(res.matches)
        )
        for m in display_matches:
            win_p = m.p_win_a if m.predicted_winner_id == m.player_a_id else (1.0 - m.p_win_a)
            ci_lo = (
                m.p_win_a_ci_low
                if m.predicted_winner_id == m.player_a_id
                else (1.0 - m.p_win_a_ci_high)
            )
            ci_hi = (
                m.p_win_a_ci_high
                if m.predicted_winner_id == m.player_a_id
                else (1.0 - m.p_win_a_ci_low)
            )
            table.add_row(
                m.round_name,
                f"{m.player_a_name} vs {m.player_b_name}",
                m.predicted_winner_name,
                f"{100.0 * win_p:.1f}%",
                f"[{100.0 * ci_lo:.0f}%, {100.0 * ci_hi:.0f}%]",
                m.most_likely_score,
                f"{m.expected_rallies:.1f}",
            )
        console.print(table)
        console.print(
            f"[bold green]Predicted Champion:[/bold green] {res.champion_name} "
            f"(def. {res.runner_up_name}) | Played matches: {len(res.matches)} | "
            f"Total E[Rallies]: {res.total_expected_rallies:,.0f}"
        )
    else:
        assert isinstance(res, BracketSimulationResult)
        stages = res.stage_labels
        show_stages = stages[-4:]  # QF, SF, Final, Champion
        table = Table(
            title=(
                f"Advancement Odds: {res.tournament_name} ({res.scoring_format}, "
                f"{res.mode}, {res.model_name}, H={res.champion_entropy_bits:.2f} bits)"
            )
        )
        table.add_column("#", justify="right")
        table.add_column("Player", style="cyan")
        table.add_column("Assoc")
        for stg in show_stages:
            table.add_column(stg, justify="right")
        for rank_idx, p in enumerate(res.players[:16], start=1):
            row = [str(rank_idx), p.name, p.association or "-"]
            row.extend(f"{100.0 * p.reach_probs[stg]:.1f}%" for stg in show_stages)
            table.add_row(*row)
        console.print(table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
        console.print(f"Saved simulation JSON to {output}")


@app.command("export-viz")
def export_viz(
    models_dir: Annotated[
        Path,
        typer.Option("--models-dir", help="Directory containing bwf_ms_model_bundle.pkl."),
    ] = MODELS_DIR,
    metrics_dir: Annotated[
        Path,
        typer.Option("--metrics-dir", help="Directory containing evaluation JSON metrics."),
    ] = METRICS_DIR,
    draws_dir: Annotated[
        Path,
        typer.Option("--draws-dir", help="Directory containing canonical bracket draw JSONs."),
    ] = DRAWS_DIR,
    figures_dir: Annotated[
        Path,
        typer.Option("--figures-dir", help="Output directory for PNG & Plotly JSON figures."),
    ] = FIGURES_DIR,
    no_png: Annotated[
        bool,
        typer.Option("--no-png", help="Skip Kaleido PNG rendering and export Plotly JSON only."),
    ] = False,
) -> None:
    """Export all 4 flagship figures as high-DPI PNG and compact interactive Plotly JSON."""
    console.print(f"[bold]Exporting publication figures to[/bold] {figures_dir} ...")
    outputs = export_all_figures(
        models_dir=models_dir,
        metrics_dir=metrics_dir,
        draws_dir=draws_dir,
        figures_dir=figures_dir,
        write_png=not no_png,
    )
    table = Table(title="Exported Figures Summary")
    table.add_column("Figure", style="cyan")
    table.add_column("Format")
    table.add_column("Path")
    table.add_column("Size", justify="right")
    for name, paths in outputs.items():
        for fmt, path in paths.items():
            size_kb = path.stat().st_size / 1024.0
            table.add_row(name, fmt, path.name, f"{size_kb:.1f} KB")
    console.print(table)


@app.command("export-web")
def export_web(
    processed_dir: Annotated[
        Path,
        typer.Option("--processed-dir", help="Directory containing ms_matches.parquet."),
    ] = DATA_PROCESSED_DIR,
    models_dir: Annotated[
        Path,
        typer.Option("--models-dir", help="Directory containing bwf_ms_model_bundle.pkl."),
    ] = MODELS_DIR,
    draws_dir: Annotated[
        Path,
        typer.Option("--draws-dir", help="Directory containing canonical bracket draw JSONs."),
    ] = DRAWS_DIR,
    web_export_dir: Annotated[
        Path,
        typer.Option("--web-dir", help="Output directory for static Astro web simulator JSON."),
    ] = WEB_EXPORT_DIR,
    top_n_active: Annotated[
        int,
        typer.Option("--top-n", help="Number of top active 2024-2025 MS players to export."),
    ] = 150,
) -> None:
    """Export compact static JSON payload for client-side Astro Matchup & Bracket Simulator."""
    console.print(f"[bold]Building static Astro simulator payload in[/bold] {web_export_dir} ...")
    out_path, payload = export_web_simulator_data(
        processed_dir=processed_dir,
        models_dir=models_dir,
        draws_dir=draws_dir,
        web_export_dir=web_export_dir,
        top_n_active=top_n_active,
    )
    size_kb = out_path.stat().st_size / 1024.0
    preset_summary = ", ".join(
        f"{k} ({v['draw_size']}-draw)" for k, v in payload["preset_draws"].items()
    )
    console.print(
        f"[green]Done.[/green] Wrote {out_path} ({size_kb:.1f} KB) | "
        f"players={payload['metadata']['n_players']}, "
        f"h2h_pairs={payload['metadata']['n_h2h_pairs']}, "
        f"golden_checks={len(payload['golden_checks'])}, "
        f"presets=({preset_summary})"
    )


if __name__ == "__main__":
    app()
