"""Command-line interface for bwf-world-champ."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from bwf_world_champ.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, METRICS_DIR
from bwf_world_champ.data.ingest import ingest_dataverse
from bwf_world_champ.data.preprocess import run_preprocess
from bwf_world_champ.models.baselines import run_baselines_benchmark

app = typer.Typer(
    name="bwf",
    help="BWF Men's Singles Probabilistic Rating & Knockout Bracket Simulation Engine.",
    no_args_is_help=True,
)
console = Console()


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


if __name__ == "__main__":
    app()
