"""Publication-quality Plotly JSON and high-DPI PNG figure builders for Phase 5."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bwf_world_champ.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR
from bwf_world_champ.data.draws import DRAWS_DIR, BracketDraw
from bwf_world_champ.models.meta import TrainedModelBundle
from bwf_world_champ.simulation.bracket import (
    BracketSimulationResult,
    build_pairwise_matrices,
    simulate_bracket_mc,
)

# Editorial portfolio theme (matches ejc402-jpg.github.io: clean white, restrained colorblind-safe)
BG_WHITE: str = "#ffffff"
GRID_COLOR: str = "#e5e5e5"
AXIS_LINE_COLOR: str = "#d4d4d8"
TEXT_PRIMARY: str = "#18181b"
TEXT_MUTED: str = "#52525b"
FONT_FAMILY: str = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

PALETTE: dict[str, str] = {
    "indigo": "#2563eb",
    "teal": "#0f766e",
    "amber": "#d97706",
    "crimson": "#dc2626",
    "slate": "#475569",
    "muted": "#94a3b8",
    "violet": "#7c3aed",
    "emerald": "#059669",
    "rose": "#e11d48",
    "sky": "#0284c7",
}

TRAJECTORY_COLORS: dict[str, str] = {
    "LIN Dan": "#1e293b",
    "LEE Chong Wei": "#64748b",
    "CHEN Long": "#0284c7",
    "Kento MOMOTA": "#dc2626",
    "Viktor AXELSEN": "#2563eb",
    "SHI Yu Qi": "#0f766e",
    "Kunlavut VITIDSARN": "#d97706",
    "Anders ANTONSEN": "#7c3aed",
    "Alex LANIER": "#059669",
    "LOH Kean Yew": "#e11d48",
}

RIBBON_PLAYERS: frozenset[str] = frozenset({"Viktor AXELSEN", "Kento MOMOTA", "SHI Yu Qi"})
VICTOR_LAI_ID: int = 5006581


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


def _round_json(obj: Any, decimals: int = 4) -> Any:
    if isinstance(obj, np.ndarray):
        return _round_json(obj.tolist(), decimals=decimals)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, decimals)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _round_json(v, decimals=decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_json(v, decimals=decimals) for v in obj]
    return obj


def _apply_editorial_layout(
    fig: go.Figure,
    *,
    title: str,
    subtitle: str,
    width: int,
    height: int,
) -> go.Figure:
    fig.update_layout(
        title={
            "text": (
                f"<b>{title}</b><br>"
                f"<span style='font-size:12px;color:{TEXT_MUTED}'>{subtitle}</span>"
            ),
            "x": 0.02,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
            "font": {"size": 17, "color": TEXT_PRIMARY, "family": FONT_FAMILY},
        },
        font={"family": FONT_FAMILY, "size": 12, "color": TEXT_PRIMARY},
        paper_bgcolor=BG_WHITE,
        plot_bgcolor=BG_WHITE,
        width=width,
        height=height,
        margin={"l": 70, "r": 36, "t": 92, "b": 62},
        hoverlabel={
            "bgcolor": "#ffffff",
            "bordercolor": "#cbd5e1",
            "font": {"family": FONT_FAMILY, "size": 12, "color": TEXT_PRIMARY},
        },
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        linecolor=AXIS_LINE_COLOR,
        linewidth=1,
        zeroline=False,
        ticks="outside",
        tickcolor=AXIS_LINE_COLOR,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        linecolor=AXIS_LINE_COLOR,
        linewidth=1,
        zeroline=False,
        ticks="outside",
        tickcolor=AXIS_LINE_COLOR,
    )
    return fig


def _thin_trajectory(points: list[dict[str, Any]], max_points: int = 160) -> list[dict[str, Any]]:
    """Thin dense trajectories while preserving endpoints and local extrema for compact JSON."""
    n = len(points)
    if n <= max_points:
        return points
    step = max(1, n // max_points)
    kept_idx = set(range(0, n, step))
    kept_idx.add(n - 1)
    # Always preserve peak skill point
    peak_idx = max(range(n), key=lambda i: float(points[i]["mu"]))
    kept_idx.add(peak_idx)
    return [points[i] for i in sorted(kept_idx)]


def build_skill_trajectories_figure(
    trajectories: dict[str, list[dict[str, Any]]],
) -> go.Figure:
    """Figure 1: Multi-era BWF Men's Singles Bayesian skill trajectories (2006-2025)."""
    fig = go.Figure()

    # Shaded 2020 COVID tour hiatus highlighting inactivity variance drift
    fig.add_vrect(
        x0="2020-03-15",
        x1="2021-01-15",
        fillcolor="rgba(148,163,184,0.16)",
        line_width=0,
        annotation_text="2020 COVID Tour Hiatus<br>(σ² inactivity drift)",
        annotation_position="top left",
        annotation_font={"size": 10, "color": TEXT_MUTED},
    )

    preferred_order = [
        "LIN Dan",
        "LEE Chong Wei",
        "CHEN Long",
        "Kento MOMOTA",
        "Viktor AXELSEN",
        "SHI Yu Qi",
        "Kunlavut VITIDSARN",
        "Anders ANTONSEN",
        "Alex LANIER",
        "LOH Kean Yew",
    ]
    ordered_names = [n for n in preferred_order if n in trajectories and trajectories[n]]
    for extra in sorted(trajectories.keys()):
        if extra not in ordered_names and extra != "Victor LAI" and trajectories[extra]:
            ordered_names.append(extra)

    for name in ordered_names:
        pts = _thin_trajectory(trajectories[name], max_points=150)
        dates = [p["date"] for p in pts]
        mus = [float(p["mu"]) for p in pts]
        sigmas = [float(p["sigma"]) for p in pts]
        color = TRAJECTORY_COLORS.get(name, PALETTE["slate"])

        if name in RIBBON_PLAYERS:
            upper = [m + s for m, s in zip(mus, sigmas, strict=True)]
            lower = [m - s for m, s in zip(mus, sigmas, strict=True)]
            fig.add_trace(
                go.Scatter(
                    x=dates + dates[::-1],
                    y=upper + lower[::-1],
                    fill="toself",
                    fillcolor=_hex_to_rgba(color, 0.11),
                    line={"color": "rgba(0,0,0,0)"},
                    hoverinfo="skip",
                    showlegend=False,
                    name=f"{name} ±1σ",
                )
            )

        is_focus = name in {"Viktor AXELSEN", "SHI Yu Qi", "Kunlavut VITIDSARN", "Kento MOMOTA"}
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=mus,
                mode="lines",
                name=name,
                line={"color": color, "width": 2.4 if is_focus else 1.7},
                customdata=sigmas,
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    "Date: %{x}<br>"
                    "Latent Skill μ: %{y:.2f}<br>"
                    "Uncertainty σ: ±%{customdata:.2f}<extra></extra>"
                ),
            )
        )

    _apply_editorial_layout(
        fig,
        title="Multi-Era BWF Men's Singles Latent Skill Trajectories (2006–2025)",
        subtitle=(
            "Tier 2 Bayesian State-Space skill μ (in Probit σ_match units; ±1σ ribbons shown "
            "for Axelsen, Momota & Shi Yu Qi)"
        ),
        width=1150,
        height=620,
    )
    fig.update_xaxes(title_text="Match Date", range=["2006-08-01", "2026-02-01"])
    fig.update_yaxes(title_text="Latent Skill Rating μ (β = 1.0)")
    fig.update_layout(
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.14,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
        margin={"l": 70, "r": 36, "t": 92, "b": 105},
    )
    return fig


def build_calibration_and_tiers_figure(
    comparison: dict[str, Any],
) -> go.Figure:
    """Figure 2: 2025 Holdout Model Ladder Log-Loss + Elite MS Reliability Curve."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "2025 Holdout Log-Loss (Lower is Better)",
            "2025 Elite MS Reliability Curve (n = 1,733)",
        ),
        horizontal_spacing=0.11,
        column_widths=[0.52, 0.48],
    )

    model_specs = [
        ("Tier 0<br>BWF Rank", "tier0_bwf_rank", PALETTE["muted"]),
        ("Sun & Zhang<br>Elo (400)", "external_sun_zhang_elo_standard", PALETTE["slate"]),
        ("Tier 1<br>Seq. Elo", "tier1_sequential_elo", PALETTE["amber"]),
        ("Tier 2<br>State-Space", "tier2_bayesian_state_space", PALETTE["teal"]),
        ("Tier 3<br>Markov Meta", "tier3_markov_meta_calibrated", PALETTE["indigo"]),
    ]

    labels = [s[0] for s in model_specs]
    all_ll = [
        float(comparison["models"][s[1]]["metrics"]["test_2025_all"]["log_loss"])
        for s in model_specs
    ]
    elite_ll = [
        float(comparison["models"][s[1]]["metrics"]["test_2025_elite"]["log_loss"])
        for s in model_specs
    ]

    fig.add_trace(
        go.Bar(
            name="All MS 2025 (n=7,253)",
            x=labels,
            y=all_ll,
            marker_color=PALETTE["indigo"],
            text=[f"{v:.4f}" for v in all_ll],
            textposition="outside",
            textfont={"size": 10, "color": TEXT_PRIMARY},
            hovertemplate="<b>%{x}</b><br>All MS Log-Loss: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Elite MS 2025 (n=1,733)",
            x=labels,
            y=elite_ll,
            marker_color=PALETTE["teal"],
            text=[f"{v:.4f}" for v in elite_ll],
            textposition="outside",
            textfont={"size": 10, "color": TEXT_PRIMARY},
            hovertemplate="<b>%{x}</b><br>Elite MS Log-Loss: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Tier 2 monotone ablation callout on Left Panel
    ablation = comparison.get("tier2_component_ablation", {})
    if ablation:
        a_ll = ablation["a_base_ekf"]["metrics"]["test_2025_all"]["log_loss"]
        b_ll = ablation["b_plus_drift"]["metrics"]["test_2025_all"]["log_loss"]
        c_ll = ablation["c_plus_tier_prior"]["metrics"]["test_2025_all"]["log_loss"]
        d_ll = ablation["d_full_tier2"]["metrics"]["test_2025_all"]["log_loss"]
        fig.add_annotation(
            x=3.5,
            y=0.692,
            xref="x1",
            yref="y1",
            text=(
                f"<b>Tier 2 Ablation (All MS LL)</b><br>"
                f"Base EKF {a_ll:.4f} → +Drift {b_ll:.4f}<br>"
                f"→ +Prior {c_ll:.4f} → +MOV <b>{d_ll:.4f}</b>"
            ),
            showarrow=False,
            align="left",
            bgcolor="#f8fafc",
            bordercolor="#cbd5e1",
            borderwidth=1,
            borderpad=5,
            font={"size": 10, "color": TEXT_PRIMARY},
        )

    # Right panel: Perfect diagonal + Elite MS reliability curves
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Perfect Calibration",
            line={"color": "#94a3b8", "dash": "dash", "width": 1.4},
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )

    cal_elite = comparison["calibration_bins_2025"]["test_2025_elite"]
    curve_specs = [
        ("Tier 1 Seq. Elo (ECE=0.070)", "tier1_sequential_elo", PALETTE["amber"], "diamond"),
        ("Tier 2 State-Space (ECE=0.034)", "tier2_state_space", PALETTE["teal"], "square"),
        ("Tier 3 Markov Cal. (ECE=0.041)", "tier3_markov_calibrated", PALETTE["indigo"], "circle"),
    ]
    for cname, ckey, color, symbol in curve_specs:
        bins = [b for b in cal_elite[ckey] if int(b["count"]) >= 5]
        xs = [float(b["mean_pred"]) for b in bins]
        ys = [float(b["empirical_rate"]) for b in bins]
        counts = [int(b["count"]) for b in bins]
        sizes = [max(6.0, min(16.0, 4.5 + math.sqrt(c) * 0.65)) for c in counts]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=cname,
                line={"color": color, "width": 2.0},
                marker={
                    "size": sizes,
                    "symbol": symbol,
                    "color": color,
                    "line": {"width": 1, "color": "#ffffff"},
                },
                customdata=counts,
                hovertemplate=(
                    f"<b>{cname}</b><br>"
                    "Mean Pred: %{x:.3f}<br>"
                    "Empirical Win Rate: %{y:.3f}<br>"
                    "Bin Count: %{customdata}<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

    _apply_editorial_layout(
        fig,
        title="Model Ladder Performance & Elite MS Calibration (2025 Holdout)",
        subtitle=(
            "Strict chronological evaluation: trained 2006–2023, calibrated 2024, tested 2025 "
            "(Tier 2/3 resolve Tier 1's Elite-MS overconfidence)"
        ),
        width=1150,
        height=540,
    )
    fig.update_layout(
        barmode="group",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.17,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 10.5},
        },
        margin={"l": 65, "r": 32, "t": 95, "b": 108},
    )
    fig.update_yaxes(title_text="Binary Log-Loss (nats)", range=[0.44, 0.72], row=1, col=1)
    fig.update_xaxes(title_text="Predicted Win Probability", range=[0.0, 1.0], row=1, col=2)
    fig.update_yaxes(title_text="Observed Win Frequency", range=[0.0, 1.0], row=1, col=2)
    return fig


def build_wc2025_bracket_odds_figure(
    wc_draw: BracketDraw,
    wc_sim: BracketSimulationResult,
) -> go.Figure:
    """Figure 3: 2025 Paris WC pre-tournament round-reaching heatmap + actual finishes."""
    finishes = wc_draw.actual_finishes or {}
    stage_labels = wc_draw.stage_labels  # ("R64", "R32", "R16", "QF", "SF", "Final", "Champion")
    display_cols = list(stage_labels[1:])  # R32 .. Champion

    finish_badge = {
        6: "★ Champion",
        5: "Runner-Up",
        4: "SF (Bronze)",
        3: "QF",
        2: "R16",
        1: "R32",
        0: "R64",
    }

    top16 = list(wc_sim.players[:16])
    victor = wc_sim.player_by_id(VICTOR_LAI_ID)
    selected = list(top16)
    if victor is not None and all(p.player_id != VICTOR_LAI_ID for p in selected):
        selected.append(victor)

    # Reverse for top-down heatmap display (highest title favorite at top)
    selected_rev = list(reversed(selected))

    y_labels: list[str] = []
    z_rows: list[list[float]] = []
    text_rows: list[list[str]] = []
    hover_rows: list[list[str]] = []

    for p in selected_rev:
        act_idx = finishes.get(p.player_id)
        badge = finish_badge.get(act_idx, "—") if act_idx is not None else "—"
        tag = f" [Unseeded | {badge}]" if p.player_id == VICTOR_LAI_ID else f" [{badge}]"
        y_labels.append(f"{p.name}{tag}")

        z_vals = [100.0 * float(p.reach_probs[c]) for c in display_cols]
        z_rows.append(z_vals)
        text_rows.append([f"{v:.1f}%" if v >= 0.05 else "<0.1%" for v in z_vals])
        hover_rows.append(
            [
                f"<b>{p.name}</b> ({p.association or 'N/A'})<br>"
                f"Stage: {col}<br>"
                f"Pre-Tournament Prob: {v:.2f}%<br>"
                f"Actual Paris 2025 Finish: {badge}"
                for col, v in zip(display_cols, z_vals, strict=True)
            ]
        )

    fig = go.Figure(
        data=go.Heatmap(
            z=z_rows,
            x=display_cols,
            y=y_labels,
            text=text_rows,
            texttemplate="%{text}",
            textfont={"size": 10.5, "family": FONT_FAMILY},
            hovertext=hover_rows,
            hoverinfo="text",
            colorscale=[
                [0.0, "#f8fafc"],
                [0.12, "#e0f2fe"],
                [0.35, "#93c5fd"],
                [0.65, "#3b82f6"],
                [1.0, "#1e3a8a"],
            ],
            zmin=0.0,
            zmax=100.0,
            colorbar={
                "title": "Reach Prob (%)",
                "ticksuffix": "%",
                "thickness": 14,
                "len": 0.85,
            },
        )
    )

    # Subtle separator above Victor Lai (row index 0 at bottom of reversed list)
    if victor is not None:
        fig.add_hline(y=0.5, line_width=2.0, line_dash="dot", line_color=PALETTE["crimson"])

    _apply_editorial_layout(
        fig,
        title="2025 Paris World Championships — Pre-Tournament Bracket Odds vs. Actual Finishes",
        subtitle=(
            "Strictly frozen 2025-08-24 Tier 3 Correlated MC (50,000 draws; top 16 contenders + "
            "unseeded bronze medalist Victor Lai)"
        ),
        width=1050,
        height=690,
    )
    fig.update_xaxes(title_text="Tournament Stage Reached", side="top", showgrid=False)
    fig.update_yaxes(title_text="", showgrid=False, automargin=True)
    fig.update_layout(margin={"l": 255, "r": 70, "t": 115, "b": 42})
    return fig


def build_counterfactual_3x15_figure(
    counterfactual: dict[str, Any],
) -> go.Figure:
    """Figure 4: 2027 3x15 vs 3x21 Markov Upset Curves & Tournament Title-Odds Compression."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Exact Absorbing Markov Map: 3×21 vs. 2027 3×15",
            "Title-Odds Compression Across 2025 Brackets (Paired CRN MC)",
        ),
        horizontal_spacing=0.12,
        column_widths=[0.48, 0.52],
    )

    sweep = [row for row in counterfactual["theoretical_sweep_curve"] if row["p_rally"] <= 0.6501]
    pr = [100.0 * float(r["p_rally"]) for r in sweep]
    m21 = [100.0 * float(r["p_win_3x21"]) for r in sweep]
    m15 = [100.0 * float(r["p_win_3x15"]) for r in sweep]
    u_gain = [100.0 * float(r["upset_prob_gain"]) for r in sweep]

    fig.add_trace(
        go.Scatter(
            x=pr,
            y=m21,
            mode="lines",
            name="3×21 (cap 30)",
            line={"color": PALETTE["indigo"], "width": 2.4},
            hovertemplate="Rally Win Prob: %{x:.1f}%<br>3×21 Match Win: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=pr,
            y=m15,
            mode="lines",
            name="2027 3×15 (cap 21)",
            line={"color": PALETTE["amber"], "width": 2.4},
            fill="tonexty",
            fillcolor="rgba(217,119,6,0.14)",
            customdata=u_gain,
            hovertemplate=(
                "Rally Win Prob: %{x:.1f}%<br>"
                "3×15 Match Win: %{y:.2f}%<br>"
                "Upset Lift: +%{customdata:.2f} pp<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    # Mark SHI Yu Qi vs Kunlavut VITIDSARN (p_rally = 52.49%: 68.93% -> 66.29%)
    fig.add_trace(
        go.Scatter(
            x=[52.49, 52.49],
            y=[68.93, 66.29],
            mode="markers",
            name="Shi vs. Vitidsarn (p=52.5%)",
            marker={"size": 8, "color": PALETTE["crimson"], "symbol": "circle"},
            hovertemplate=(
                "<b>Shi Yu Qi vs. Vitidsarn</b><br>p_rally=52.5%, Match=%{y:.2f}%<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=52.49,
        y=68.93,
        ax=12,
        ay=-62,
        xref="x1",
        yref="y1",
        text="Shi vs. Vitidsarn (52.5%)<br>68.9% → 66.3% (-2.6 pp)",
        showarrow=True,
        arrowhead=2,
        arrowcolor=PALETTE["crimson"],
        font={"size": 10, "color": TEXT_PRIMARY},
        bgcolor="#ffffff",
        bordercolor="#fecaca",
        borderwidth=1,
    )

    # Peak upset lift annotation
    peak_row = max(sweep, key=lambda r: float(r["upset_prob_gain"]))
    fig.add_annotation(
        x=100.0 * float(peak_row["p_rally"]),
        y=100.0 * float(peak_row["p_win_3x15"]),
        ax=68,
        ay=56,
        xref="x1",
        yref="y1",
        text=(
            f"Peak Upset Lift: +{100.0 * float(peak_row['upset_prob_gain']):.2f} pp<br>"
            f"at p_rally = {100.0 * float(peak_row['p_rally']):.1f}%"
        ),
        showarrow=True,
        arrowhead=2,
        arrowcolor=PALETTE["amber"],
        font={"size": 10, "color": TEXT_PRIMARY},
        bgcolor="#fffbeb",
        bordercolor="#fde68a",
        borderwidth=1,
    )

    # Right panel: Top contenders across Paris WC 2025 (64) & All England 2025 (32)
    wc_cf = counterfactual["brackets"]["wc_2025_paris_64"]
    ae_cf = counterfactual["brackets"]["all_england_2025_s1000_32"]

    wc_top = wc_cf["top12_player_shifts"][:4]
    ae_top = ae_cf["top12_player_shifts"][:4]

    bar_labels = [f"WC: {p['name']}" for p in wc_top] + [f"AE: {p['name']}" for p in ae_top]
    p21_bars = [100.0 * float(p["title_prob_3x21"]) for p in wc_top + ae_top]
    p15_bars = [100.0 * float(p["title_prob_3x15"]) for p in wc_top + ae_top]
    deltas = [float(p["title_prob_delta_pp"]) for p in wc_top + ae_top]

    fig.add_trace(
        go.Bar(
            name="Title Odds 3×21",
            x=bar_labels,
            y=p21_bars,
            marker_color=PALETTE["indigo"],
            showlegend=False,
            hovertemplate="<b>%{x}</b><br>3×21 Title Odds: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Title Odds 3×15",
            x=bar_labels,
            y=p15_bars,
            marker_color=PALETTE["amber"],
            showlegend=False,
            text=[f"{d:+.1f}pp" for d in deltas],
            textposition="outside",
            textfont={"size": 9.5, "color": TEXT_PRIMARY},
            hovertemplate="<b>%{x}</b><br>3×15 Title Odds: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )

    wc_dh = float(wc_cf["champion_entropy_bits"]["mc_delta_bits"])
    ae_dh = float(ae_cf["champion_entropy_bits"]["mc_delta_bits"])
    wc_rs = float(wc_cf["expected_tournament_rallies"]["saved_pct"])
    ae_rs = float(ae_cf["expected_tournament_rallies"]["saved_pct"])
    fig.add_annotation(
        x=6.1,
        y=31.5,
        xref="x2",
        yref="y2",
        text=(
            f"<b>Bracket-Wide 3×15 Impact</b><br>"
            f"WC 2025: ΔH = +{wc_dh:.2f} bits | Rallies -{wc_rs:.1f}%<br>"
            f"All Eng: ΔH = +{ae_dh:.2f} bits | Rallies -{ae_rs:.1f}%"
        ),
        showarrow=False,
        align="left",
        bgcolor="#f8fafc",
        bordercolor="#cbd5e1",
        borderwidth=1,
        borderpad=5,
        font={"size": 10, "color": TEXT_PRIMARY},
    )

    _apply_editorial_layout(
        fig,
        title="2027 BWF 3×15 Scoring Counterfactual — Upset Amplification & Title-Odds Compression",
        subtitle=(
            "Ceteris paribus Markov propagation holding calibrated Tier 3 per-rally probabilities "
            "p_ij fixed (paired CRN, 50,000 draws)"
        ),
        width=1180,
        height=550,
    )
    fig.update_layout(
        barmode="group",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
        margin={"l": 65, "r": 32, "t": 95, "b": 120},
    )
    fig.update_xaxes(
        title_text="Favorite Per-Rally Win Probability (%)", range=[50.0, 65.0], row=1, col=1
    )
    fig.update_yaxes(
        title_text="Best-of-3 Match Win Probability (%)", range=[48.0, 101.0], row=1, col=1
    )
    fig.update_xaxes(tickangle=-24, tickfont={"size": 10}, row=1, col=2)
    fig.update_yaxes(title_text="Tournament Title Probability (%)", range=[0.0, 36.5], row=1, col=2)
    return fig


_WSL_WINDOWS_BROWSERS: tuple[Path, ...] = (
    Path("/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"),
    Path("/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
)


def _render_png_via_wsl_browser(
    fig: go.Figure,
    png_path: Path,
    *,
    png_scale: int = 2,
) -> bool:
    """Fallback PNG renderer on WSL2 using bundled Plotly JS + Windows headless Chrome/Edge."""
    browser = next((p for p in _WSL_WINDOWS_BROWSERS if p.exists()), None)
    if browser is None:
        return False

    width = int(fig.layout.width or 1100)
    height = int(fig.layout.height or 600)
    html = fig.to_html(
        include_plotlyjs=True,
        full_html=True,
        config={"displayModeBar": False, "staticPlot": True},
    )
    html = html.replace(
        "<body>",
        '<body style="margin:0;padding:0;overflow:hidden;background:#ffffff;">',
        1,
    )

    with tempfile.TemporaryDirectory(prefix="bwf_plot_") as tmp_dir:
        html_path = Path(tmp_dir) / "chart.html"
        html_path.write_text(html, encoding="utf-8")
        win_html = subprocess.check_output(
            ["wslpath", "-w", str(html_path)], text=True
        ).strip()
        win_png = subprocess.check_output(
            ["wslpath", "-w", str(png_path.resolve())], text=True
        ).strip()
        file_url = "file:///" + win_html.replace("\\", "/")
        subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--virtual-time-budget=3000",
                f"--force-device-scale-factor={png_scale}",
                f"--window-size={width},{height}",
                f"--screenshot={win_png}",
                file_url,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return png_path.exists() and png_path.stat().st_size > 0


def save_plotly_and_png(
    fig: go.Figure,
    out_stem: Path,
    *,
    write_png: bool = True,
    png_scale: int = 2,
) -> dict[str, Path]:
    """Persist compact rounded Plotly JSON and optional high-DPI PNG via Kaleido or WSL fallback."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_stem.with_suffix(".plotly.json")
    rounded = _round_json(fig.to_plotly_json(), decimals=4)
    json_path.write_text(
        json.dumps(rounded, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    written: dict[str, Path] = {"plotly_json": json_path}

    if write_png:
        png_path = out_stem.with_suffix(".png")
        try:
            fig.write_image(str(png_path), format="png", scale=png_scale)
        except Exception:
            if not _render_png_via_wsl_browser(fig, png_path, png_scale=png_scale):
                raise
        written["png"] = png_path
    return written


def export_all_figures(
    *,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    draws_dir: Path = DRAWS_DIR,
    figures_dir: Path = FIGURES_DIR,
    write_png: bool = True,
    n_sims: int = 50_000,
    seed: int = 2025,
) -> dict[str, dict[str, Path]]:
    """Build and export all four flagship figures as both PNG and compact Plotly JSON."""
    bundle = TrainedModelBundle.load(models_dir / "bwf_ms_model_bundle.pkl")
    comparison = json.loads(
        (metrics_dir / "model_comparison_2025.json").read_text(encoding="utf-8")
    )
    counterfactual = json.loads(
        (metrics_dir / "counterfactual_3x15.json").read_text(encoding="utf-8")
    )
    wc_draw = BracketDraw.load_json(draws_dir / "wc_2025_ms.json")

    # Compute exact pre-tournament Tier 3 Correlated MC odds for WC 2025 heatmap
    wc_mat = build_pairwise_matrices(
        wc_draw,
        states=bundle.pre_wc2025_states,
        state_space_params=bundle.tier2_params,
        tier3_model=bundle.tier3_model_calibrated,
        contexts=bundle.pre_wc2025_contexts,
        h2h_records=bundle.pre_wc2025_h2h,
        model="tier3",
        scoring_format="3x21",
    )
    wc_sim = simulate_bracket_mc(wc_mat, n_sims=n_sims, correlated=True, seed=seed)

    figs = {
        "skill_trajectories": build_skill_trajectories_figure(bundle.key_trajectories),
        "calibration_and_tiers": build_calibration_and_tiers_figure(comparison),
        "wc2025_bracket_odds": build_wc2025_bracket_odds_figure(wc_draw, wc_sim),
        "counterfactual_3x15": build_counterfactual_3x15_figure(counterfactual),
    }

    outputs: dict[str, dict[str, Path]] = {}
    for name, fig in figs.items():
        outputs[name] = save_plotly_and_png(
            fig, figures_dir / name, write_png=write_png, png_scale=2
        )
    return outputs
