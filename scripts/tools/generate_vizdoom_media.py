#!/usr/bin/env python3
"""Generate publication-ready VizdoomTakeCover-v0 charts and before/after visuals.

Modes:
  --charts : CPU-only. Reads `docs/data/vizdoom_verified_results.json` and renders
             the 4 high-DPI editorial PNG charts into `docs/assets/vizdoom/`.
  --media  : Requires JAX + ViZDoom + local checkpoints. Evaluates the solved
             incumbent (`reproduction_refined_selected`) and Nov 2025 broken
             baseline on matched seed 30000 to generate:
               - `docs/assets/vizdoom/solved_agent_seed30000.gif`
               - `docs/assets/vizdoom/solved_vs_broken_grid.png`
  --all    : Runs both `--charts` and `--media`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Editorial colorblind-friendly palette
INK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"
PANEL_BG = "#FFFFFF"
CRIMSON = "#DC2626"
CRIMSON_SOFT = "#FEE2E2"
AMBER = "#D97706"
AMBER_SOFT = "#FEF3C7"
COBALT = "#2563EB"
COBALT_SOFT = "#DBEAFE"
TEAL = "#0D9488"
TEAL_SOFT = "#CCFBF1"
PURPLE = "#7C3AED"
GREEN = "#16A34A"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 13.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelcolor": SLATE,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": PANEL_BG,
            "figure.facecolor": "#FFFFFF",
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "grid.color": GRID,
            "grid.linewidth": 0.75,
            "grid.linestyle": "-",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9.2,
            "savefig.dpi": 220,
            "savefig.facecolor": "#FFFFFF",
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=0.85)


# =============================================================================
# Chart 1: Port Bug Waterfall (doom-py 0.0.15 -> ViZDoom 1.2.4)
# =============================================================================
def plot_port_bug_waterfall(data: dict[str, Any], out_dir: Path) -> Path:
    tb = data["track_b_public_reference"]
    lad = tb["r5_compatibility_ladder"]
    w0_pooled = tb["w0_30_cohorts"]["pooled"]["mean"]

    stages = [
        {
            "name": "Literal Modern Port\n(skill=5, BGR24)",
            "mean": lad["skill5_bgr"]["mean"],
            "se": lad["skill5_bgr"]["se"],
            "sd": lad["skill5_bgr"]["std_population"],
            "color": CRIMSON,
            "note": "ViZDoom 1.2.4 honors skill=5\n& returns true BGR bytes",
        },
        {
            "name": "Fix 1: Difficulty Clamp\n(skill=4, BGR24)",
            "mean": lad["skill4_bgr"]["mean"],
            "se": lad["skill4_bgr"]["se"],
            "sd": lad["skill4_bgr"]["std_population"],
            "color": AMBER,
            "note": "2016 doom-py silently\nclamped setSkill(5) to 4",
        },
        {
            "name": "Fix 2: Byte Order Fix\n(skill=4, RGB24)",
            "mean": lad["skill4_rgb24"]["mean"],
            "se": lad["skill4_rgb24"]["se"],
            "sd": lad["skill4_rgb24"]["std_population"],
            "color": TEAL,
            "note": "2016 doom-py BGR24\nactually emitted R,G,B bytes",
        },
    ]

    skill_delta = lad["paired_skill_fix_delta"]
    color_delta = lad["paired_color_fix_delta"]

    fig, ax = plt.subplots(figsize=(10.2, 5.9))
    style_axes(ax, grid_axis="y")

    xs = np.array([0.0, 1.0, 2.0])
    means = [s["mean"] for s in stages]
    ses = [s["se"] for s in stages]
    colors = [s["color"] for s in stages]

    # Reference lines
    ax.axhline(750, color=GREEN, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
    ax.text(
        -0.44,
        766,
        "Solve threshold (750)",
        color=GREEN,
        fontsize=9.2,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.axhline(w0_pooled, color=SLATE, linestyle=":", linewidth=1.2, alpha=0.75, zorder=2)
    ax.text(
        -0.44,
        w0_pooled + 16,
        f"w0 3,000-game pooled mean ({w0_pooled:.1f})",
        color=SLATE,
        fontsize=9.0,
        ha="left",
        va="bottom",
    )

    bars = ax.bar(
        xs,
        means,
        width=0.50,
        color=colors,
        edgecolor=INK,
        linewidth=0.8,
        alpha=0.92,
        zorder=3,
    )
    ax.errorbar(
        xs,
        means,
        yerr=ses,
        fmt="none",
        ecolor=INK,
        elinewidth=1.4,
        capsize=5,
        capthick=1.3,
        zorder=4,
    )

    # Value labels above bars (cleanly stacked with zero overlap)
    for x, s in zip(xs, stages):
        y_top = s["mean"] + s["se"] + 24
        ax.text(
            x,
            y_top,
            f"{s['mean']:.1f}",
            ha="center",
            va="bottom",
            fontsize=13.0,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            x,
            y_top + 66,
            f"(SD {s['sd']:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=MUTED,
        )

    # Waterfall step 1 arrow (+116.7)
    ax.annotate(
        "",
        xy=(0.74, means[1]),
        xytext=(0.26, means[0]),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.8, connectionstyle="arc3,rad=-0.18"),
        zorder=5,
    )
    ax.text(
        0.50,
        means[1] + 105,
        f"+{skill_delta['mean_delta']:.1f} steps\n(skill clamp)",
        ha="center",
        va="bottom",
        fontsize=9.1,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=AMBER_SOFT, edgecolor=AMBER, lw=0.9),
    )

    # Waterfall step 2 highlight bracket (+755.1 RGB/BGR fix)
    ax.plot([1.25, 1.56], [means[1], means[1]], color=TEAL, lw=1.2, ls="--", zorder=4)
    ax.plot([1.56, 1.74], [means[2], means[2]], color=TEAL, lw=1.2, ls="--", zorder=4)
    ax.annotate(
        "",
        xy=(1.56, means[2]),
        xytext=(1.56, means[1]),
        arrowprops=dict(arrowstyle="<|-|>", color=TEAL, lw=2.2),
        zorder=5,
    )
    ci_lo, ci_hi = color_delta["bootstrap95_ci"]
    ax.text(
        1.52,
        (means[1] + means[2]) / 2 + 10,
        f"+{color_delta['mean_delta']:.1f} steps\nRGB/BGR enum fix\n95% CI [+{ci_lo:.1f}, +{ci_hi:.1f}]",
        ha="right",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.40", facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.1),
    )

    # Explanatory captions under x-axis labels
    ax.set_xticks(xs)
    ax.set_xticklabels([s["name"] for s in stages], fontsize=10.0, fontweight="bold", color=INK)
    ax.set_xlim(-0.52, 2.48)
    ax.set_ylim(0, 1240)
    ax.set_ylabel("Mean Real Survival Steps (n = 100 matched seeds, ±1 SE)")

    fig.suptitle(
        "Two Silent 2016 doom-py -> ViZDoom 1.2.4 Bugs Hid +871.8 Survival Steps",
        x=0.09,
        y=0.96,
        ha="left",
        fontsize=14.0,
        fontweight="bold",
        color=INK,
    )
    ax.set_title(
        "Unchanged public weights (WorldModelsExperiments@fd982b9; JAX port max |diff| <= 1.34e-5), seeds 120000-120099",
        loc="left",
        fontsize=9.3,
        fontweight="normal",
        color=MUTED,
        pad=10,
    )
    fig.text(
        0.09,
        0.018,
        "Note: Our own-world Track A wrapper already used skill=4 and RGB24; these mismatches hit only when porting legacy doom-py 0.0.15 recipes to ViZDoom 1.2.4.",
        fontsize=8.2,
        color=MUTED,
        style="italic",
    )

    fig.subplots_adjust(left=0.09, right=0.97, top=0.865, bottom=0.145)
    out_path = out_dir / "port_bug_waterfall.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# =============================================================================
# Chart 2: 30-Cohort (N=3,000) w0 Distribution vs Own-World 5-Cohort Incumbent
# =============================================================================
def plot_w0_30_cohorts_distribution(data: dict[str, Any], out_dir: Path) -> Path:
    ta_inc = data["track_a_own_world"]["canonical_incumbent"]
    tb_w0 = data["track_b_public_reference"]["w0_30_cohorts"]

    w0_means = np.array([c["mean"] for c in tb_w0["cohorts"]], dtype=np.float64)
    w0_pooled = tb_w0["pooled"]["mean"]
    w0_se = tb_w0["pooled"]["se"]
    w0_sd_ep = tb_w0["pooled"]["std_population"]
    w0_ci = tb_w0["pooled"]["stratified_bootstrap95_ci"]

    inc_means = np.array([c["mean"] for c in ta_inc["cohorts"]], dtype=np.float64)
    inc_pooled = ta_inc["pooled"]["mean"]
    inc_se = ta_inc["pooled"]["se"]
    inc_ci = ta_inc["pooled"]["stratified_bootstrap95_ci"]

    se_100 = w0_sd_ep / 10.0  # 55.58

    fig, (ax_hist, ax_strip) = plt.subplots(
        2,
        1,
        figsize=(10.5, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.7, 1.35], "hspace": 0.12},
    )
    style_axes(ax_hist, grid_axis="y")
    style_axes(ax_strip, grid_axis="x")

    # Top panel: histogram of the 30 w0 100-game cohort means + Gaussian sampling reference
    bins = np.arange(800, 1175, 25)
    ax_hist.hist(
        w0_means,
        bins=bins,
        color=TEAL,
        alpha=0.35,
        edgecolor=TEAL,
        linewidth=1.1,
        label="30 disjoint w0 100-game cohort means (N = 3,000 seeds)",
        zorder=3,
    )

    # Expected sampling curve N(959.22, 55.58^2) scaled to bin width 25 * 30 cohorts
    x_grid = np.linspace(700, 1190, 400)
    gauss_y = (
        30.0
        * 25.0
        * (1.0 / (se_100 * np.sqrt(2.0 * np.pi)))
        * np.exp(-0.5 * ((x_grid - w0_pooled) / se_100) ** 2)
    )
    ax_hist.plot(
        x_grid,
        gauss_y,
        color="#0F766E",
        linewidth=2.0,
        linestyle="-",
        label=f"Expected 100-game sampling curve N({w0_pooled:.1f}, {se_100:.1f}²)",
        zorder=4,
    )

    # Vertical reference lines on both panels
    for ax in (ax_hist, ax_strip):
        ax.axvline(750, color=GREEN, linestyle="--", linewidth=1.4, zorder=2)
        ax.axvline(w0_pooled, color="#0F766E", linestyle="-", linewidth=1.6, alpha=0.9, zorder=2)
        ax.axvline(inc_pooled, color=COBALT, linestyle="-", linewidth=1.6, alpha=0.9, zorder=2)
        ax.axvline(1092, color=PURPLE, linestyle="--", linewidth=1.5, zorder=2)

    # Shaded 95% CI for our own-world incumbent on top panel
    ax_hist.axvspan(inc_ci[0], inc_ci[1], color=COBALT, alpha=0.10, zorder=1)
    ax_hist.axvspan(w0_ci[0], w0_ci[1], color=TEAL, alpha=0.12, zorder=1)

    # Top panel direct annotations (placed cleanly above tallest bar count=7!)
    ax_hist.text(
        744,
        8.65,
        "Solve\n750",
        color=GREEN,
        fontsize=9.1,
        fontweight="bold",
        ha="right",
        va="top",
    )
    ax_hist.text(
        inc_pooled + 5,
        6.90,
        f"Own-world JAX: {inc_pooled:.2f}\n95% CI [{inc_ci[0]:.2f}, {inc_ci[1]:.2f}]",
        color=COBALT,
        fontsize=8.4,
        fontweight="bold",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=COBALT, lw=0.8),
    )
    ax_hist.text(
        w0_pooled,
        8.65,
        f"w0 pooled (3,000 seeds)\n{w0_pooled:.2f} ± {w0_se:.2f} SE (SD {w0_sd_ep:.1f})",
        color="#0F766E",
        fontsize=8.3,
        fontweight="bold",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=TEAL_SOFT, edgecolor=TEAL, lw=0.8),
    )
    ax_hist.text(
        1097,
        8.65,
        "Paper Table 1: 1,092\n1/30 w0 cohorts ≥ 1,092",
        color=PURPLE,
        fontsize=8.3,
        fontweight="bold",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F5F3FF", edgecolor=PURPLE, lw=0.8),
    )

    # Annotate R19 tail cohort and R37 minimum cohort cleanly without crossing dashed lines
    ax_hist.annotate(
        "R19: 1,139.0\n(only ≥ 1,092)",
        xy=(1138.98, 1.05),
        xytext=(1156, 4.15),
        fontsize=8.5,
        color=PURPLE,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.2),
    )
    ax_hist.annotate(
        "R37: 832.0\n(lowest draw)",
        xy=(831.96, 1.05),
        xytext=(816, 4.15),
        fontsize=8.5,
        color=SLATE,
        ha="center",
        arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.1),
    )

    ax_hist.set_ylabel("Number of 100-Game Cohorts")
    ax_hist.set_ylim(0, 9.1)
    ax_hist.set_yticks([0, 2, 4, 6, 8])
    ax_hist.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        fontsize=8.5,
        frameon=False,
    )

    # Bottom panel: aligned individual cohort tracks
    rng = np.random.default_rng(7)
    y_w0 = np.ones_like(w0_means) * 1.0 + rng.uniform(-0.14, 0.14, size=w0_means.size)
    y_inc = np.ones_like(inc_means) * 0.0 + np.array([-0.10, 0.0, 0.09, -0.09, 0.10])

    ax_strip.scatter(
        w0_means,
        y_w0,
        s=36,
        color=TEAL,
        alpha=0.72,
        edgecolor="#FFFFFF",
        linewidth=0.5,
        zorder=3,
    )
    ax_strip.errorbar(
        w0_pooled,
        1.0,
        xerr=[[w0_pooled - w0_ci[0]], [w0_ci[1] - w0_pooled]],
        fmt="D",
        color="#0F766E",
        markersize=7.5,
        elinewidth=2.4,
        capsize=4,
        zorder=5,
    )

    ax_strip.scatter(
        inc_means,
        y_inc,
        s=48,
        color=COBALT,
        alpha=0.82,
        edgecolor="#FFFFFF",
        linewidth=0.6,
        zorder=3,
    )
    ax_strip.errorbar(
        inc_pooled,
        0.0,
        xerr=[[inc_pooled - inc_ci[0]], [inc_ci[1] - inc_pooled]],
        fmt="D",
        color="#1D4ED8",
        markersize=7.5,
        elinewidth=2.4,
        capsize=4,
        zorder=5,
    )
    # Annotate Cohort 2 (728.8) transparently per Astra guardrail
    ax_strip.annotate(
        "40k: 728.8",
        xy=(728.75, 0.0),
        xytext=(696, -0.34),
        fontsize=8.2,
        color=COBALT,
        ha="center",
        arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=0.9),
    )
    ax_strip.annotate(
        "30k: 840.1",
        xy=(840.06, -0.10),
        xytext=(872, -0.34),
        fontsize=8.2,
        color=COBALT,
        ha="center",
        arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=0.9),
    )

    ax_strip.set_yticks([0.0, 1.0])
    ax_strip.set_yticklabels(
        [
            "Own-World JAX\n(5 cohorts, N=500)",
            "Public w0\n(30 cohorts, N=3,000)",
        ],
        fontsize=9.3,
        fontweight="bold",
        color=INK,
    )
    ax_strip.set_ylim(-0.52, 1.48)
    ax_strip.set_xlim(660, 1225)
    ax_strip.set_xlabel("100-Game Cohort Mean Survival Steps (ViZDoom 1.2.4)")

    fig.suptitle(
        "3,000-Game Calibration of Public Weights (w0) vs. Our Own-World JAX Reproduction",
        x=0.06,
        y=0.968,
        ha="left",
        fontsize=13.8,
        fontweight="bold",
        color=INK,
    )
    ax_hist.set_title(
        "Episode SD matches paper (555.8 vs 556; SE_100 = 55.6); observed w0 gap below 1,092 is 132.8 steps on ViZDoom 1.2.4",
        loc="left",
        fontsize=9.1,
        fontweight="normal",
        color=MUTED,
        pad=26,
    )
    fig.text(
        0.06,
        0.014,
        "Diamonds & bars show pooled means and 50,000-resample stratified bootstrap 95% CIs (seed uncertainty for fixed checkpoints; excludes training-run variance).",
        fontsize=8.1,
        color=MUTED,
        style="italic",
    )

    fig.subplots_adjust(left=0.165, right=0.975, top=0.835, bottom=0.125)
    out_path = out_dir / "w0_30_cohorts_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# =============================================================================
# Chart 3: Dream vs Reality Progression (The Dream-Overfitting Curve)
# =============================================================================
def plot_dream_vs_reality_progression(data: dict[str, Any], out_dir: Path) -> Path:
    ta = data["track_a_own_world"]
    prog = ta["dream_vs_reality_progression"]
    inc_pooled = ta["canonical_incumbent"]["pooled"]["mean"]
    inc_pooled_se = ta["canonical_incumbent"]["pooled"]["se"]
    r17 = ta["followups"]["round17_packed255_270k"]

    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    style_axes(ax, grid_axis="both")

    # Shaded hallucination/optimism zone below y=x
    diag_x = np.linspace(880, 2250, 200)
    ax.plot(diag_x, diag_x, color=MUTED, linestyle=":", linewidth=1.3, alpha=0.85, zorder=1)
    ax.fill_between(diag_x, 0, diag_x, color="#F8FAFC", alpha=0.8, zorder=0)
    ax.text(
        922,
        952,
        "y = x\n(calibrated)",
        color=MUTED,
        fontsize=8.2,
        ha="left",
        va="bottom",
        clip_on=True,
    )

    # Solve criterion line
    ax.axhline(750, color=GREEN, linestyle="--", linewidth=1.4, alpha=0.9, zorder=2)
    ax.text(
        925,
        762,
        "Solve criterion (750)",
        color=GREEN,
        fontsize=9.3,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # 2100-step episode cap vertical line
    ax.axvline(2100, color=CRIMSON, linestyle=":", linewidth=1.1, alpha=0.55, zorder=2)
    ax.text(
        2088,
        540,
        "2,100-step env cap",
        color=CRIMSON,
        fontsize=8.3,
        rotation=90,
        ha="right",
        va="center",
        alpha=0.8,
    )

    colors = [CRIMSON, AMBER, COBALT, PURPLE]
    markers = ["X", "s", "o", "D"]
    sizes = [125, 105, 130, 115]

    pts_x = [p["dream_score"] for p in prog]
    pts_y = [p["real_score"] for p in prog]
    pts_se = [p["real_se"] for p in prog]

    # Trajectory arrows connecting stages
    arrow_specs = [
        (0, 1, SLATE, "-", 0.14),
        (1, 2, COBALT, "-", 0.14),
        (2, 3, PURPLE, "--", -0.24),
    ]
    for i, j, col, ls, rad in arrow_specs:
        ax.annotate(
            "",
            xy=(pts_x[j], pts_y[j]),
            xytext=(pts_x[i], pts_y[i]),
            arrowprops=dict(
                arrowstyle="-|>",
                color=col,
                lw=2.0,
                ls=ls,
                shrinkA=11,
                shrinkB=12,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=3,
        )

    # Plot errorbars & markers
    for i, p in enumerate(prog):
        ax.errorbar(
            p["dream_score"],
            p["real_score"],
            yerr=p["real_se"],
            fmt="none",
            ecolor=colors[i],
            elinewidth=1.8,
            capsize=4.5,
            zorder=4,
        )
        ax.scatter(
            p["dream_score"],
            p["real_score"],
            s=sizes[i],
            color=colors[i],
            marker=markers[i],
            edgecolor="#FFFFFF",
            linewidth=1.2,
            zorder=5,
        )

    # Companion marker for 500-seed pooled incumbent at same dream score
    ax.errorbar(
        prog[2]["dream_score"],
        inc_pooled,
        yerr=inc_pooled_se,
        fmt="o",
        color="#1D4ED8",
        markerfacecolor="#FFFFFF",
        markeredgewidth=2.0,
        markersize=8.5,
        elinewidth=1.6,
        capsize=4,
        zorder=5,
    )

    # Clean non-overlapping callout boxes
    ax.annotate(
        f"1. Nov 2025 Broken\nDream: {pts_x[0]:,.1f} (above 2,100 cap!)\nReal: {pts_y[0]:.1f} ± {pts_se[0]:.1f} SE",
        xy=(pts_x[0], pts_y[0]),
        xytext=(1465, 165),
        fontsize=8.8,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=CRIMSON_SOFT, edgecolor=CRIMSON, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.2),
    )

    ax.annotate(
        f"2. Iter 1 (Phase 31 Fixes)\nDream: {pts_x[1]:,.1f}\nReal: {pts_y[1]:.1f} ± {pts_se[1]:.1f} SE",
        xy=(pts_x[1], pts_y[1]),
        xytext=(1685, 560),
        fontsize=8.8,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=AMBER_SOFT, edgecolor=AMBER, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.2),
    )

    ax.annotate(
        f"3. Canonical Refined Incumbent\nDream: {pts_x[2]:,.1f}  |  Cohort 1 (30k): {pts_y[2]:.1f} ± {pts_se[2]:.1f} SE\n500-seed pooled (open circle): {inc_pooled:.2f} ± {inc_pooled_se:.1f}",
        xy=(pts_x[2], pts_y[2]),
        xytext=(1055, 990),
        fontsize=8.7,
        fontweight="bold",
        color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.36", facecolor=COBALT_SOFT, edgecolor=COBALT, lw=1.0),
        arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=1.2),
    )

    r17_delta = r17["paired_vs_incumbent"]["mean_delta"]
    r17_ci = r17["paired_vs_incumbent"]["bootstrap95_ci"]
    ax.annotate(
        f"4. R17 Sharper 255-ep RNN\nDream: {pts_x[3]:,.1f}  |  Real: {pts_y[3]:.1f} ± {pts_se[3]:.1f} SE\nTrain death loss: 0.0246 -> 0.0015 (16× lower)\nPaired vs incumbent: {r17_delta:+.1f} (CI [{r17_ci[0]:+.1f}, {r17_ci[1]:+.1f}])",
        xy=(pts_x[3], pts_y[3]),
        xytext=(1615, 920),
        fontsize=8.5,
        fontweight="bold",
        color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F5F3FF", edgecolor=PURPLE, lw=1.0),
        arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.2),
    )

    # Mid-arrow explanatory labels in open white space
    ax.text(1945, 455, "Phase 31 fixes\n(recall 2.3% → 72.7%)", fontsize=8.4, color=SLATE, ha="center")
    ax.text(1335, 600, "+1,000 failure eps\ncloses dream gap", fontsize=8.4, color=COBALT, ha="center")
    ax.text(1395, 912, "Sharper RNN\nre-opens dream gap", fontsize=8.4, color=PURPLE, ha="center")

    ax.set_xlim(905, 2210)
    ax.set_ylim(120, 1145)
    ax.set_xlabel("Dream Validation Survival Steps (Controller Evolved Inside MDN-RNN)")
    ax.set_ylabel("Real ViZDoom Survival Steps (±1 SE)")

    fig.suptitle(
        "Dream vs. Reality: Lower Dream Optimism Transferred Better Than a Sharper RNN",
        x=0.085,
        y=0.96,
        ha="left",
        fontsize=13.8,
        fontweight="bold",
        color=INK,
    )
    ax.set_title(
        "Track A own-world JAX progression (n = 100 per cohort; open circle shows canonical incumbent pooled across 5 cohorts / 500 seeds)",
        loc="left",
        fontsize=9.1,
        fontweight="normal",
        color=MUTED,
        pad=10,
    )
    fig.text(
        0.085,
        0.016,
        "Note: R17's -54.6 cohort drop illustrates dream overfitting on cohort 270k, while its 95% paired CI [-167.8, +55.4] crosses zero (not statistically significant harm).",
        fontsize=8.1,
        color=MUTED,
        style="italic",
    )

    fig.subplots_adjust(left=0.085, right=0.975, top=0.87, bottom=0.13)
    out_path = out_dir / "dream_vs_reality_progression.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# =============================================================================
# Chart 4: R18-R42 Selection Mirage (Validation Peaks vs Reserved Paired Deltas)
# =============================================================================
def plot_r18_r42_selection_mirage(data: dict[str, Any], out_dir: Path) -> Path:
    tb = data["track_b_public_reference"]
    r18 = tb["r18_r42_paired_2500"]
    pt = tb["paired_reference_tests_r5_r42"]
    rounds = r18["rounds"]

    r_nums = np.array([x["round"] for x in rounds])
    val_sel = np.array([x["validation"]["selected_val_mean"] for x in rounds])
    test_sel = np.array([x["selected"]["mean"] for x in rounds])
    deltas = np.array([x["paired"]["mean_delta"] for x in rounds])
    ci_los = np.array([x["paired"]["bootstrap95_ci"][0] for x in rounds])
    ci_his = np.array([x["paired"]["bootstrap95_ci"][1] for x in rounds])

    pooled = r18["paired_delta_pooled"]
    pooled_delta = pooled["mean_delta"]
    pooled_se = pooled["se"]
    pooled_ci = pooled["stratified_bootstrap95_ci"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(11.0, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.25, 1.15], "hspace": 0.16},
    )
    style_axes(ax_top, grid_axis="y")
    style_axes(ax_bot, grid_axis="y")

    # Top panel: Validation Selected vs Reserved Test Selected
    ax_top.axhline(1092, color=PURPLE, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
    ax_top.text(
        17.65,
        1097,
        "Paper Table 1 target (1,092) — 0/25 reserved test cohorts reached",
        color=PURPLE,
        fontsize=8.7,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax_top.axhline(
        r18["w0_pooled"]["mean"],
        color=TEAL,
        linestyle=":",
        linewidth=1.3,
        alpha=0.85,
        zorder=2,
    )
    ax_top.text(
        42.65,
        868,
        f"w0 test avg: {r18['w0_pooled']['mean']:.1f} (dotted line)",
        color="#0F766E",
        fontsize=8.3,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=TEAL, alpha=0.92, lw=0.7),
    )

    # Vertical drop connectors showing regression to the mean
    for rn, vs, ts in zip(r_nums, val_sel, test_sel):
        col = AMBER if vs > ts else COBALT
        ax_top.plot([rn, rn], [ts, vs], color=col, alpha=0.35, linewidth=1.6, zorder=2)

    ax_top.plot(
        r_nums,
        val_sel,
        color=AMBER,
        marker="o",
        markersize=5.8,
        linewidth=1.7,
        label="Selected candidate 80-game validation mean",
        zorder=4,
    )
    ax_top.plot(
        r_nums,
        test_sel,
        color=COBALT,
        marker="s",
        markersize=5.6,
        linewidth=1.9,
        label="Same candidate on reserved 100-game test cohort",
        zorder=5,
    )

    # Highlight validation peak R32 (1129.0) and R36 (1117.9)
    idx_32 = int(np.where(r_nums == 32)[0][0])
    ax_top.annotate(
        f"R32 val peak: {val_sel[idx_32]:.1f}\n-> test: {test_sel[idx_32]:.1f}",
        xy=(32, val_sel[idx_32]),
        xytext=(27.2, 1138),
        fontsize=8.5,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=AMBER_SOFT, edgecolor=AMBER, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.1),
    )
    idx_36 = int(np.where(r_nums == 36)[0][0])
    ax_top.annotate(
        f"R36 val: {val_sel[idx_36]:.1f}\n-> test: {test_sel[idx_36]:.1f}",
        xy=(36, val_sel[idx_36]),
        xytext=(38.8, 1135),
        fontsize=8.5,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=AMBER_SOFT, edgecolor=AMBER, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.1),
    )

    ax_top.set_ylabel("Mean Survival Steps")
    ax_top.set_ylim(845, 1185)
    ax_top.legend(loc="lower left", ncol=2, fontsize=8.8)

    # Bottom panel: Reserved paired deltas (Selected - w0) with 95% bootstrap CIs
    ax_bot.axhline(0.0, color=INK, linewidth=1.1, zorder=2)
    ax_bot.axhspan(pooled_ci[0], pooled_ci[1], color=COBALT, alpha=0.12, zorder=1)
    ax_bot.axhline(pooled_delta, color=COBALT, linestyle="--", linewidth=1.5, zorder=3)

    bar_colors = [TEAL if d > 0 else CRIMSON for d in deltas]
    ax_bot.bar(
        r_nums,
        deltas,
        width=0.58,
        color=bar_colors,
        alpha=0.72,
        edgecolor=INK,
        linewidth=0.45,
        zorder=3,
    )
    yerr_lo = deltas - ci_los
    yerr_hi = ci_his - deltas
    ax_bot.errorbar(
        r_nums,
        deltas,
        yerr=[yerr_lo, yerr_hi],
        fmt="none",
        ecolor=SLATE,
        elinewidth=1.0,
        capsize=2.5,
        alpha=0.85,
        zorder=4,
    )

    # Pooled summary callout badge placed cleanly above all error bars!
    ax_bot.text(
        17.55,
        390,
        (
            f"Pooled across 2,500 paired games (R18-R42):  "
            f"Selected {r18['selected_pooled']['mean']:.2f} vs w0 {r18['w0_pooled']['mean']:.2f}  |  "
            f"Delta = {pooled_delta:+.2f} ± {pooled_se:.2f} SE  (95% CI [{pooled_ci[0]:+.1f}, {pooled_ci[1]:+.1f}])\n"
            f"Cohort wins: {r18['cohort_wins']}/{r18['round_count']}  |  "
            f"All R5-R42 paired CIs excluding zero vs w0: {pt['excludes_zero_two_sided_vs_w0_count']}/{pt['total_paired_tests_vs_w0']} "
            f"(1 positive R37, 1 negative R19)"
        ),
        fontsize=8.4,
        fontweight="bold",
        color=INK,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
    )

    # Annotate the two symmetric extreme draws (R19 negative, R37 positive)
    idx_19 = int(np.where(r_nums == 19)[0][0])
    ax_bot.annotate(
        "R19: -134.6\n(w0 drew 1,139.0,\nhighest of 30)",
        xy=(19, deltas[idx_19]),
        xytext=(21.4, -278),
        fontsize=8.2,
        color=CRIMSON,
        fontweight="bold",
        ha="left",
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.1),
    )
    idx_37 = int(np.where(r_nums == 37)[0][0])
    ax_bot.annotate(
        "R37: +168.1\n(w0 drew 832.0,\nlowest of 30)",
        xy=(37, deltas[idx_37]),
        xytext=(39.2, 160),
        fontsize=8.2,
        color="#0F766E",
        fontweight="bold",
        ha="left",
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1),
    )

    ax_bot.set_xticks(r_nums)
    ax_bot.set_xticklabels([f"R{r}" for r in r_nums], fontsize=8.4, rotation=0)
    ax_bot.set_xlim(17.2, 42.9)
    ax_bot.set_ylim(-300, 415)
    ax_bot.set_ylabel("Paired Test Delta\n(Selected − w0, ±95% CI)")
    ax_bot.set_xlabel("Track B Search Round (each reserved test = 100 disjoint paired seeds)")

    fig.suptitle(
        "The Selection Mirage: Validation Peaks to 1,129 Collapsed to +1.63 ± 11.97 SE on Reserved Seeds",
        x=0.06,
        y=0.968,
        ha="left",
        fontsize=12.8,
        fontweight="bold",
        color=INK,
    )
    ax_top.set_title(
        "25 consecutive Track B rounds around public weights w0 (R18-R42; 2,500 paired test games matched by round and seed)",
        loc="left",
        fontsize=9.2,
        fontweight="normal",
        color=MUTED,
        pad=10,
    )
    fig.text(
        0.06,
        0.011,
        "Disclosure: R23-R42 used real-game validation screening and prior reserved test outcomes in candidate design (R19 reused R16 fitness seeds); pooled test lift remained ~0.",
        fontsize=8.0,
        color=MUTED,
        style="italic",
    )

    fig.subplots_adjust(left=0.095, right=0.98, top=0.89, bottom=0.10)
    out_path = out_dir / "r18_r42_selection_mirage.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_charts(summary_path: Path, out_dir: Path) -> list[Path]:
    configure_style()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_port_bug_waterfall(data, out_dir),
        plot_w0_30_cohorts_distribution(data, out_dir),
        plot_dream_vs_reality_progression(data, out_dir),
        plot_r18_r42_selection_mirage(data, out_dir),
    ]
    for p in paths:
        print(f"Generated chart: {p} ({p.stat().st_size:,} bytes)")
    return paths


def _load_pil_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _rollout_own_world_episode(
    env_name: str,
    checkpoint_dir: Path,
    seeds: list[int],
) -> list[dict[str, Any]]:
    """Run deterministic-seeded episodes on VizdoomTakeCover-v0 and capture frames + telemetry."""
    import os

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import jax
    import jax.numpy as jnp

    from src.config import get_config
    from src.controller import canonical_doom_action, controller_memory, get_action_linear, get_action_mlp
    from src.env_utils import make_env
    from src.rnn import load_rnn
    from src.vae import load_vae

    config = get_config(env_name)
    vae = load_vae(str(checkpoint_dir / "vae.eqx"), config.latent_dim, jax.random.PRNGKey(0))
    rnn = load_rnn(str(checkpoint_dir / "rnn.eqx"), config)
    ctrl_path = checkpoint_dir / "controller_dream.npz"
    with np.load(ctrl_path) as data:
        params = jnp.array(data["params"])
        controller_type = str(data["type"]) if "type" in data else "linear"
        hidden_size = int(data["hidden_size"]) if "hidden_size" in data else 64
        state_mode = str(data["state_mode"]) if "state_mode" in data else "h"
        posterior = bool(data["posterior_sampling"]) if "posterior_sampling" in data else False
        canonical = bool(data["canonical_actions"]) if "canonical_actions" in data else False
        dream_score = float(data["score"]) if "score" in data else float("nan")

    @jax.jit
    def encode_and_recon(img, key):
        x = jnp.asarray(img, dtype=jnp.float32) / 255.0
        x = jnp.transpose(x, (2, 0, 1))
        features = vae.encoder(x).reshape(-1)
        z = vae.mu_head(features)
        if posterior:
            z = z + jnp.exp(0.5 * vae.logvar_head(features)) * jax.random.normal(key, z.shape)
        recon = vae.decoder(z)
        return z, recon

    @jax.jit
    def decode_z(z):
        return vae.decoder(z)

    @jax.jit
    def act_step(z, mem):
        if controller_type == "mlp":
            return get_action_mlp(params, z, mem, config.action_dim, hidden_dim=hidden_size)
        return get_action_linear(params, z, mem, config.action_dim)

    @jax.jit
    def rnn_step(z, a, h, c):
        if canonical:
            a = canonical_doom_action(a)
        rnn_in = jnp.concatenate([z, a], axis=0)
        (log_pi, mu, _log_sigma, r_pred, d_logit), (h_new, c_new) = rnn(rnn_in, (h, c))
        pi = jnp.exp(log_pi)
        expected_z = jnp.sum(pi * mu, axis=0)
        return h_new, c_new, expected_z, r_pred[0], jax.nn.sigmoid(d_logit[0])

    env = make_env(env_name, render_mode="rgb_array")
    episodes: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=int(seed))
            ep_key = jax.random.PRNGKey(int(seed))
            h = jnp.zeros(config.hidden_size, dtype=jnp.float32)
            c = jnp.zeros(config.hidden_size, dtype=jnp.float32)
            prev_expected_z = None

            reals: list[np.ndarray] = []
            recons: list[np.ndarray] = []
            dreams: list[np.ndarray] = []
            actions_list: list[float] = []
            r_preds: list[float] = []
            death_probs: list[float] = []
            terminated = False
            truncated = False

            for _t in range(2100):
                ep_key, step_key = jax.random.split(ep_key)
                z, recon_jax = encode_and_recon(obs, step_key)
                recon_img = np.clip(
                    np.asarray(jnp.transpose(recon_jax, (1, 2, 0)) * 255.0), 0, 255
                ).astype(np.uint8)
                if prev_expected_z is not None:
                    dream_jax = decode_z(prev_expected_z)
                    dream_img = np.clip(
                        np.asarray(jnp.transpose(dream_jax, (1, 2, 0)) * 255.0), 0, 255
                    ).astype(np.uint8)
                else:
                    dream_img = np.zeros_like(recon_img)

                action_jax = act_step(z, controller_memory((h, c), state_mode))
                action_np = np.asarray(action_jax, dtype=np.float32)

                reals.append(np.asarray(obs, dtype=np.uint8).copy())
                recons.append(recon_img)
                dreams.append(dream_img)

                obs, _reward, term, trunc, _ = env.step(action_np)
                h, c, expected_z, r_val, d_val = rnn_step(z, action_jax, h, c)
                prev_expected_z = expected_z

                actions_list.append(float(action_np.reshape(-1)[0]))
                r_preds.append(float(r_val))
                death_probs.append(float(d_val))
                terminated = bool(term)
                truncated = bool(trunc)
                if terminated or truncated:
                    break

            episodes.append(
                {
                    "seed": int(seed),
                    "checkpoint": str(checkpoint_dir),
                    "dream_score": dream_score,
                    "steps": len(reals),
                    "terminated": terminated,
                    "truncated": truncated,
                    "reals": reals,
                    "recons": recons,
                    "dreams": dreams,
                    "actions": np.asarray(actions_list, dtype=np.float32),
                    "r_pred": np.asarray(r_preds, dtype=np.float32),
                    "death_prob": np.asarray(death_probs, dtype=np.float32),
                }
            )
    finally:
        env.close()
    return episodes


def _render_solved_gif(episode: dict[str, Any], out_path: Path, max_bytes: int = 5_500_000) -> Path:
    from PIL import Image, ImageDraw

    total = episode["steps"]
    seed = episode["seed"]
    scale = 3
    panel_px = 64 * scale  # 192
    gap = 8
    margin = 10
    header_h = 36
    footer_h = 56
    width = margin * 2 + panel_px * 3 + gap * 2  # 612
    height = header_h + panel_px + footer_h  # 284

    font_hdr = _load_pil_font(13, bold=True)
    font_hud = _load_pil_font(12, bold=True)
    font_small = _load_pil_font(11, bold=False)

    def build_indices(stride: int) -> list[int]:
        # Start at t=1 so frame 0 thumbnail already has a live 1-step RNN dream panel
        start_t = 1 if total > 1 else 0
        tail_start = max(start_t, total - 36)
        head_idx = list(range(start_t, tail_start, stride))
        tail_idx = list(range(tail_start, total))
        return head_idx + tail_idx

    stride = max(3, (total - 36) // 160) if total > 200 else 1

    while True:
        indices = build_indices(stride)
        pil_frames: list[Image.Image] = []
        durations: list[int] = []

        for pos, t in enumerate(indices):
            canvas = Image.new("RGB", (width, height), (15, 23, 42))
            draw = ImageDraw.Draw(canvas)

            # Header titles
            headers = [
                ("REAL DOOM", (248, 250, 252)),
                ("VAE RECONSTRUCTION", (147, 197, 253)),
                ("MDN-RNN DREAM (1-STEP)", (94, 234, 212)),
            ]
            imgs = [episode["reals"][t], episode["recons"][t], episode["dreams"][t]]
            for idx_p, ((title, col), arr) in enumerate(zip(headers, imgs)):
                x0 = margin + idx_p * (panel_px + gap)
                up = Image.fromarray(arr).resize((panel_px, panel_px), Image.Resampling.NEAREST)
                canvas.paste(up, (x0, header_h))
                # Subtle border (flashes crimson when P(death) > 0.35 or fatal final step)
                d_val = float(episode["death_prob"][t])
                border_col = (239, 68, 68) if (d_val > 0.35 or (t == total - 1 and episode["terminated"])) else (51, 65, 85)
                draw.rectangle([x0 - 1, header_h - 1, x0 + panel_px, header_h + panel_px], outline=border_col, width=2)
                bbox = draw.textbbox((0, 0), title, font=font_hdr)
                tw = bbox[2] - bbox[0]
                draw.text((x0 + (panel_px - tw) // 2, 10), title, fill=col, font=font_hdr)

            # Footer telemetry HUD
            y_row1 = header_h + panel_px + 8
            y_row2 = header_h + panel_px + 30
            a_val = float(episode["actions"][t])
            if a_val < -0.3:
                act_lbl, act_col = "MOVE LEFT", (56, 189, 248)
            elif a_val > 0.3:
                act_lbl, act_col = "MOVE RIGHT", (251, 191, 36)
            else:
                act_lbl, act_col = "HOLD / WAIT", (148, 163, 184)

            outcome_tag = ""
            if t == total - 1:
                outcome_tag = "  [TIMEOUT 2100!]" if episode["truncated"] else "  [HIT / END]"

            draw.text(
                (margin, y_row1),
                f"Solved Incumbent (Seed {seed})  |  Step {t + 1:04d} / {total:04d}{outcome_tag}",
                fill=(241, 245, 249),
                font=font_hud,
            )
            act_text = f"Action: {act_lbl}"
            ab = draw.textbbox((0, 0), act_text, font=font_hud)
            draw.text((width - margin - (ab[2] - ab[0]), y_row1), act_text, fill=act_col, font=font_hud)

            # Death probability meter
            d_val = float(episode["death_prob"][t])
            d_col = (239, 68, 68) if d_val >= 0.40 else ((245, 158, 11) if d_val >= 0.12 else (16, 185, 129))
            draw.text((margin, y_row2), f"RNN P(death): {d_val:.3f}", fill=d_col, font=font_small)
            bar_x0 = margin + 145
            bar_x1 = width - margin
            bar_y0 = y_row2 + 2
            bar_y1 = y_row2 + 14
            draw.rectangle([bar_x0, bar_y0, bar_x1, bar_y1], fill=(30, 41, 59), outline=(71, 85, 105), width=1)
            fill_w = int(round(max(0.0, min(1.0, d_val)) * (bar_x1 - bar_x0 - 2)))
            if fill_w > 0:
                draw.rectangle([bar_x0 + 1, bar_y0 + 1, bar_x0 + 1 + fill_w, bar_y1 - 1], fill=d_col)

            pil_frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
            if t == total - 1:
                durations.append(1400)
            elif t >= total - 12:
                durations.append(85)
            else:
                durations.append(45)

        pil_frames[0].save(
            out_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        size = out_path.stat().st_size
        if size <= max_bytes or stride >= 12:
            print(
                f"Generated GIF: {out_path} ({size:,} bytes, {len(pil_frames)} frames, stride={stride}, seed={seed}, steps={total})"
            )
            return out_path
        stride += 1


def _render_solved_vs_broken_grid(
    broken_ep: dict[str, Any],
    solved_ep: dict[str, Any],
    summary_data: dict[str, Any],
    out_path: Path,
) -> Path:
    """Render side-by-side before/after keyframe strip + telemetry trace comparison PNG."""
    configure_style()
    seed = solved_ep["seed"]
    inc_pooled = summary_data["track_a_own_world"]["canonical_incumbent"]["pooled"]["mean"]
    broken_mean = summary_data["track_a_own_world"]["baselines"]["nov2025_broken_30k"]["mean"]

    def pick_broken_indices(ep: dict[str, Any]) -> list[int]:
        n = ep["steps"]
        return sorted(
            {
                min(max(12, int(n * 0.15)), n - 1),
                min(max(30, int(n * 0.55)), n - 1),
                max(0, n - 8),
                max(0, n - 3),
                n - 1,
            }
        )[:5]

    def pick_solved_indices(ep: dict[str, Any]) -> list[int]:
        n = ep["steps"]
        dp = ep["death_prob"]
        # Pick early, mid-1, mid-2, highest-danger pre-final moment (near-miss/threat), and final step
        mid_slice = dp[max(10, int(n * 0.15)) : max(11, n - 15)]
        peak_mid = int(np.argmax(mid_slice)) + max(10, int(n * 0.15)) if mid_slice.size else int(n * 0.75)
        cands = [
            min(35, n - 1),
            min(int(n * 0.35), n - 1),
            min(int(n * 0.65), n - 1),
            min(peak_mid, n - 2),
            n - 1,
        ]
        # Ensure 5 distinct sorted indices
        uniq = sorted(set(cands))
        while len(uniq) < 5:
            uniq.append(min(n - 1, uniq[-1] - 1 if uniq[-1] > 0 else 0))
            uniq = sorted(set(uniq))
        return uniq[:5]

    b_idx = pick_broken_indices(broken_ep)
    s_idx = pick_solved_indices(solved_ep)

    fig = plt.figure(figsize=(13.4, 9.8), facecolor="#FFFFFF")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.46, left=0.055, right=0.975, top=0.845, bottom=0.06)

    def render_section(
        outer_slot,
        ep: dict[str, Any],
        kf_indices: list[int],
        title: str,
        accent: str,
        is_broken: bool,
        broken_death_step: int | None = None,
    ) -> None:
        inner = outer_slot.subgridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.14)
        grid = inner[0].subgridspec(3, len(kf_indices), hspace=0.08, wspace=0.06)

        row_labels = ["Real\nDoom", "VAE\nRecon", "RNN\nDream"]
        row_keys = ["reals", "recons", "dreams"]
        n = ep["steps"]

        for r_i, (rlbl, rkey) in enumerate(zip(row_labels, row_keys)):
            for c_i, t in enumerate(kf_indices):
                ax_im = fig.add_subplot(grid[r_i, c_i])
                ax_im.imshow(ep[rkey][t], interpolation="nearest")
                ax_im.set_xticks([])
                ax_im.set_yticks([])
                for sp in ax_im.spines.values():
                    is_fatal = (t == n - 1) and ep["terminated"]
                    sp.set_edgecolor(CRIMSON if is_fatal else "#CBD5E1")
                    sp.set_linewidth(2.0 if is_fatal else 0.8)
                if r_i == 0:
                    tag = " (DEATH)" if (t == n - 1 and ep["terminated"]) else (" (CAP)" if (t == n - 1 and ep["truncated"]) else "")
                    ax_im.set_title(
                        f"t={t + 1}{tag}\nP(d)={ep['death_prob'][t]:.2f}",
                        fontsize=8.2,
                        fontweight="bold" if (t == n - 1 or ep["death_prob"][t] >= 0.35) else "normal",
                        color=CRIMSON if (t == n - 1 and ep["terminated"]) else INK,
                        pad=3,
                    )
                if c_i == 0:
                    ax_im.set_ylabel(rlbl, fontsize=8.8, fontweight="bold", color=SLATE, rotation=0, labelpad=26, va="center")

        # Telemetry trace on right
        ax_tr = fig.add_subplot(inner[1])
        style_axes(ax_tr, grid_axis="y")
        ts = np.arange(1, n + 1)
        dp = ep["death_prob"]

        if is_broken:
            rp = ep["r_pred"]
            ax_tr.plot(ts, rp, color=AMBER, linewidth=1.8, linestyle="--", label=f"Predicted reward R_Pred (mean {rp.mean():.3f})")
            ax_tr.plot(ts, dp, color=CRIMSON, linewidth=1.8, label=f"RNN P(death) (final {dp[-1]:.3f}, max {dp.max():.3f})")
            ax_tr.axvline(n, color=CRIMSON, linestyle=":", linewidth=1.3, alpha=0.8)
            ax_tr.text(
                n * 0.50,
                0.76,
                f"Blind to lethal impact:\nR_Pred stays ~{rp[-1]:.2f} while\nP(death) = {dp[-1]:.3f} at death!",
                fontsize=8.4,
                fontweight="bold",
                color="#991B1B",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.32", facecolor=CRIMSON_SOFT, edgecolor=CRIMSON, lw=0.8),
            )
            ax_tr.set_ylim(-0.04, 1.16)
            ax_tr.set_ylabel("Predicted Value / Probability")
        else:
            ax_tr.fill_between(ts, 0, dp, color=COBALT, alpha=0.16)
            ax_tr.plot(ts, dp, color=COBALT, linewidth=1.4, label=f"RNN P(death) (median {np.median(dp):.4f}, max {dp.max():.3f})")
            ax_tr.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.7)
            if broken_death_step is not None and broken_death_step < n:
                ax_tr.axvline(broken_death_step, color=CRIMSON, linestyle="--", linewidth=1.2, alpha=0.8)
                ax_tr.text(
                    broken_death_step - max(10, int(n * 0.015)),
                    0.86,
                    f"Nov 2025 agent\ndied here (t={broken_death_step})",
                    fontsize=8.0,
                    fontweight="bold",
                    color=CRIMSON,
                    ha="right",
                    va="top",
                )
            # Annotate near-miss danger spike if present
            if len(kf_indices) >= 4 and dp[kf_indices[3]] >= 0.5:
                t_nm = kf_indices[3]
                ax_tr.annotate(
                    f"Dodged close-call\n(t={t_nm + 1}, P={dp[t_nm]:.2f})",
                    xy=(t_nm + 1, dp[t_nm]),
                    xytext=(t_nm + 42, 0.72),
                    fontsize=7.9,
                    fontweight="bold",
                    color="#0F766E",
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.0),
                )
            # Mark sampled keyframes on trace
            for t in kf_indices:
                ax_tr.scatter(t + 1, dp[t], color=TEAL if t < n - 1 else CRIMSON, s=26, zorder=5)
            ax_tr.set_ylim(-0.04, 1.14)
            ax_tr.set_ylabel("RNN P(death)")

        ax_tr.set_xlim(1, max(n + 10, 20))
        ax_tr.set_xlabel("Episode Step (t)")
        ax_tr.legend(loc="upper right", fontsize=7.9, framealpha=0.94)

        # Section banner title placed cleanly above the keyframe column titles
        pos_l = outer_slot.get_position(fig)
        fig.text(
            pos_l.x0,
            pos_l.y1 + 0.045,
            title,
            fontsize=11.3,
            fontweight="bold",
            color=accent,
            ha="left",
            va="bottom",
        )

    render_section(
        outer[0],
        broken_ep,
        b_idx,
        f"A. BEFORE — Nov 2025 Broken Baseline (Seed {seed}: died at step {broken_ep['steps']}  |  30k mean: {broken_mean:.1f}, dream: {broken_ep['dream_score']:.1f})",
        CRIMSON,
        is_broken=True,
    )
    render_section(
        outer[1],
        solved_ep,
        s_idx,
        f"B. AFTER — Oct 2026 Solved Canonical Incumbent (Seed {seed}: survived {solved_ep['steps']} steps  |  500-seed mean: {inc_pooled:.2f})",
        COBALT,
        is_broken=False,
        broken_death_step=broken_ep["steps"],
    )

    fig.suptitle(
        f"Before vs. After on Matched Seed {seed}: From 'Vanishing Fireballs' to Active Crossfire Survival",
        x=0.055,
        y=0.962,
        ha="left",
        fontsize=14.2,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.055,
        0.928,
        "Live side-by-side rollouts of checkpoints/VizdoomTakeCover-v0 (Nov 2025) vs. checkpoints/VizdoomTakeCover-v0/reproduction_refined_selected (Oct 2026)",
        fontsize=9.3,
        color=MUTED,
        ha="left",
    )

    fig.savefig(out_path)
    plt.close(fig)
    print(f"Generated comparison grid: {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def generate_live_media(
    repo_root: Path,
    summary_path: Path,
    out_dir: Path,
    seed_start: int = 30000,
    num_episodes: int = 5,
    matched_seed: int | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))

    incumbent_dir = repo_root / "checkpoints" / "VizdoomTakeCover-v0" / "reproduction_refined_selected"
    broken_dir = repo_root / "checkpoints" / "VizdoomTakeCover-v0"

    seeds = [matched_seed] if matched_seed is not None else [seed_start + i for i in range(num_episodes)]
    print(f"Evaluating solved incumbent on seeds {seeds}...")
    solved_eps = _rollout_own_world_episode("VizdoomTakeCover-v0", incumbent_dir, seeds)
    for ep in solved_eps:
        print(
            f"  [Solved] seed={ep['seed']} steps={ep['steps']} "
            f"max_P_death={ep['death_prob'].max():.3f} final_P_death={ep['death_prob'][-1]:.3f} "
            f"term={ep['terminated']} trunc={ep['truncated']}"
        )

    if matched_seed is not None:
        chosen_solved = solved_eps[0]
    else:
        # Prefer seed 30000 directly if it already clears the 750 solve line; otherwise pick the longest vivid run
        if solved_eps[0]["steps"] >= 750:
            chosen_solved = solved_eps[0]
        else:
            chosen_solved = max(solved_eps, key=lambda e: e["steps"])
    chosen_seed = chosen_solved["seed"]
    print(f"Selected vivid solved episode: seed={chosen_seed} (steps={chosen_solved['steps']})")

    print(f"Evaluating Nov 2025 broken baseline on matched seed {chosen_seed}...")
    broken_ep = _rollout_own_world_episode("VizdoomTakeCover-v0", broken_dir, [chosen_seed])[0]
    print(
        f"  [Broken] seed={broken_ep['seed']} steps={broken_ep['steps']} "
        f"mean_R_pred={broken_ep['r_pred'].mean():.3f} final_P_death={broken_ep['death_prob'][-1]:.3f}"
    )

    gif_path = _render_solved_gif(chosen_solved, out_dir / "solved_agent_seed30000.gif")
    grid_path = _render_solved_vs_broken_grid(
        broken_ep,
        chosen_solved,
        summary_data,
        out_dir / "solved_vs_broken_grid.png",
    )
    return gif_path, grid_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Path to verified summary JSON (default: docs/data/vizdoom_verified_results.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output asset directory (default: docs/assets/vizdoom)",
    )
    parser.add_argument(
        "--charts",
        action="store_true",
        help="Generate the 4 high-DPI PNG charts (CPU-only)",
    )
    parser.add_argument(
        "--media",
        action="store_true",
        help="Generate fresh solved-agent GIF & before/after grid on seed 30000 (requires ViZDoom + JAX)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate both charts and live-agent media",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=30000,
        help="Starting seed for live media episodes (default: 30000)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of candidate episodes to evaluate when picking a vivid run (default: 5)",
    )
    parser.add_argument(
        "--matched-seed",
        type=int,
        default=None,
        help="Optional explicit matched seed override for GIF and before/after grid",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    summary_path = (args.summary or (repo_root / "docs" / "data" / "vizdoom_verified_results.json")).resolve()
    out_dir = (args.out_dir or (repo_root / "docs" / "assets" / "vizdoom")).resolve()

    run_charts = args.charts or args.all or (not args.charts and not args.media)
    run_media = args.media or args.all

    if run_charts:
        generate_all_charts(summary_path, out_dir)
    if run_media:
        generate_live_media(
            repo_root=repo_root,
            summary_path=summary_path,
            out_dir=out_dir,
            seed_start=args.seed,
            num_episodes=args.episodes,
            matched_seed=args.matched_seed,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
