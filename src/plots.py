"""Publication-quality Matplotlib charts for Pareto trade-offs, latency, and complexity routing."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)


def plot_pareto_frontier(sweep_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Cost Savings (%) vs. Cache False-Hit Rate (%) across similarity thresholds."""
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)

    for policy, label, color, marker in (
        ("cache_only", "Semantic Cache Only", "#2563EB", "o"),
        ("cache_plus_router", "Semantic Cache + Complexity Router", "#059669", "s"),
    ):
        sub = sweep_df[sweep_df["policy"] == policy].sort_values("threshold")
        x = sub["false_hit_rate_over_hits_pct"].to_numpy()
        y = sub["cost_savings_pct"].to_numpy()
        ax.plot(x, y, marker=marker, linewidth=2.2, markersize=6.5, color=color, label=label)

        for _, row in sub.iterrows():
            tau = round(float(row["threshold"]), 2)
            offsets = {
                0.72: (-14, -14),
                0.78: (4, -13),
                0.82: (6, 6),
                0.90: (8, 5),
                0.98: (8, -4),
            }
            if tau in offsets:
                dx, dy = offsets[tau]
                ax.annotate(
                    f"τ={tau:.2f}",
                    (row["false_hit_rate_over_hits_pct"], row["cost_savings_pct"]),
                    textcoords="offset points",
                    xytext=(dx, dy),
                    fontsize=8.2,
                    color=color,
                )

    router_row = sweep_df[sweep_df["policy"] == "router_only"].iloc[0]
    ax.axhline(
        float(router_row["cost_savings_pct"]),
        linestyle=":",
        linewidth=1.5,
        color="#6B7280",
        label=f'Router Only (No Cache): {router_row["cost_savings_pct"]:.1f}% saved',
    )

    ax.set_title("Pareto Frontier: Inference Cost Savings vs. Cache False-Hit Risk", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("False Cache Hit Rate Among Hits (%)", fontsize=10.5)
    ax.set_ylabel("Total Cost Savings vs. Frontier Baseline (%)", fontsize=10.5)
    ax.set_xlim(0.5, 11.4)
    ax.set_ylim(20, 102)
    _style_axes(ax)
    ax.legend(frameon=True, fontsize=9, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_latency_distribution(traces: dict[str, pd.DataFrame], out_path: Path) -> None:
    """Plot latency distributions (log10 ms) and P50/P90/P99 latency comparison across policies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    policies = [
        ("baseline_frontier", "Baseline Frontier", "#DC2626"),
        ("router_only", "Complexity Router", "#D97706"),
        ("cache_plus_router_0.90", "Cache (τ=0.90) + Router", "#059669"),
    ]

    bins = np.linspace(0.0, 4.0, 45)
    for key, label, color in policies:
        lat = traces[key]["latency_ms"].to_numpy()
        ax1.hist(np.log10(np.clip(lat, 0.5, None)), bins=bins, alpha=0.45, density=True, label=label, color=color, edgecolor="none")

    ax1.set_title("End-to-End Request Latency Distribution", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Latency (log10 ms)  [0.3 ≈ 2ms, 2.5 ≈ 316ms, 3.3 ≈ 2000ms]", fontsize=9.2)
    ax1.set_ylabel("Density", fontsize=10)
    _style_axes(ax1)
    ax1.legend(frameon=True, fontsize=8.5, loc="upper left")

    pct_labels = ["P50", "P90", "P99"]
    x_pos = np.arange(len(pct_labels))
    width = 0.25
    for idx, (key, label, color) in enumerate(policies):
        lat = traces[key]["latency_ms"].to_numpy()
        vals = [np.percentile(lat, p) for p in (50, 90, 99)]
        bars = ax2.bar(x_pos + (idx - 1) * width, vals, width=width, label=label, color=color, alpha=0.9)
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 45,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax2.set_title("Tail Latency Comparison (P50 / P90 / P99)", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(pct_labels, fontsize=10)
    ax2.set_ylabel("Latency (ms)", fontsize=10)
    ax2.set_ylim(0, max(np.percentile(traces["baseline_frontier"]["latency_ms"], 99) * 1.18, 1000))
    _style_axes(ax2)
    ax2.legend(frameon=True, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_complexity_routing_breakdown(trace_df: pd.DataFrame, out_path: Path) -> None:
    """Plot query routing share by Pandas prompt complexity tier for Cache (τ=0.90) + Router."""
    ct = pd.crosstab(trace_df["complexity_tier"], trace_df["route"], normalize="index") * 100.0
    tiers = [t for t in ("low", "medium", "high") if t in ct.index]
    ct = ct.loc[tiers]

    route_order = [
        ("cache_hit", "Semantic Cache Hit", "#059669"),
        ("micro", "Compact Micro LLM", "#2563EB"),
        ("micro_to_frontier", "Escalated Micro -> Frontier", "#F59E0B"),
        ("frontier", "Frontier LLM", "#DC2626"),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    bottom = np.zeros(len(tiers))
    x = np.arange(len(tiers))

    for col, label, color in route_order:
        vals = ct[col].to_numpy() if col in ct.columns else np.zeros(len(tiers))
        ax.bar(x, vals, bottom=bottom, width=0.52, label=label, color=color, alpha=0.92)
        for i, v in enumerate(vals):
            if v >= 6.0:
                ax.text(x[i], bottom[i] + v / 2.0, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals

    ax.set_title("Execution Routing Mix by Prompt Complexity Tier (τ = 0.90)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t.capitalize()} Complexity" for t in tiers], fontsize=10)
    ax.set_ylabel("Share of Queries (%)", fontsize=10)
    ax.set_ylim(0, 120)
    _style_axes(ax)
    ax.legend(frameon=True, fontsize=8.5, loc="upper center", ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
