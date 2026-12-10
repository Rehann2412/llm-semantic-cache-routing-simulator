"""CLI entrypoint for the LLM Semantic Cache & Model Routing Cost Simulator."""

from __future__ import annotations

import json
from pathlib import Path

from src.complexity import enrich_and_bucket_complexity
from src.data_loader import build_agentic_workload, fetch_alpaca_prompts
from src.plots import (
    plot_complexity_routing_breakdown,
    plot_latency_distribution,
    plot_pareto_frontier,
)
from src.simulator import run_threshold_sweep
from src.vectorizer import NumpyTfidfVectorizer


def run_all(root_dir: Path | None = None, total_queries: int = 5000) -> dict[str, object]:
    """Run full ingestion, vectorization, complexity bucketing, simulation sweep, and plotting."""
    base = root_dir or Path(__file__).resolve().parent.parent
    data_dir = base / "data"
    reports_dir = base / "reports"
    figures_dir = reports_dir / "figures"

    raw_df = fetch_alpaca_prompts(data_dir / "alpaca_base_prompts.csv", target_count=2000)
    workload_df = build_agentic_workload(
        raw_df, data_dir / "prompt_workload.csv", total_queries=total_queries, seed=42
    )
    enriched_df = enrich_and_bucket_complexity(workload_df)

    vectorizer = NumpyTfidfVectorizer(max_features=3200)
    embeddings = vectorizer.fit_transform(enriched_df["prompt_text"].tolist())

    sweep_df, traces = run_threshold_sweep(enriched_df, embeddings)
    reports_dir.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(reports_dir / "threshold_sweep.csv", index=False)

    plot_pareto_frontier(sweep_df, figures_dir / "01_pareto_cost_vs_false_hit.png")
    plot_latency_distribution(traces, figures_dir / "02_latency_distribution_p50_p90_p99.png")
    plot_complexity_routing_breakdown(
        traces["cache_plus_router_0.90"], figures_dir / "03_complexity_routing_breakdown.png"
    )

    opt_row = sweep_df[
        (sweep_df["policy"] == "cache_plus_router") & (sweep_df["threshold"].round(2) == 0.90)
    ].iloc[0]
    base_row = sweep_df[sweep_df["policy"] == "baseline_frontier"].iloc[0]
    summary_payload = {
        "total_queries": int(len(enriched_df)),
        "embedding_dim": int(embeddings.shape[1]),
        "baseline_cost_usd": float(base_row["total_cost_usd"]),
        "baseline_p50_ms": float(base_row["p50_latency_ms"]),
        "baseline_p90_ms": float(base_row["p90_latency_ms"]),
        "optimal_threshold": 0.90,
        "optimal_cost_usd": float(opt_row["total_cost_usd"]),
        "optimal_cost_savings_pct": float(opt_row["cost_savings_pct"]),
        "optimal_cache_hit_rate_pct": float(opt_row["cache_hit_rate_pct"]),
        "optimal_false_hit_over_hits_pct": float(opt_row["false_hit_rate_over_hits_pct"]),
        "optimal_p50_ms": float(opt_row["p50_latency_ms"]),
        "optimal_p90_ms": float(opt_row["p90_latency_ms"]),
        "complexity_counts": enriched_df["complexity_tier"].value_counts().to_dict(),
    }
    (reports_dir / "summary_metrics.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return summary_payload


if __name__ == "__main__":
    result = run_all()
    print(json.dumps(result, indent=2))
