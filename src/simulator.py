"""Stateful semantic cache and complexity-aware LLM routing simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing and base/per-token latency parameters."""

    micro_input_per_1m: float = 0.15
    micro_output_per_1m: float = 0.60
    frontier_input_per_1m: float = 2.50
    frontier_output_per_1m: float = 10.00
    cache_latency_ms: float = 1.8
    micro_base_ms: float = 210.0
    micro_ms_per_tok: float = 1.6
    frontier_base_ms: float = 780.0
    frontier_ms_per_tok: float = 6.2


def _token_cost_usd(in_tok: int, out_tok: int, in_rate: float, out_rate: float) -> float:
    return (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0


def simulate_policy(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    use_cache: bool,
    use_router: bool,
    threshold: float = 0.90,
    router_frontier_cutoff: float = 0.45,
    escalation_rate: float = 0.08,
    pricing: ModelPricing = ModelPricing(),
    seed: int = 42,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    """Run an ordered streaming simulation over all prompt queries and return metrics + trace."""
    n = len(df)
    if n == 0:
        raise ValueError("Input workload DataFrame cannot be empty.")

    rng = np.random.default_rng(seed)
    in_tokens = df["input_tokens"].to_numpy(dtype=np.int64)
    out_tokens = df["output_tokens"].to_numpy(dtype=np.int64)
    clusters = df["cluster_id"].to_numpy(dtype=np.int64)
    scores = df["complexity_score"].to_numpy(dtype=np.float64)
    tiers = df["complexity_tier"].astype(str).to_numpy()

    # Precompute pairwise cosine similarities when N fits comfortably in memory.
    sim_matrix: np.ndarray | None = None
    if use_cache and n <= 8000:
        sim_matrix = (embeddings @ embeddings.T).astype(np.float32)

    cached_indices: list[int] = []
    cached_clusters: list[int] = []

    routes: list[str] = []
    costs = np.zeros(n, dtype=np.float64)
    latencies = np.zeros(n, dtype=np.float64)
    cache_hits = np.zeros(n, dtype=bool)
    false_hits = np.zeros(n, dtype=bool)

    for i in range(n):
        hit = False
        matched_cluster = -1

        if use_cache and cached_indices:
            if sim_matrix is not None:
                sims = sim_matrix[i, cached_indices]
            else:
                sims = embeddings[cached_indices] @ embeddings[i]
            best_pos = int(np.argmax(sims))
            best_sim = float(sims[best_pos])
            if best_sim >= threshold:
                hit = True
                matched_cluster = cached_clusters[best_pos]

        if hit:
            cache_hits[i] = True
            false_hits[i] = matched_cluster != int(clusters[i])
            routes.append("cache_hit")
            costs[i] = 0.0
            latencies[i] = max(0.4, float(pricing.cache_latency_ms * rng.lognormal(0.0, 0.25)))
            continue

        # Cache miss (or caching disabled): route query to Micro, Escalated Frontier, or Frontier.
        in_tok = int(in_tokens[i])
        out_tok = int(out_tokens[i])

        if not use_router or scores[i] >= router_frontier_cutoff:
            route = "frontier"
            costs[i] = _token_cost_usd(
                in_tok, out_tok, pricing.frontier_input_per_1m, pricing.frontier_output_per_1m
            )
            base_lat = pricing.frontier_base_ms + out_tok * pricing.frontier_ms_per_tok
            latencies[i] = float(base_lat * rng.lognormal(0.0, 0.18))
        else:
            micro_cost = _token_cost_usd(
                in_tok, out_tok, pricing.micro_input_per_1m, pricing.micro_output_per_1m
            )
            micro_lat = (pricing.micro_base_ms + out_tok * pricing.micro_ms_per_tok) * rng.lognormal(0.0, 0.16)
            needs_escalation = (tiers[i] == "medium") and (rng.random() < escalation_rate)
            if needs_escalation:
                route = "micro_to_frontier"
                frontier_cost = _token_cost_usd(
                    in_tok, out_tok, pricing.frontier_input_per_1m, pricing.frontier_output_per_1m
                )
                frontier_lat = (pricing.frontier_base_ms + out_tok * pricing.frontier_ms_per_tok) * rng.lognormal(
                    0.0, 0.18
                )
                costs[i] = micro_cost + frontier_cost
                latencies[i] = float(micro_lat + frontier_lat)
            else:
                route = "micro"
                costs[i] = micro_cost
                latencies[i] = float(micro_lat)

        routes.append(route)
        if use_cache:
            cached_indices.append(i)
            cached_clusters.append(int(clusters[i]))

    trace_df = pd.DataFrame(
        {
            "query_id": df["query_id"].to_numpy(),
            "complexity_tier": tiers,
            "route": routes,
            "cost_usd": costs,
            "latency_ms": latencies,
            "cache_hit": cache_hits,
            "false_hit": false_hits,
        }
    )

    n_hits = int(cache_hits.sum())
    n_false = int(false_hits.sum())
    policy_name = (
        "cache_plus_router"
        if (use_cache and use_router)
        else "cache_only"
        if use_cache
        else "router_only"
        if use_router
        else "baseline_frontier"
    )
    summary: dict[str, float | str] = {
        "policy": policy_name,
        "threshold": float(threshold) if use_cache else np.nan,
        "queries": n,
        "total_cost_usd": round(float(costs.sum()), 4),
        "cache_hit_rate_pct": round(100.0 * n_hits / n, 2),
        "false_hit_rate_over_hits_pct": round(100.0 * n_false / n_hits, 2) if n_hits else 0.0,
        "false_hit_rate_overall_pct": round(100.0 * n_false / n, 2),
        "micro_share_pct": round(100.0 * sum(r == "micro" for r in routes) / n, 2),
        "frontier_share_pct": round(100.0 * sum(r in ("frontier", "micro_to_frontier") for r in routes) / n, 2),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p90_latency_ms": round(float(np.percentile(latencies, 90)), 2),
        "p99_latency_ms": round(float(np.percentile(latencies, 99)), 2),
    }
    return summary, trace_df


def run_threshold_sweep(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    thresholds: Iterable[float] = (0.72, 0.78, 0.82, 0.86, 0.88, 0.90, 0.92, 0.95, 0.98),
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate baseline, router-only, and threshold sweeps for semantic caching policies."""
    baseline_summary, baseline_trace = simulate_policy(
        df, embeddings, use_cache=False, use_router=False
    )
    baseline_cost = float(baseline_summary["total_cost_usd"])

    router_summary, router_trace = simulate_policy(
        df, embeddings, use_cache=False, use_router=True
    )

    records: list[dict[str, float | str]] = [baseline_summary, router_summary]
    traces: dict[str, pd.DataFrame] = {
        "baseline_frontier": baseline_trace,
        "router_only": router_trace,
    }

    for tau in thresholds:
        for use_router in (False, True):
            summary, trace = simulate_policy(
                df, embeddings, use_cache=True, use_router=use_router, threshold=float(tau)
            )
            records.append(summary)
            if abs(tau - 0.90) < 1e-6 and use_router:
                traces["cache_plus_router_0.90"] = trace
            if abs(tau - 0.90) < 1e-6 and not use_router:
                traces["cache_only_0.90"] = trace

    sweep_df = pd.DataFrame(records)
    sweep_df["cost_savings_pct"] = np.round(
        100.0 * (baseline_cost - sweep_df["total_cost_usd"]) / baseline_cost, 2
    )
    return sweep_df, traces
