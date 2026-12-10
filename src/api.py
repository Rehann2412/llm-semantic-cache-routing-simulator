"""FastAPI backend serving the interactive LLM Semantic Cache & Model Routing dashboard."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.complexity import REASONING_PATTERN, compute_shannon_entropy, enrich_and_bucket_complexity
from src.data_loader import build_agentic_workload, fetch_alpaca_prompts
from src.simulator import run_threshold_sweep, simulate_policy
from src.vectorizer import NumpyTfidfVectorizer, cosine_similarity_vector_to_matrix

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(title="LLM Semantic Cache & Routing Simulator", version="1.0.0")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class SimulateRequest(BaseModel):
    threshold: float = Field(default=0.90, ge=0.50, le=0.99)
    router_cutoff: float = Field(default=0.45, ge=0.10, le=0.95)
    escalation_rate: float = Field(default=0.08, ge=0.0, le=0.50)


class QueryTestRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=2000)
    threshold: float = Field(default=0.90, ge=0.50, le=0.99)
    router_cutoff: float = Field(default=0.45, ge=0.10, le=0.95)


@lru_cache(maxsize=1)
def _get_engine_state() -> dict[str, object]:
    data_dir = ROOT_DIR / "data"
    raw_df = fetch_alpaca_prompts(data_dir / "alpaca_base_prompts.csv", target_count=2000)
    workload_df = build_agentic_workload(
        raw_df, data_dir / "prompt_workload.csv", total_queries=5000, seed=42
    )
    enriched_df = enrich_and_bucket_complexity(workload_df)
    vectorizer = NumpyTfidfVectorizer(max_features=3200)
    embeddings = vectorizer.fit_transform(enriched_df["prompt_text"].tolist())

    sweep_df, _ = run_threshold_sweep(enriched_df, embeddings)
    baseline_summary, _ = simulate_policy(
        enriched_df, embeddings, use_cache=False, use_router=False
    )
    unique_anchors = enriched_df[enriched_df["query_kind"] == "unique_anchor"].reset_index(drop=True)
    anchor_embeddings = vectorizer.transform(unique_anchors["prompt_text"].tolist())

    return {
        "df": enriched_df,
        "vectorizer": vectorizer,
        "embeddings": embeddings,
        "sweep_df": sweep_df,
        "baseline": baseline_summary,
        "anchors_df": unique_anchors,
        "anchor_embeddings": anchor_embeddings,
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness endpoint for Render and container health checks."""
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    """Serve the interactive web dashboard."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/overview")
def get_overview() -> dict[str, object]:
    """Return baseline metrics, complexity counts, and precomputed threshold Pareto sweep."""
    state = _get_engine_state()
    df: pd.DataFrame = state["df"]  # type: ignore[assignment]
    sweep_df: pd.DataFrame = state["sweep_df"]  # type: ignore[assignment]
    return {
        "total_queries": int(len(df)),
        "embedding_dim": int(state["embeddings"].shape[1]),  # type: ignore[attr-defined]
        "baseline": state["baseline"],
        "complexity_counts": df["complexity_tier"].value_counts().to_dict(),
        "sweep": sweep_df.replace({np.nan: None}).to_dict(orient="records"),
        "sample_prompts": [
            "Please explain concisely: give three tips for staying healthy.",
            "Compare PostgreSQL B-tree vs hash indexing and analyze trade-offs step by step.",
            "Write a short poem about morning coffee.",
            "Draft a clear summary of how vector cosine similarity prevents redundant LLM calls.",
        ],
    }


@app.post("/api/simulate")
def run_live_simulation(req: SimulateRequest) -> dict[str, object]:
    """Run live stateful streaming simulation across all 5,000 queries for chosen parameters."""
    state = _get_engine_state()
    df: pd.DataFrame = state["df"]  # type: ignore[assignment]
    emb: np.ndarray = state["embeddings"]  # type: ignore[assignment]
    baseline: dict[str, float | str] = state["baseline"]  # type: ignore[assignment]

    summary, trace = simulate_policy(
        df,
        emb,
        use_cache=True,
        use_router=True,
        threshold=req.threshold,
        router_frontier_cutoff=req.router_cutoff,
        escalation_rate=req.escalation_rate,
    )
    baseline_cost = float(baseline["total_cost_usd"])
    summary["cost_savings_pct"] = round(
        100.0 * (baseline_cost - float(summary["total_cost_usd"])) / baseline_cost, 2
    )

    ct = pd.crosstab(trace["complexity_tier"], trace["route"], normalize="index") * 100.0
    tiers = [t for t in ("low", "medium", "high") if t in ct.index]
    routing_mix = {}
    for t in tiers:
        routing_mix[t] = {
            col: round(float(ct.loc[t, col]), 1) if col in ct.columns else 0.0
            for col in ("cache_hit", "micro", "micro_to_frontier", "frontier")
        }

    return {
        "summary": summary,
        "baseline": baseline,
        "routing_mix": routing_mix,
    }


@app.post("/api/test-query")
def test_single_prompt(req: QueryTestRequest) -> dict[str, object]:
    """Score a single prompt live: entropy, complexity tier, routing path, and top-3 cache matches."""
    state = _get_engine_state()
    vectorizer: NumpyTfidfVectorizer = state["vectorizer"]  # type: ignore[assignment]
    anchors_df: pd.DataFrame = state["anchors_df"]  # type: ignore[assignment]
    anchor_emb: np.ndarray = state["anchor_embeddings"]  # type: ignore[assignment]

    prompt = req.prompt.strip()
    in_tokens = max(4, int(round(len(prompt.split()) * 1.35)))
    entropy = compute_shannon_entropy(prompt)
    cues = len(REASONING_PATTERN.findall(prompt))

    tok_norm = float(np.clip(in_tokens / 42.0, 0.0, 1.0))
    ent_norm = float(np.clip((entropy - 3.3) / 1.1, 0.0, 1.0))
    cue_norm = float(np.clip(cues / 2.0, 0.0, 1.0))
    complexity_score = round(0.45 * tok_norm + 0.35 * ent_norm + 0.20 * cue_norm, 4)
    tier = "low" if complexity_score <= 0.28 else ("medium" if complexity_score <= 0.45 else "high")

    q_vec = vectorizer.transform([prompt])[0]
    sims = cosine_similarity_vector_to_matrix(q_vec, anchor_emb)
    top_idx = np.argsort(sims)[::-1][:3]
    matches = [
        {
            "prompt_text": str(anchors_df.iloc[int(i)]["prompt_text"]),
            "similarity": round(float(sims[int(i)]), 4),
            "cluster_id": int(anchors_df.iloc[int(i)]["cluster_id"]),
        }
        for i in top_idx
    ]
    best_sim = matches[0]["similarity"] if matches else 0.0
    is_cache_hit = best_sim >= req.threshold
    route = (
        "cache_hit"
        if is_cache_hit
        else ("frontier" if complexity_score >= req.router_cutoff else "micro")
    )

    return {
        "prompt": prompt,
        "input_tokens": in_tokens,
        "shannon_entropy": round(entropy, 3),
        "reasoning_cues": cues,
        "complexity_score": complexity_score,
        "complexity_tier": tier,
        "best_similarity": best_sim,
        "is_cache_hit": is_cache_hit,
        "route": route,
        "top_matches": matches,
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend_root")
