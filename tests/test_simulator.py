"""Unit and invariant tests for the LLM Semantic Cache & Model Routing Cost Simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.complexity import compute_shannon_entropy, enrich_and_bucket_complexity
from src.simulator import run_threshold_sweep, simulate_policy
from src.vectorizer import NumpyTfidfVectorizer, cosine_similarity_vector_to_matrix


def _sample_workload() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "query_id": [0, 1, 2, 3, 4],
            "cluster_id": [0, 1, 0, 2, 1],
            "is_repeat_intent": [False, False, True, False, True],
            "query_kind": ["unique_anchor", "unique_anchor", "semantic_paraphrase", "unique_anchor", "semantic_paraphrase"],
            "prompt_text": [
                "Explain Python list comprehensions simply",
                "Compare distributed consensus Raft versus Paxos step by step and analyze trade-offs",
                "Please explain Python list comprehensions simply",
                "Write a SQL query to count active daily users",
                "Compare distributed consensus Raft versus Paxos step by step and analyze trade offs",
            ],
            "input_tokens": [8, 22, 9, 12, 22],
            "output_tokens": [60, 180, 60, 50, 180],
        }
    )


def test_shannon_entropy_bounds():
    assert compute_shannon_entropy("") == 0.0
    assert compute_shannon_entropy("aaaaaa") == 0.0
    assert compute_shannon_entropy("abcd") == 2.0


def test_vectorizer_l2_normalization_and_similarity():
    vec = NumpyTfidfVectorizer(max_features=200)
    mat = vec.fit_transform(["hello world numpy", "hello world numpy", "database index query"])
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    sims = cosine_similarity_vector_to_matrix(mat[0], mat)
    assert np.isclose(sims[0], 1.0, atol=1e-5)
    assert np.isclose(sims[1], 1.0, atol=1e-5)
    assert sims[2] < sims[1]


def test_complexity_bucketing_assigns_valid_tiers():
    df = enrich_and_bucket_complexity(_sample_workload())
    assert set(df["complexity_tier"]).issubset({"low", "medium", "high"})
    assert df.loc[1, "complexity_score"] > df.loc[0, "complexity_score"]


def test_threshold_monotonicity_and_zero_cost_hits():
    df = enrich_and_bucket_complexity(_sample_workload())
    emb = NumpyTfidfVectorizer(max_features=300).fit_transform(df["prompt_text"].tolist())
    sweep_df, traces = run_threshold_sweep(df, emb, thresholds=(0.75, 0.90, 0.99))

    cache_rows = sweep_df[sweep_df["policy"] == "cache_only"].sort_values("threshold")
    hits = cache_rows["cache_hit_rate_pct"].to_numpy()
    assert hits[0] >= hits[1] >= hits[2]

    trace = traces["cache_plus_router_0.90"]
    hit_costs = trace.loc[trace["cache_hit"], "cost_usd"]
    assert (hit_costs == 0.0).all()

    base_summary, _ = simulate_policy(df, emb, use_cache=False, use_router=False)
    opt_summary, _ = simulate_policy(df, emb, use_cache=True, use_router=True, threshold=0.90)
    assert opt_summary["total_cost_usd"] <= base_summary["total_cost_usd"]
