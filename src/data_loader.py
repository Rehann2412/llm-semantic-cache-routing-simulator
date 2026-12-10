"""Data ingestion and reproducible agentic prompt workload builder."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

HF_ALPACA_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=tatsu-lab%2Falpaca&config=default&split=train&offset={offset}&length={length}"
)

PARAPHRASE_PREFIXES = (
    "Please help me with this: ",
    "Quick question — ",
    "Can you concisely answer: ",
    "In simple terms, ",
    "Step by step: ",
    "Briefly explain how to ",
)

SYNONYM_SWAPS = {
    "explain": "describe",
    "describe": "explain",
    "give": "provide",
    "provide": "share",
    "list": "enumerate",
    "write": "draft",
    "create": "build",
    "generate": "produce",
    "identify": "find",
    "compare": "contrast",
    "summarize": "condense",
    "calculate": "compute",
}

ADVERSARIAL_TOPICS = (
    "PostgreSQL query indexing",
    "Docker container networking",
    "Bayesian A/B hypothesis testing",
    "Transformer attention scaling",
    "Kubernetes pod autoscaling",
    "Python NumPy broadcasting",
    "OAuth2 token rotation",
    "Redis LRU cache eviction",
    "PyTorch mixed precision training",
    "Kafka consumer lag monitoring",
    "WebSocket reconnection backoff",
    "SQLite WAL concurrency",
    "gRPC protobuf schema evolution",
    "FastAPI async worker pooling",
    "Linux eBPF packet filtering",
    "Terraform state locking",
)

ADVERSARIAL_MODIFIERS = (
    "for latency SLO tuning",
    "under multi-region failover",
    "with strict memory budgets",
    "during high-throughput ingestion",
    "for zero-downtime migrations",
    "using sliding window percentiles",
    "with deterministic retry policies",
    "under read-heavy workloads",
)


def fetch_alpaca_prompts(
    cache_csv: Path,
    target_count: int = 2000,
    batch_size: int = 100,
) -> pd.DataFrame:
    """Fetch real instruction prompts from Alpaca via Hugging Face API or local cache."""
    if cache_csv.exists():
        df = pd.read_csv(cache_csv)
        if len(df) >= target_count:
            return df.iloc[:target_count].copy()

    rows: list[dict[str, str]] = []
    for offset in range(0, target_count, batch_size):
        length = min(batch_size, target_count - offset)
        url = HF_ALPACA_URL.format(offset=offset, length=length)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload.get("rows", []):
            row = item.get("row", {})
            instruction = str(row.get("instruction", "")).strip()
            context = str(row.get("input", "")).strip()
            output = str(row.get("output", "")).strip()
            if not instruction:
                continue
            full_prompt = f"{instruction} Context: {context}" if context else instruction
            rows.append(
                {
                    "instruction": instruction,
                    "prompt_text": full_prompt,
                    "ref_output_words": max(15, len(output.split())),
                }
            )

    df = pd.DataFrame(rows).drop_duplicates(subset=["prompt_text"]).reset_index(drop=True)
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    return df


def _swap_synonyms(text: str, rng: np.random.Generator) -> str:
    """Apply deterministic light synonym substitutions to emulate user paraphrasing."""
    words = text.split()
    out: list[str] = []
    for w in words:
        clean = re.sub(r"[^a-zA-Z]", "", w).lower()
        if clean in SYNONYM_SWAPS and rng.random() < 0.7:
            replacement = SYNONYM_SWAPS[clean]
            if w[0].isupper():
                replacement = replacement.capitalize()
            suffix = w[len(clean):] if len(w) > len(clean) else ""
            out.append(replacement + suffix)
        else:
            out.append(w)
    return " ".join(out)


def _paraphrase_prompt(text: str, rng: np.random.Generator) -> str:
    """Create realistic paraphrased variants that retain semantic intent."""
    variant = _swap_synonyms(text, rng)
    variant = variant.rstrip(".?")
    mode = int(rng.integers(0, 4))
    if mode == 0:
        prefix = PARAPHRASE_PREFIXES[int(rng.integers(0, len(PARAPHRASE_PREFIXES)))]
        return f"{prefix}{variant[0].lower() + variant[1:]}" if len(variant) > 1 else prefix + variant
    if mode == 1:
        return f"{variant}. Keep it clear and concise."
    if mode == 2:
        return f"{variant}?"
    return variant


def _make_adversarial_near_match(text: str, idx: int, rng: np.random.Generator) -> str:
    """Build a unique different-intent query sharing framing words to test false cache hits."""
    words = text.split()
    stem = " ".join(words[: min(6, len(words))])
    topic = ADVERSARIAL_TOPICS[idx % len(ADVERSARIAL_TOPICS)]
    modifier = ADVERSARIAL_MODIFIERS[(idx // len(ADVERSARIAL_TOPICS)) % len(ADVERSARIAL_MODIFIERS)]
    return f"{stem} applied to {topic} {modifier} (scenario {idx})."


def build_agentic_workload(
    base_df: pd.DataFrame,
    output_csv: Path,
    total_queries: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a 5,000-query sequential LLM workload mixing unique, paraphrased, and adversarial prompts."""
    if output_csv.exists():
        existing = pd.read_csv(output_csv)
        if len(existing) == total_queries:
            return existing

    rng = np.random.default_rng(seed)
    n_anchors = min(len(base_df), 1800)
    anchors = base_df.iloc[:n_anchors].reset_index(drop=True)

    # Zipf-like popularity over anchor clusters to reflect realistic recurring queries.
    ranks = np.arange(1, n_anchors + 1, dtype=np.float64)
    probs = (1.0 / np.power(ranks, 0.85))
    probs /= probs.sum()

    records: list[dict[str, object]] = []
    for idx, row in anchors.iterrows():
        prompt = str(row["prompt_text"])
        records.append(
            {
                "cluster_id": int(idx),
                "is_repeat_intent": False,
                "query_kind": "unique_anchor",
                "prompt_text": prompt,
                "input_tokens": max(8, int(round(len(prompt.split()) * 1.35))),
                "output_tokens": max(24, int(round(int(row["ref_output_words"]) * 1.35))),
            }
        )

    remaining = total_queries - len(records)
    next_cluster_id = n_anchors
    n_paraphrases = int(remaining * 0.78)

    for i in range(remaining):
        anchor_idx = int(rng.choice(n_anchors, p=probs))
        anchor_row = anchors.iloc[anchor_idx]
        base_prompt = str(anchor_row["prompt_text"])

        if i < n_paraphrases:
            q_text = _paraphrase_prompt(base_prompt, rng)
            c_id = anchor_idx
            is_rep = True
            q_kind = "semantic_paraphrase"
        else:
            q_text = _make_adversarial_near_match(base_prompt, i, rng)
            c_id = next_cluster_id
            next_cluster_id += 1
            is_rep = False
            q_kind = "lexical_distractor"

        records.append(
            {
                "cluster_id": c_id,
                "is_repeat_intent": is_rep,
                "query_kind": q_kind,
                "prompt_text": q_text,
                "input_tokens": max(8, int(round(len(q_text.split()) * 1.35))),
                "output_tokens": max(24, int(round(int(anchor_row["ref_output_words"]) * 1.35))),
            }
        )

    workload_df = pd.DataFrame(records)
    # Shuffle while ensuring each anchor appears before its paraphrases in time order.
    anchors_part = workload_df[workload_df["query_kind"] == "unique_anchor"].copy()
    rest_part = workload_df[workload_df["query_kind"] != "unique_anchor"].sample(
        frac=1.0, random_state=seed
    )

    # Interleave anchors and follow-ups smoothly across a realistic streaming timeline.
    timeline: list[pd.DataFrame] = []
    anchor_chunks = np.array_split(anchors_part.index.to_numpy(), 10)
    rest_chunks = np.array_split(rest_part.index.to_numpy(), 10)
    for a_idx, r_idx in zip(anchor_chunks, rest_chunks):
        timeline.append(workload_df.loc[a_idx])
        timeline.append(workload_df.loc[r_idx])

    stream_df = pd.concat(timeline, ignore_index=True)
    stream_df.insert(0, "query_id", np.arange(len(stream_df)))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    stream_df.to_csv(output_csv, index=False)
    return stream_df
