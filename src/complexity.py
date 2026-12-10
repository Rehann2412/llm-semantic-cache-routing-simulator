"""Prompt complexity scoring and Shannon entropy bucketing in Pandas + NumPy."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

REASONING_KEYWORDS = (
    "explain",
    "compare",
    "contrast",
    "prove",
    "derive",
    "optimize",
    "architecture",
    "algorithm",
    "implement",
    "debug",
    "step by step",
    "trade-off",
    "analyze",
    "design",
)

REASONING_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in REASONING_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)


def compute_shannon_entropy(text: str) -> float:
    """Compute character-level Shannon entropy in bits: H = -sum(p_i * log2(p_i))."""
    if not text:
        return 0.0
    arr = np.frombuffer(text.lower().encode("utf-8"), dtype=np.uint8)
    _, counts = np.unique(arr, return_counts=True)
    probs = counts.astype(np.float64) / float(arr.size)
    return float(-np.sum(probs * np.log2(probs)))


def enrich_and_bucket_complexity(df: pd.DataFrame) -> pd.DataFrame:
    """Compute token length, Shannon entropy, reasoning cues, and complexity buckets in Pandas."""
    out = df.copy()
    prompts = out["prompt_text"].fillna("").astype(str)

    out["char_len"] = prompts.str.len()
    out["word_count"] = prompts.str.split().str.len()
    out["shannon_entropy"] = prompts.map(compute_shannon_entropy)
    out["reasoning_cues"] = prompts.str.count(REASONING_PATTERN)

    # Normalize metrics to [0, 1] scale to form an interpretable complexity score.
    tok_norm = np.clip(out["input_tokens"].to_numpy(dtype=np.float64) / 42.0, 0.0, 1.0)
    ent_norm = np.clip((out["shannon_entropy"].to_numpy(dtype=np.float64) - 3.3) / 1.1, 0.0, 1.0)
    cue_norm = np.clip(out["reasoning_cues"].to_numpy(dtype=np.float64) / 2.0, 0.0, 1.0)

    out["complexity_score"] = np.round(0.45 * tok_norm + 0.35 * ent_norm + 0.20 * cue_norm, 4)
    out["complexity_tier"] = pd.cut(
        out["complexity_score"],
        bins=[-0.01, 0.28, 0.45, 1.01],
        labels=["low", "medium", "high"],
    ).astype(str)
    return out
