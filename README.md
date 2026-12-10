---
title: LLM Semantic Cache & Routing Simulator
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: static
pinned: false
---

# LLM Semantic Cache & Model Routing Cost Simulator

A pure **Python, NumPy, Pandas, and Matplotlib** simulation engine that benchmarks how **semantic vector caching** and **Shannon-entropy / complexity-based model routing** reduce inference spend and tail latency across **5,000 natural-language LLM queries**.

## Why This Exists
Autonomous agentic workflows trigger repetitive and paraphrased LLM queries. Sending every request to a flagship frontier model creates severe token waste and high latency, while naive string-matching caches miss paraphrased requests and overly loose similarity thresholds introduce false cache hits.

This simulator implements the core linear algebra and telemetry math from scratch—without black-box ML libraries—to quantify the exact **Pareto frontier** between **cost savings**, **false-hit risk**, and **P50/P90/P99 latency**.

## Architecture & Core Math
1. **Workload Ingestion (`src/data_loader.py`):** Pulls real instruction prompts from `tatsu-lab/alpaca` via Hugging Face Datasets API and constructs a reproducible `5,000`-query sequential stream (`unique_anchor`, Zipf-weighted `semantic_paraphrase`, and distinct-intent `lexical_distractor` traps).
2. **Pure-NumPy Vectorizer (`src/vectorizer.py`):** Builds an L2-normalized `5000 x 3200` TF-IDF matrix over word unigrams, bigrams, and 5-char stem prefixes, computing exact cosine similarities via matrix dot products (`cache_matrix @ query_vec`).
3. **Complexity & Shannon Entropy Router (`src/complexity.py`):** Computes character-level Shannon entropy (`H = -sum(p_i * log2(p_i))`), token counts, and reasoning keyword cues in Pandas, bucketing prompts into `low` (`641`), `medium` (`1,919`), and `high` (`2,440`) complexity tiers.
4. **Stateful Streaming Simulator (`src/simulator.py`):** Evaluates `baseline_frontier`, `router_only`, `cache_only`, and `cache_plus_router` across cosine similarity thresholds `τ ∈ [0.72, 0.98]` (including micro-to-frontier fallback escalations).

## Measured Benchmark Results (5,000 Queries)

| Policy | Threshold (`τ`) | Total Cost (USD) | Cost Savings | Cache Hit Rate | False Hits (of Hits) | P50 Latency | P90 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Frontier (100% Flagship) | — | `$3.3921` | `0.00%` | `0.00%` | `0.00%` | `1071.9 ms` | `1690.7 ms` |
| Complexity Router Only | — | `$1.7837` | `47.42%` | `0.00%` | `0.00%` | `725.0 ms` | `1439.4 ms` |
| Semantic Cache Only | `0.90` | `$2.1266` | `37.31%` | `37.54%` | `1.28%` | `875.0 ms` | `1541.0 ms` |
| **Semantic Cache + Router (Sweet Spot)** | **`0.90`** | **`$1.1546`** | **`65.96%`** | **`37.54%`** | **`1.28%`** | **`282.5 ms`** | **`1260.8 ms`** |
| Semantic Cache + Router (Aggressive) | `0.72` | `$0.8496` | `74.95%` | `52.86%` | `10.78%` | `2.7 ms` | `1145.9 ms` |

## Visual Reports

![Pareto Frontier: Cost Savings vs. False-Hit Risk](reports/figures/01_pareto_cost_vs_false_hit.png)

![End-to-End Latency Distribution and Tail Percentiles](reports/figures/02_latency_distribution_p50_p90_p99.png)

![Execution Routing Mix by Complexity Tier](reports/figures/03_complexity_routing_breakdown.png)

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v
python -m src.run_simulation

# Launch interactive web dashboard (http://127.0.0.1:8001)
python -m uvicorn src.api:app --reload --port 8001
```

## Live Deployment (Free Tier)
- **Hugging Face Spaces (Static SDK — Free Forever):** Create a Space choosing **Static → Blank** and push/sync this repository (`index.html` launches the dual-mode browser dashboard using the committed CSV/JSON benchmarks).
- **Render (Full Python FastAPI Backend):** Create a new **Web Service** from this GitHub repo (`render.yaml` auto-configures `uvicorn src.api:app --host 0.0.0.0 --port $PORT` and `/health`).
