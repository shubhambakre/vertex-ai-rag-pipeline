# vertex-ai-rag-pipeline

[![CI](https://github.com/shubhambakre/vertex-ai-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/shubhambakre/vertex-ai-rag-pipeline/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Asymmetric RAG pipeline on Google Cloud: Vertex AI embeddings (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`), BigQuery Vector Search with automatic IVF-to-exact small-corpus fallback, and grounded generation via configurable `MODEL_NAME`.

Part of the [Production LLM Stack case study](https://shubhambakre.com/case-studies/production-llm-stack.html#rag) · Design record: [docs/ADR-001.md](docs/ADR-001.md).

---

## The Problem

Standing up a separate vector database duplicates IAM and data sync pipelines, while symmetric embeddings miss relevant policy clauses on short operator questions. Worse, BigQuery's IVF index silently ignores corpora under 5,000 rows unless you explicitly fall back to exact search during dev and staging.

---

## Architecture & Failure-Path Diagram

```mermaid
flowchart LR
    DOC[Policy Docs] --> CH[Sliding-Window Chunker<br/>src/retrieval_mode.py]
    CH --> ED[VertexAIEmbedder<br/>RETRIEVAL_DOCUMENT]
    ED --> BQ[(BigQuery Table<br/>embedding FLOAT64)]

    Q[Operator Query] --> EQ[VertexAIEmbedder<br/>RETRIEVAL_QUERY]
    EQ --> MODE{select_search_mode<br/>rows >= 5,000?}
    MODE -->|no: small corpus| EX[Exact Brute-Force<br/>use_brute_force: true]
    MODE -->|yes: scale| IVF[IVF ANN Index<br/>fraction_lists_to_search]
    EX --> RC[RAGChain<br/>MODEL_NAME=gemini-2.5-flash]
    IVF --> RC
    RC --> ANS[Grounded Answer + Citations<br/>or explicit insufficient-context]
```

---

## 2-Minute Quickstart

```bash
git clone https://github.com/shubhambakre/vertex-ai-rag-pipeline.git
cd vertex-ai-rag-pipeline
cp .env.example .env

# Zero-GCP-key unit tests & synthetic retrieval benchmark
pytest -v
python3 scripts/bench.py

# Live GCP ingest & query (requires GCP_PROJECT_ID, BQ_DATASET_ID, ADC)
pip install -r requirements.txt
python3 scripts/ingest.py --input ./docs
python3 scripts/query.py "What is the policy for external referral links?"
```

---

## Synthetic Harness & Local Benchmark Results

*Labeled clearly as synthetic/local harness baselines (no live GCP billing required to verify in CI).*

| Metric / Failure Case | Scenario | Result | Status |
| :--- | :--- | :--- | :---: |
| **Asymmetric vs. symmetric Recall@5** | 50-query policy benchmark (`scripts/bench.py`) | **94.0% → 98.0%** synthetic sanity harness *(Vertex AI baseline target: **+14% Recall@5 lift** on live embeddings)* | Pass |
| **Retrieval p95 latency (live BigQuery)** | Modeled top-5 `VECTOR_SEARCH` | **~420ms p95** | Baseline |
| **Small-corpus IVF fallback** | `row_count=150` vs. `5,000` | **`150 → exact` · `5000 → ivf_ann`** (unit-tested) | Pass |
| **Chunk overlap integrity** | 900-word doc, 400 chunk / 50 overlap | **3 chunks**, exact 50-word overlap preserved | Pass |
| **Model configurability** | Replaced hardcoded `gemini-1.5-pro` | Configurable `MODEL_NAME` (default `gemini-2.5-flash`) | Pass |

---

## Production Guardrails Checklist

- [x] **Secrets hygiene:** `.env` gitignored; `.env.example` synced with `MODEL_NAME=gemini-2.5-flash`.
- [x] **Explicit fallback:** `select_search_mode()` prevents silent recall drops on corpora `<5,000` rows.
- [x] **Grounded generation:** System prompt restricts answers strictly to retrieved chunks with source citations.
- [x] **CI offline verification:** `ruff check`, `pytest`, and `scripts/bench.py` run without GCP credentials.
