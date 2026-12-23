"""Unit tests for vertex-ai-rag-pipeline pure helpers (no GCP keys needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieval_mode import chunk_text, cosine_similarity, select_search_mode  # noqa: E402


def test_select_search_mode_fallback() -> None:
    assert select_search_mode(0) == "exact"
    assert select_search_mode(4999) == "exact"
    assert select_search_mode(5000) == "ivf_ann"
    assert select_search_mode(100_000) == "ivf_ann"


def test_chunk_text_sliding_window_and_validation() -> None:
    text = " ".join(f"w{i}" for i in range(900))
    chunks = chunk_text(text, chunk_words=400, overlap_words=50)
    assert len(chunks) == 3
    assert chunks[0].split()[-50:] == chunks[1].split()[:50]
    assert chunk_text("") == []
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_words=10, overlap_words=10)


def test_cosine_similarity_bounds() -> None:
    assert pytest.approx(cosine_similarity([1.0, 0.0], [1.0, 0.0]), abs=1e-9) == 1.0
    assert pytest.approx(cosine_similarity([1.0, 0.0], [0.0, 1.0]), abs=1e-9) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
