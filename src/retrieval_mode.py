"""Pure-Python retrieval helpers (no GCP SDK imports required for tests/CI)."""

from __future__ import annotations

import math

IVF_MIN_ROWS = 5000


def select_search_mode(row_count: int, ivf_min_rows: int = IVF_MIN_ROWS) -> str:
    """Choose exact scan on small corpora to avoid silent recall loss before IVF kicks in."""
    if row_count < ivf_min_rows:
        return "exact"
    return "ivf_ann"


def chunk_text(text: str, chunk_words: int = 400, overlap_words: int = 50) -> list[str]:
    """Split text into overlapping word-level chunks."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be > 0")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < chunk_words")
    words = text.split()
    if not words:
        return []
    step = chunk_words - overlap_words
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = words[start : start + chunk_words]
        chunks.append(" ".join(chunk))
        if start + chunk_words >= len(words):
            break
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("vectors must be non-empty and equal length")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
