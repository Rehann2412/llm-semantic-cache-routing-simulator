"""Pure-NumPy TF-IDF + word/character n-gram vectorizer for cosine-similarity lookups."""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_with_ngrams(text: str) -> list[str]:
    """Extract lowercase word unigrams, bigrams, and 5-char stem prefixes for semantic matching."""
    words = TOKEN_RE.findall(text.lower())
    if not words:
        return []
    tokens = list(words)
    tokens.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    tokens.extend(f"p:{w[:5]}" for w in words if len(w) >= 6)
    return tokens


class NumpyTfidfVectorizer:
    """Minimal L2-normalized TF-IDF matrix builder implemented purely with NumPy."""

    def __init__(self, max_features: int = 3200) -> None:
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def _build_matrix(self, tokenized: Sequence[list[str]]) -> np.ndarray:
        """Convert tokenized docs into an L2-normalized TF-IDF matrix using fitted vocab/idf."""
        if self.idf is None:
            raise RuntimeError("Vectorizer must be fitted before transforming.")
        matrix = np.zeros((len(tokenized), len(self.vocab)), dtype=np.float32)
        for row_idx, toks in enumerate(tokenized):
            if not toks:
                continue
            counts = Counter(toks)
            for term, cnt in counts.items():
                col_idx = self.vocab.get(term)
                if col_idx is not None:
                    matrix[row_idx, col_idx] = 1.0 + np.log(float(cnt))
        matrix *= self.idf
        return l2_normalize_rows(matrix)

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        """Fit vocabulary and IDF weights on texts and return L2-normalized float32 matrix."""
        tokenized = [tokenize_with_ngrams(t) for t in texts]
        doc_freq: Counter[str] = Counter()
        term_totals: Counter[str] = Counter()
        for toks in tokenized:
            if not toks:
                continue
            term_totals.update(toks)
            doc_freq.update(set(toks))

        most_common = [term for term, _ in term_totals.most_common(self.max_features)]
        self.vocab = {term: idx for idx, term in enumerate(most_common)}
        n_docs = max(len(tokenized), 1)
        df_arr = np.zeros(len(self.vocab), dtype=np.float32)
        for term, idx in self.vocab.items():
            df_arr[idx] = float(doc_freq[term])
        self.idf = np.log((1.0 + n_docs) / (1.0 + df_arr)) + 1.0
        return self._build_matrix(tokenized)

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        """Project new texts into the fitted L2-normalized TF-IDF embedding space."""
        tokenized = [tokenize_with_ngrams(t) for t in texts]
        return self._build_matrix(tokenized)


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D array safely without dividing by zero."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32)


def cosine_similarity_vector_to_matrix(query_vec: np.ndarray, cache_matrix: np.ndarray) -> np.ndarray:
    """Compute exact cosine similarities between an L2-normalized query vector and cached rows."""
    if cache_matrix.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    return cache_matrix @ query_vec
