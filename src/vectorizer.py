"""Pure NumPy/SciPy vectorizers: Sublinear TF-IDF, Okapi BM25, and LSA (SVD)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np
from scipy import sparse

from src.preprocessing import generate_ngrams, tokenize


class TfidfLsaVectorizer:
    """TF-IDF n-gram vectorizer paired with Truncated SVD (Latent Semantic Analysis)."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        n_components: int = 24,
    ) -> None:
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.n_components = n_components
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray = np.array([])
        self.lsa_basis_: np.ndarray = np.array([])  # shape (k, vocab_size)
        self.is_fitted: bool = False

    def _doc_terms(self, text: str) -> list[str]:
        tokens = tokenize(text)
        return generate_ngrams(tokens, self.ngram_range)

    def fit(self, documents: Sequence[str]) -> "TfidfLsaVectorizer":
        n_docs = len(documents)
        if n_docs == 0:
            raise ValueError("Cannot fit vectorizer on an empty corpus.")

        doc_freq: Counter[str] = Counter()
        tokenized_docs: list[list[str]] = []
        for doc in documents:
            terms = self._doc_terms(doc)
            tokenized_docs.append(terms)
            for term in set(terms):
                doc_freq[term] += 1

        kept_terms = sorted(t for t, df in doc_freq.items() if df >= self.min_df)
        if not kept_terms:
            kept_terms = sorted(doc_freq.keys())

        self.vocab_ = {term: idx for idx, term in enumerate(kept_terms)}
        n_vocab = len(self.vocab_)

        df_arr = np.array([doc_freq[t] for t in kept_terms], dtype=np.float64)
        self.idf_ = np.log((1.0 + n_docs) / (1.0 + df_arr)) + 1.0

        tfidf_matrix = self._build_tfidf_matrix(tokenized_docs)
        dense = tfidf_matrix.toarray()

        # Fit LSA projection via SVD
        max_k = max(1, min(self.n_components, min(dense.shape) - 1))
        if max_k >= 1 and min(dense.shape) > 1:
            _, _, vt = np.linalg.svd(dense, full_matrices=False)
            self.lsa_basis_ = vt[:max_k, :]
        else:
            self.lsa_basis_ = np.eye(1, n_vocab)

        self.is_fitted = True
        return self

    def _build_tfidf_matrix(self, tokenized_docs: Sequence[list[str]]) -> sparse.csr_matrix:
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for row_idx, terms in enumerate(tokenized_docs):
            counts = Counter(t for t in terms if t in self.vocab_)
            for term, tf in counts.items():
                col_idx = self.vocab_[term]
                sublinear_tf = 1.0 + math.log(tf)
                rows.append(row_idx)
                cols.append(col_idx)
                data.append(sublinear_tf * float(self.idf_[col_idx]))

        mat = sparse.csr_matrix(
            (data, (rows, cols)),
            shape=(len(tokenized_docs), len(self.vocab_)),
            dtype=np.float64,
        )
        # L2 row normalization
        norms = np.sqrt(mat.multiply(mat).sum(axis=1)).A1
        norms[norms == 0.0] = 1.0
        inv_norms = sparse.diags(1.0 / norms)
        return (inv_norms @ mat).tocsr()

    def transform_tfidf(self, documents: Sequence[str]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Vectorizer must be fitted before transform.")
        tokenized = [self._doc_terms(d) for d in documents]
        return self._build_tfidf_matrix(tokenized).toarray()

    def transform_lsa(self, documents: Sequence[str]) -> np.ndarray:
        tfidf = self.transform_tfidf(documents)
        lsa = tfidf @ self.lsa_basis_.T
        norms = np.linalg.norm(lsa, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return lsa / norms


class BM25Scorer:
    """Okapi BM25 lexical relevance scorer over resume documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size: int = 0
        self.avg_doc_len: float = 0.0
        self.doc_freqs: Counter[str] = Counter()
        self.doc_term_counts: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        self.idf: dict[str, float] = {}

    def fit(self, documents: Sequence[str]) -> "BM25Scorer":
        self.corpus_size = len(documents)
        self.doc_freqs = Counter()
        self.doc_term_counts = []
        self.doc_lengths = []

        for doc in documents:
            terms = generate_ngrams(tokenize(doc), (1, 2))
            counts = Counter(terms)
            self.doc_term_counts.append(counts)
            self.doc_lengths.append(len(terms))
            for t in counts.keys():
                self.doc_freqs[t] += 1

        self.avg_doc_len = sum(self.doc_lengths) / max(1, self.corpus_size)
        self.idf = {
            term: math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self.doc_freqs.items()
        }
        return self

    def score_all(self, query_text: str) -> np.ndarray:
        """Compute raw BM25 scores for all indexed documents given a query."""
        query_terms = generate_ngrams(tokenize(query_text), (1, 2))
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        if not query_terms or self.corpus_size == 0:
            return scores

        for i in range(self.corpus_size):
            dl = self.doc_lengths[i]
            counts = self.doc_term_counts[i]
            norm_factor = 1.0 - self.b + self.b * (dl / max(1.0, self.avg_doc_len))
            total = 0.0
            for term in query_terms:
                if term not in counts:
                    continue
                tf = counts[term]
                idf = self.idf.get(term, 0.0)
                total += idf * ((tf * (self.k1 + 1.0)) / (tf + self.k1 * norm_factor))
            scores[i] = total
        return scores

    def score_normalized(self, query_text: str) -> np.ndarray:
        """Compute query-normalized BM25 scores in [0, 1]."""
        raw = self.score_all(query_text)
        max_val = float(np.max(raw)) if len(raw) else 0.0
        if max_val <= 1e-12:
            return np.zeros_like(raw)
        return raw / max_val
