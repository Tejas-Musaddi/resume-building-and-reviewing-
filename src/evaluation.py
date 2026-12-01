"""Information Retrieval (IR) & ranking evaluation metrics and ablation benchmark."""

from __future__ import annotations

import math
from typing import Any, Sequence

from src.ranker import IntelligentResumeRanker, RankingWeights


def precision_at_k(relevances: Sequence[int], k: int, threshold: int = 2) -> float:
    """Fraction of top-k results that meet the binary relevance threshold."""
    if k <= 0:
        return 0.0
    top = relevances[:k]
    if not top:
        return 0.0
    return sum(1 for r in top if r >= threshold) / len(top)


def recall_at_k(relevances: Sequence[int], total_relevant: int, k: int, threshold: int = 2) -> float:
    """Fraction of all relevant documents retrieved in top-k."""
    if total_relevant <= 0:
        return 0.0
    hits = sum(1 for r in relevances[:k] if r >= threshold)
    return hits / total_relevant


def average_precision(relevances: Sequence[int], threshold: int = 2) -> float:
    """Mean of precision values computed at each relevant item position."""
    hits = 0
    sum_prec = 0.0
    for idx, rel in enumerate(relevances, start=1):
        if rel >= threshold:
            hits += 1
            sum_prec += hits / idx
    return sum_prec / hits if hits > 0 else 0.0


def reciprocal_rank(relevances: Sequence[int], threshold: int = 2) -> float:
    """Reciprocal of the rank of the first relevant result."""
    for idx, rel in enumerate(relevances, start=1):
        if rel >= threshold:
            return 1.0 / idx
    return 0.0


def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    """Discounted Cumulative Gain using exponential relevance gain (2^rel - 1)."""
    return sum(
        ((2 ** rel) - 1) / math.log2(idx + 2)
        for idx, rel in enumerate(relevances[:k])
    )


def ndcg_at_k(relevances: Sequence[int], ideal_relevances: Sequence[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K."""
    ideal = dcg_at_k(sorted(ideal_relevances, reverse=True), k)
    if ideal <= 1e-12:
        return 0.0
    return dcg_at_k(relevances, k) / ideal


def evaluate_model_on_jobs(
    ranker: IntelligentResumeRanker,
    jobs: Sequence[dict[str, Any]],
    relevance_labels: dict[str, dict[str, int]],
    mode: str,
    weights: RankingWeights | None = None,
) -> dict[str, float]:
    """Compute macro-averaged IR metrics across a set of benchmark jobs."""
    p3_list, p5_list, r5_list, ndcg5_list, ndcg10_list, map_list, mrr_list = (
        [], [], [], [], [], [], []
    )

    for job in jobs:
        job_id = job["id"]
        labels = relevance_labels[job_id]
        ranked = ranker.rank(job, weights=weights, mode=mode)
        ordered_rels = [labels[item["resume_id"]] for item in ranked]
        all_rels = list(labels.values())
        total_rel = sum(1 for r in all_rels if r >= 2)

        p3_list.append(precision_at_k(ordered_rels, 3))
        p5_list.append(precision_at_k(ordered_rels, 5))
        r5_list.append(recall_at_k(ordered_rels, total_rel, 5))
        ndcg5_list.append(ndcg_at_k(ordered_rels, all_rels, 5))
        ndcg10_list.append(ndcg_at_k(ordered_rels, all_rels, 10))
        map_list.append(average_precision(ordered_rels))
        mrr_list.append(reciprocal_rank(ordered_rels))

    n = max(1, len(jobs))
    return {
        "P@3": round(sum(p3_list) / n, 4),
        "P@5": round(sum(p5_list) / n, 4),
        "R@5": round(sum(r5_list) / n, 4),
        "NDCG@5": round(sum(ndcg5_list) / n, 4),
        "NDCG@10": round(sum(ndcg10_list) / n, 4),
        "MAP": round(sum(map_list) / n, 4),
        "MRR": round(sum(mrr_list) / n, 4),
    }


def run_ablation_benchmark(
    resumes: Sequence[dict[str, Any]],
    jobs: Sequence[dict[str, Any]],
    relevance_labels: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Run full comparison of baselines, hybrid model, and Leave-One-Job-Out CV Learned LTR."""
    job_texts = [f"{j['title']}\n{j['description']}" for j in jobs]
    ranker = IntelligentResumeRanker().fit(resumes, extra_corpus_texts=job_texts)

    models: dict[str, dict[str, float]] = {}
    for mode, label in (
        ("tfidf", "TF-IDF Cosine (Baseline)"),
        ("bm25", "Okapi BM25 (Lexical)"),
        ("lsa", "LSA SVD (Semantic)"),
        ("skill", "Skill Ontology Only"),
        ("hybrid", "Hybrid Multi-Signal (Ours)"),
    ):
        models[label] = evaluate_model_on_jobs(ranker, jobs, relevance_labels, mode=mode)

    # Leave-One-Job-Out Cross-Validation for Learned LTR weights
    cv_p3, cv_p5, cv_r5, cv_ndcg5, cv_ndcg10, cv_map, cv_mrr = (
        [], [], [], [], [], [], []
    )
    learned_weight_folds: list[dict[str, float]] = []
    for holdout_idx, holdout_job in enumerate(jobs):
        train_jobs = [j for i, j in enumerate(jobs) if i != holdout_idx]
        fold_weights = ranker.fit_ltr_weights(train_jobs, relevance_labels)
        learned_weight_folds.append(fold_weights.as_dict())
        fold_metrics = evaluate_model_on_jobs(
            ranker, [holdout_job], relevance_labels, mode="hybrid", weights=fold_weights
        )
        cv_p3.append(fold_metrics["P@3"])
        cv_p5.append(fold_metrics["P@5"])
        cv_r5.append(fold_metrics["R@5"])
        cv_ndcg5.append(fold_metrics["NDCG@5"])
        cv_ndcg10.append(fold_metrics["NDCG@10"])
        cv_map.append(fold_metrics["MAP"])
        cv_mrr.append(fold_metrics["MRR"])

    n = max(1, len(jobs))
    models["Learned LTR (LOO-CV)"] = {
        "P@3": round(sum(cv_p3) / n, 4),
        "P@5": round(sum(cv_p5) / n, 4),
        "R@5": round(sum(cv_r5) / n, 4),
        "NDCG@5": round(sum(cv_ndcg5) / n, 4),
        "NDCG@10": round(sum(cv_ndcg10) / n, 4),
        "MAP": round(sum(cv_map) / n, 4),
        "MRR": round(sum(cv_mrr) / n, 4),
    }

    full_ltr_weights = ranker.fit_ltr_weights(jobs, relevance_labels).as_dict()
    return {
        "num_jobs": len(jobs),
        "num_resumes": len(resumes),
        "models": models,
        "learned_weights": full_ltr_weights,
    }
