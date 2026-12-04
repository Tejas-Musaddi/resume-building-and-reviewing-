"""Hybrid multi-signal resume ranker, LTR weight learner, and explainability engine."""

from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

from app.dsa.heap import MinHeap
from app.dsa.merge_sort import sort_candidates
from src.preprocessing import EDUCATION_LEVELS, ParsedProfile, parse_document
from src.skill_taxonomy import compute_skill_alignment, normalize_skills
from src.vectorizer import BM25Scorer, TfidfLsaVectorizer


DEFAULT_WEIGHTS: dict[str, float] = {
    "skill_score": 0.42,
    "semantic_lsa_score": 0.22,
    "bm25_score": 0.16,
    "experience_score": 0.12,
    "education_score": 0.08,
}

FEATURE_ORDER: tuple[str, ...] = (
    "skill_score",
    "semantic_lsa_score",
    "bm25_score",
    "experience_score",
    "education_score",
)


@dataclass
class RankingWeights:
    """Normalized weights for combining ranking signals."""

    skill_score: float = DEFAULT_WEIGHTS["skill_score"]
    semantic_lsa_score: float = DEFAULT_WEIGHTS["semantic_lsa_score"]
    bm25_score: float = DEFAULT_WEIGHTS["bm25_score"]
    experience_score: float = DEFAULT_WEIGHTS["experience_score"]
    education_score: float = DEFAULT_WEIGHTS["education_score"]

    def as_dict(self) -> dict[str, float]:
        raw = {
            "skill_score": max(0.0, float(self.skill_score)),
            "semantic_lsa_score": max(0.0, float(self.semantic_lsa_score)),
            "bm25_score": max(0.0, float(self.bm25_score)),
            "experience_score": max(0.0, float(self.experience_score)),
            "education_score": max(0.0, float(self.education_score)),
        }
        total = sum(raw.values())
        if total <= 1e-12:
            return dict(DEFAULT_WEIGHTS)
        return {k: round(v / total, 4) for k, v in raw.items()}

    def as_vector(self) -> np.ndarray:
        normed = self.as_dict()
        return np.array([normed[k] for k in FEATURE_ORDER], dtype=np.float64)


def compute_experience_score(candidate_years: float, min_required_years: float) -> float:
    """Smooth asymmetric seniority fit score in [0, 1]."""
    if min_required_years <= 0:
        return 1.0
    if candidate_years >= min_required_years:
        bonus = min(1.0, (candidate_years - min_required_years) / 3.0)
        return round(0.88 + 0.12 * bonus, 4)
    ratio = max(0.0, candidate_years / min_required_years)
    return round(max(0.15, ratio ** 1.25), 4)


def compute_education_score(candidate_edu: str, required_edu: str) -> float:
    """Ordinal education compatibility score in [0, 1]."""
    cand_rank = EDUCATION_LEVELS.get(candidate_edu.lower(), 1)
    req_rank = EDUCATION_LEVELS.get(required_edu.lower(), 1)
    diff = cand_rank - req_rank
    if diff >= 0:
        return 1.0
    if diff == -1:
        return 0.60
    return 0.30


def _build_explanation(
    candidate_name: str,
    candidate_years: float,
    min_years: float,
    skill_info: dict[str, Any],
    features: dict[str, float],
) -> str:
    matched = skill_info["matched_required"]
    partial = skill_info["partial_required"]
    missing = skill_info["missing_required"]
    parts: list[str] = []

    req_total = len(matched) + len(partial) + len(missing)
    if req_total > 0:
        parts.append(f"Matched {len(matched)}/{req_total} required skills")
        if partial:
            parts.append(f"related coverage for {', '.join(partial)}")
    if missing:
        parts.append(f"missing: {', '.join(missing[:4])}{'...' if len(missing) > 4 else ''}")

    if candidate_years >= min_years:
        parts.append(f"meets experience ({candidate_years:g}y >= {min_years:g}y)")
    else:
        parts.append(f"below target experience ({candidate_years:g}y vs {min_years:g}y)")

    parts.append(
        f"semantic similarity {features['semantic_lsa_score']*100:.0f}%, BM25 {features['bm25_score']*100:.0f}%"
    )
    return f"{candidate_name}: " + "; ".join(parts) + "."


class IntelligentResumeRanker:
    """End-to-end hybrid NLP + Learning-to-Rank resume matching engine."""

    def __init__(self, n_lsa_components: int = 24) -> None:
        self.vectorizer = TfidfLsaVectorizer(ngram_range=(1, 2), min_df=1, n_components=n_lsa_components)
        self.bm25 = BM25Scorer(k1=1.5, b=0.75)
        self.resumes: list[dict[str, Any]] = []
        self.parsed_resumes: list[ParsedProfile] = []
        self.resume_tfidf: np.ndarray = np.array([])
        self.resume_lsa: np.ndarray = np.array([])
        self._pair_feature_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        self.is_fitted: bool = False

    def fit(self, resumes: Sequence[dict[str, Any]], extra_corpus_texts: Sequence[str] = ()) -> "IntelligentResumeRanker":
        """Index resumes and fit TF-IDF, LSA, and BM25 models."""
        self.resumes = list(resumes)
        self.parsed_resumes = [
            parse_document(r["text"], explicit_skills=r.get("skills"))
            for r in self.resumes
        ]
        resume_texts = [r["text"] for r in self.resumes]
        corpus = [*resume_texts, *extra_corpus_texts]

        self.vectorizer.fit(corpus)
        self.bm25.fit(resume_texts)
        self.resume_tfidf = self.vectorizer.transform_tfidf(resume_texts)
        self.resume_lsa = self.vectorizer.transform_lsa(resume_texts)
        self._pair_feature_cache.clear()
        self.is_fitted = True
        return self

    def compute_pair_features(self, job: dict[str, Any]) -> list[dict[str, Any]]:
        """Compute full feature vector and explainability artifacts for all resumes against a job."""
        if not self.is_fitted:
            raise RuntimeError("Ranker must be fitted before ranking.")

        cache_key = (
            job.get("id"),
            job.get("title", ""),
            job.get("description", ""),
            tuple(job.get("required_skills", [])),
            tuple(job.get("preferred_skills", [])),
            job.get("min_experience"),
            job.get("education_required"),
        )
        if cache_key in self._pair_feature_cache:
            return [copy.deepcopy(row) for row in self._pair_feature_cache[cache_key]]

        job_text = f"{job.get('title', '')}\n{job.get('description', '')}"
        parsed_job = parse_document(
            job_text,
            explicit_skills=[*job.get("required_skills", []), *job.get("preferred_skills", [])],
        )
        req_skills = normalize_skills(job.get("required_skills", []) or parsed_job.skills)
        pref_skills = normalize_skills(job.get("preferred_skills", []))
        min_exp = float(job.get("min_experience", parsed_job.years_experience or 0))
        req_edu = str(job.get("education_required", parsed_job.education_level or "bachelors"))

        job_tfidf = self.vectorizer.transform_tfidf([job_text])[0]
        job_lsa = self.vectorizer.transform_lsa([job_text])[0]

        tfidf_sims = np.clip(self.resume_tfidf @ job_tfidf, 0.0, 1.0)
        lsa_sims = np.clip(self.resume_lsa @ job_lsa, 0.0, 1.0)
        bm25_scores = self.bm25.score_normalized(job_text)

        rows: list[dict[str, Any]] = []
        for idx, (resume, parsed_cand) in enumerate(zip(self.resumes, self.parsed_resumes)):
            cand_skills = normalize_skills(resume.get("skills") or parsed_cand.skills)
            cand_years = float(resume.get("years_experience", parsed_cand.years_experience))
            cand_edu = str(resume.get("education", parsed_cand.education_level))

            skill_info = compute_skill_alignment(req_skills, pref_skills, cand_skills)
            exp_score = compute_experience_score(cand_years, min_exp)
            edu_score = compute_education_score(cand_edu, req_edu)

            features = {
                "skill_score": float(skill_info["score"]),
                "semantic_lsa_score": round(float(lsa_sims[idx]), 4),
                "bm25_score": round(float(bm25_scores[idx]), 4),
                "tfidf_score": round(float(tfidf_sims[idx]), 4),
                "experience_score": float(exp_score),
                "education_score": float(edu_score),
            }

            rows.append(
                {
                    "resume_id": resume["id"],
                    "name": resume.get("name", resume["id"]),
                    "current_role": resume.get("current_role", "Candidate"),
                    "years_experience": cand_years,
                    "education": cand_edu,
                    "features": features,
                    "skill_analysis": skill_info,
                    "explanation": _build_explanation(
                        resume.get("name", resume["id"]),
                        cand_years,
                        min_exp,
                        skill_info,
                        features,
                    ),
                }
            )
        self._pair_feature_cache[cache_key] = rows
        return [copy.deepcopy(row) for row in rows]

    def rank(
        self,
        job: dict[str, Any],
        weights: RankingWeights | None = None,
        mode: str = "hybrid",
        top_k: int | None = None,
        sort_by: str = "raw_score",
    ) -> list[dict[str, Any]]:
        """Rank indexed resumes for a job using MinHeap Top-K and manual Merge Sort."""
        w = (weights or RankingWeights()).as_dict()
        pairs = self.compute_pair_features(job)

        for item in pairs:
            feats = item["features"]
            if mode == "tfidf":
                score = feats["tfidf_score"]
            elif mode == "bm25":
                score = feats["bm25_score"]
            elif mode == "lsa":
                score = feats["semantic_lsa_score"]
            elif mode == "skill":
                score = feats["skill_score"]
            else:
                score = sum(w[k] * feats[k] for k in FEATURE_ORDER)

            item["raw_score"] = round(float(score), 4)
            item["match_percentage"] = round(float(score) * 100.0, 1)

        t0 = time.perf_counter()
        if sort_by in ("raw_score", "overall") and top_k is not None and 0 < top_k < len(pairs):
            # O(n log k) Top-K selection via manual Min Heap
            ordered, ops, _ = MinHeap.top_k_largest(
                pairs,
                k=top_k,
                key_fn=lambda x: (x["raw_score"], x["features"]["skill_score"]),
            )
            method_used = "min_heap_top_k"
        else:
            # Stable O(n log n) manual Merge Sort across chosen criterion
            ordered, sort_stats = sort_candidates(pairs, sort_by=sort_by, reverse=True)
            ops = sort_stats["comparisons"] + sort_stats["writes"]
            method_used = "manual_merge_sort"
            if top_k is not None and top_k > 0:
                ordered = ordered[:top_k]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        for rank_idx, item in enumerate(ordered, start=1):
            item["rank"] = rank_idx
            item["dsa_selection"] = {
                "method": method_used,
                "sort_by": sort_by,
                "operations": ops,
                "time_ms": elapsed_ms,
            }

        return ordered

    def fit_ltr_weights(
        self,
        jobs: Sequence[dict[str, Any]],
        relevance_labels: dict[str, dict[str, int]],
    ) -> RankingWeights:
        """Fit constrained non-negative feature weights via pairwise logistic LTR loss."""
        pair_diffs: list[np.ndarray] = []
        pair_weights: list[float] = []

        for job in jobs:
            job_id = job["id"]
            job_labels = relevance_labels.get(job_id, {})
            items = self.compute_pair_features(job)
            feat_mat = np.array(
                [[item["features"][k] for k in FEATURE_ORDER] for item in items],
                dtype=np.float64,
            )
            rels = [int(job_labels.get(item["resume_id"], 0)) for item in items]
            for i in range(len(items)):
                for j in range(len(items)):
                    delta_rel = rels[i] - rels[j]
                    if delta_rel > 0:
                        pair_diffs.append(feat_mat[i] - feat_mat[j])
                        pair_weights.append(float(delta_rel))

        if not pair_diffs:
            return RankingWeights()

        D = np.array(pair_diffs, dtype=np.float64)
        pw = np.array(pair_weights, dtype=np.float64)
        pw /= np.sum(pw)
        prior_w = RankingWeights().as_vector()

        def loss(w: np.ndarray) -> float:
            # Smooth pairwise logistic loss scaled for [0, 1] feature differences
            logits = np.clip(6.0 * (D @ w), -30.0, 30.0)
            rank_loss = float(np.sum(pw * np.logaddexp(0.0, -logits)))
            reg = 0.12 * float(np.sum((w - prior_w) ** 2))
            return rank_loss + reg

        init_w = prior_w.copy()
        bounds = [(0.04, 0.55)] * len(FEATURE_ORDER)
        constraints = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
        res = minimize(loss, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
        opt_w = res.x if res.success else init_w
        return RankingWeights(**{k: float(v) for k, v in zip(FEATURE_ORDER, opt_w)})

    def score_resume_against_job(
        self,
        resume_text: str,
        job: dict[str, Any],
        explicit_skills: Sequence[str] | None = None,
        years_experience: float | None = None,
        education: str | None = None,
        weights: RankingWeights | None = None,
        candidate_name: str = "Candidate",
    ) -> dict[str, Any]:
        """Evaluate an arbitrary/unsaved resume text against a job with ATS audit tips."""
        if not self.is_fitted:
            raise RuntimeError("Ranker must be fitted before scoring.")

        parsed_cand = parse_document(resume_text, explicit_skills=list(explicit_skills) if explicit_skills else None)
        cand_skills = normalize_skills(explicit_skills or parsed_cand.skills)
        cand_years = float(years_experience if years_experience is not None else parsed_cand.years_experience)
        cand_edu = str(education or parsed_cand.education_level)

        job_text = f"{job.get('title', '')}\n{job.get('description', '')}"
        parsed_job = parse_document(
            job_text,
            explicit_skills=[*job.get("required_skills", []), *job.get("preferred_skills", [])],
        )
        req_skills = normalize_skills(job.get("required_skills", []) or parsed_job.skills)
        pref_skills = normalize_skills(job.get("preferred_skills", []))
        min_exp = float(job.get("min_experience", parsed_job.years_experience or 0))
        req_edu = str(job.get("education_required", parsed_job.education_level or "bachelors"))

        cand_tfidf = self.vectorizer.transform_tfidf([resume_text])[0]
        cand_lsa = self.vectorizer.transform_lsa([resume_text])[0]
        job_tfidf = self.vectorizer.transform_tfidf([job_text])[0]
        job_lsa = self.vectorizer.transform_lsa([job_text])[0]

        tfidf_sim = float(np.clip(cand_tfidf @ job_tfidf, 0.0, 1.0))
        lsa_sim = float(np.clip(cand_lsa @ job_lsa, 0.0, 1.0))

        # Score candidate text directly against job tokens using fitted BM25 IDF
        from collections import Counter
        from src.preprocessing import generate_ngrams, tokenize

        cand_terms = generate_ngrams(tokenize(resume_text), (1, 2))
        job_terms = generate_ngrams(tokenize(job_text), (1, 2))
        cand_counts = Counter(cand_terms)
        dl = max(1, len(cand_terms))
        norm_factor = 1.0 - self.bm25.b + self.bm25.b * (dl / max(1.0, self.bm25.avg_doc_len))
        raw_bm25 = 0.0
        for term in job_terms:
            tf = cand_counts.get(term, 0)
            if tf > 0:
                idf = self.bm25.idf.get(term, 0.0)
                raw_bm25 += idf * ((tf * (self.bm25.k1 + 1.0)) / (tf + self.bm25.k1 * norm_factor))
        corpus_bm25 = self.bm25.score_all(job_text)
        corpus_max = float(np.max(corpus_bm25)) if len(corpus_bm25) else 0.0
        bm25_sim = float(np.clip(raw_bm25 / max(corpus_max, raw_bm25, 1e-6), 0.0, 1.0))

        skill_info = compute_skill_alignment(req_skills, pref_skills, cand_skills)
        exp_score = compute_experience_score(cand_years, min_exp)
        edu_score = compute_education_score(cand_edu, req_edu)

        features = {
            "skill_score": float(skill_info["score"]),
            "semantic_lsa_score": round(lsa_sim, 4),
            "bm25_score": round(bm25_sim, 4),
            "tfidf_score": round(tfidf_sim, 4),
            "experience_score": float(exp_score),
            "education_score": float(edu_score),
        }

        w = (weights or RankingWeights()).as_dict()
        composite = sum(w[k] * features[k] for k in FEATURE_ORDER)

        # ATS audit diagnostics & actionable suggestions
        word_count = len(re.findall(r"\b\w+\b", resume_text))
        has_metrics = bool(re.search(r"\b\d+(?:\.\d+)?%|\b\d+\+|\$\d+", resume_text))
        expected_sections = ["summary", "experience", "education", "skills"]
        present_sections = [s for s in expected_sections if s in parsed_cand.sections]
        missing_sections = [s for s in expected_sections if s not in parsed_cand.sections]

        recommendations: list[str] = []
        if skill_info["missing_required"]:
            recommendations.append(
                f"Add or demonstrate missing required skills: {', '.join(skill_info['missing_required'][:6])}."
            )
        if skill_info["partial_required"]:
            recommendations.append(
                f"You have related experience for {', '.join(skill_info['partial_required'])}; mention exact target tools if applicable."
            )
        if skill_info["missing_preferred"]:
            recommendations.append(
                f"Bonus skills that can boost your rank: {', '.join(skill_info['missing_preferred'][:4])}."
            )
        if cand_years < min_exp:
            recommendations.append(
                f"Role asks for {min_exp:g}+ yrs (detected {cand_years:g} yrs). Emphasize impactful project ownership."
            )
        if missing_sections:
            recommendations.append(
                f"Include clear ATS section headings for: {', '.join(missing_sections)}."
            )
        if not has_metrics:
            recommendations.append(
                "Quantify impact with numbers/metrics (e.g., '+18% accuracy', '10k+ req/s', '3x faster')."
            )
        if word_count < 90:
            recommendations.append("Resume text is brief (<90 words); expand bullet points with concrete tools and outcomes.")

        return {
            "job": job,
            "raw_score": round(float(composite), 4),
            "match_percentage": round(float(composite) * 100.0, 1),
            "features": features,
            "skill_analysis": skill_info,
            "parsed_profile": {
                "years_experience": cand_years,
                "education": cand_edu,
                "skills": cand_skills,
                "sections_found": present_sections,
                "missing_sections": missing_sections,
                "word_count": word_count,
                "has_quantified_metrics": has_metrics,
            },
            "explanation": _build_explanation(candidate_name, cand_years, min_exp, skill_info, features),
            "recommendations": recommendations,
        }

    def recommend_jobs_for_resume(
        self,
        resume_text: str,
        jobs: Sequence[dict[str, Any]],
        explicit_skills: Sequence[str] | None = None,
        years_experience: float | None = None,
        education: str | None = None,
        weights: RankingWeights | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Rank open jobs for a candidate resume ('Best Job For You' finder)."""
        scored = [
            self.score_resume_against_job(
                resume_text=resume_text,
                job=job,
                explicit_skills=explicit_skills,
                years_experience=years_experience,
                education=education,
                weights=weights,
            )
            for job in jobs
        ]
        scored.sort(key=lambda x: (x["raw_score"], x["features"]["skill_score"]), reverse=True)
        for idx, item in enumerate(scored, start=1):
            item["rank"] = idx
        if top_k is not None and top_k > 0:
            return scored[:top_k]
        return scored
