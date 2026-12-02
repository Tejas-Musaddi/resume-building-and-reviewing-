"""Structured skill ontology, alias normalization, and related-skill graph."""

from __future__ import annotations

import re
from typing import Iterable


# Canonical skill -> metadata (category, aliases)
SKILL_TAXONOMY: dict[str, dict[str, object]] = {
    "python": {"category": "programming", "aliases": ["py", "python3"]},
    "javascript": {"category": "programming", "aliases": ["js", "ecmascript"]},
    "typescript": {"category": "programming", "aliases": ["ts"]},
    "java": {"category": "programming", "aliases": ["jdk"]},
    "c++": {"category": "programming", "aliases": ["cpp"]},
    "go": {"category": "programming", "aliases": ["golang"]},
    "rust": {"category": "programming", "aliases": ["rustlang"]},
    "r": {"category": "programming", "aliases": ["rlang", "r language"]},
    "sql": {"category": "data", "aliases": ["t-sql", "pl/sql", "mysql", "sqlite"]},
    "postgresql": {"category": "data", "aliases": ["postgres", "psql"]},
    "mongodb": {"category": "data", "aliases": ["mongo"]},
    "elasticsearch": {"category": "data", "aliases": ["elastic search", "opensearch"]},
    "bigquery": {"category": "data", "aliases": ["google bigquery"]},
    "snowflake": {"category": "data", "aliases": ["snowflake db"]},
    "dbt": {"category": "data", "aliases": ["data build tool"]},
    "etl": {"category": "data", "aliases": ["elt", "data pipelines", "data pipeline"]},
    "data warehousing": {"category": "data", "aliases": ["data warehouse", "dwh", "redshift"]},
    "apache spark": {"category": "big_data", "aliases": ["spark"]},
    "pyspark": {"category": "big_data", "aliases": ["py-spark"]},
    "kafka": {"category": "big_data", "aliases": ["apache kafka"]},
    "airflow": {"category": "big_data", "aliases": ["apache airflow"]},
    "machine learning": {"category": "ml_ai", "aliases": ["ml", "predictive modeling", "statistical learning"]},
    "deep learning": {"category": "ml_ai", "aliases": ["dl", "neural networks", "neural network"]},
    "scikit-learn": {"category": "ml_ai", "aliases": ["sklearn", "scikit learn"]},
    "xgboost": {"category": "ml_ai", "aliases": ["xgb", "gradient boosting"]},
    "pytorch": {"category": "ml_ai", "aliases": ["torch"]},
    "tensorflow": {"category": "ml_ai", "aliases": ["tf", "keras"]},
    "nlp": {"category": "ml_ai", "aliases": ["natural language processing", "text mining", "computational linguistics"]},
    "transformers": {"category": "ml_ai", "aliases": ["bert", "sentence transformers"]},
    "llm": {"category": "ml_ai", "aliases": ["llms", "large language models", "large language model", "rag", "langchain"]},
    "huggingface": {"category": "ml_ai", "aliases": ["hugging face"]},
    "information retrieval": {"category": "ml_ai", "aliases": ["semantic search", "search ranking", "bm25", "document retrieval"]},
    "vector databases": {"category": "ml_ai", "aliases": ["vector database", "vector db", "qdrant", "pinecone", "faiss", "milvus"]},
    "computer vision": {"category": "ml_ai", "aliases": ["cv", "image segmentation", "object detection"]},
    "opencv": {"category": "ml_ai", "aliases": ["cv2"]},
    "cuda": {"category": "ml_ai", "aliases": ["tensorrt", "gpu acceleration"]},
    "onnx": {"category": "ml_ai", "aliases": ["onnx runtime"]},
    "pandas": {"category": "analytics", "aliases": ["pd", "numpy"]},
    "statistics": {"category": "analytics", "aliases": ["statistical analysis", "hypothesis testing", "bayesian", "causal inference"]},
    "a/b testing": {"category": "analytics", "aliases": ["ab testing", "experimentation", "randomized controlled trials"]},
    "feature engineering": {"category": "analytics", "aliases": ["feature selection", "feature extraction"]},
    "tableau": {"category": "analytics", "aliases": ["tableau desktop"]},
    "power bi": {"category": "analytics", "aliases": ["powerbi"]},
    "excel": {"category": "analytics", "aliases": ["microsoft excel", "ms excel"]},
    "data visualization": {"category": "analytics", "aliases": ["dataviz", "dashboards", "dashboarding"]},
    "product analytics": {"category": "analytics", "aliases": ["funnel analysis", "cohort retention", "kpi"]},
    "fastapi": {"category": "backend", "aliases": ["fast api"]},
    "rest api": {"category": "backend", "aliases": ["restful", "rest apis", "api development"]},
    "graphql": {"category": "backend", "aliases": ["apollo"]},
    "redis": {"category": "backend", "aliases": ["redis cache"]},
    "celery": {"category": "backend", "aliases": ["task queue"]},
    "microservices": {"category": "backend", "aliases": ["microservice", "distributed systems"]},
    "spring boot": {"category": "backend", "aliases": ["springboot"]},
    "react": {"category": "frontend", "aliases": ["reactjs", "react.js"]},
    "next.js": {"category": "frontend", "aliases": ["nextjs"]},
    "html": {"category": "frontend", "aliases": ["html5"]},
    "css": {"category": "frontend", "aliases": ["css3"]},
    "tailwind css": {"category": "frontend", "aliases": ["tailwindcss", "tailwind"]},
    "docker": {"category": "cloud_ops", "aliases": ["containers", "containerization"]},
    "kubernetes": {"category": "cloud_ops", "aliases": ["k8s", "eks", "gke"]},
    "aws": {"category": "cloud_ops", "aliases": ["amazon web services", "ec2", "s3"]},
    "gcp": {"category": "cloud_ops", "aliases": ["google cloud", "google cloud platform"]},
    "azure": {"category": "cloud_ops", "aliases": ["microsoft azure"]},
    "terraform": {"category": "cloud_ops", "aliases": ["iac", "infrastructure as code"]},
    "ci/cd": {"category": "cloud_ops", "aliases": ["cicd", "github actions", "jenkins"]},
    "mlops": {"category": "cloud_ops", "aliases": ["ml ops", "model serving"]},
    "mlflow": {"category": "cloud_ops", "aliases": ["ml flow"]},
    "prometheus": {"category": "cloud_ops", "aliases": ["grafana", "observability"]},
    "linux": {"category": "cloud_ops", "aliases": ["ubuntu", "bash", "unix"]},
    "git": {"category": "engineering", "aliases": ["github", "gitlab"]},
    "unit testing": {"category": "engineering", "aliases": ["pytest", "jest", "tdd"]},
    "agile": {"category": "product", "aliases": ["scrum"]},
    "roadmap": {"category": "product", "aliases": ["product strategy"]},
    "seo": {"category": "marketing", "aliases": ["search engine optimization"]},
    "google analytics": {"category": "marketing", "aliases": ["ga4"]},
    "copywriting": {"category": "marketing", "aliases": ["content writing"]},
    "social media": {"category": "marketing", "aliases": ["paid social"]},
    "networking": {"category": "cloud_ops", "aliases": ["vpc", "tcp/ip"]},
}

# Soft semantic neighbors (partial credit when exact skill is absent)
RELATED_SKILLS: dict[str, dict[str, float]] = {
    "apache spark": {"pyspark": 0.85, "etl": 0.4},
    "pyspark": {"apache spark": 0.85, "python": 0.35},
    "sql": {"postgresql": 0.65, "bigquery": 0.5, "snowflake": 0.5},
    "postgresql": {"sql": 0.65},
    "bigquery": {"sql": 0.5, "data warehousing": 0.55},
    "snowflake": {"sql": 0.5, "data warehousing": 0.65},
    "pytorch": {"tensorflow": 0.65, "deep learning": 0.6},
    "tensorflow": {"pytorch": 0.65, "deep learning": 0.6},
    "scikit-learn": {"machine learning": 0.6, "xgboost": 0.5},
    "xgboost": {"scikit-learn": 0.55, "machine learning": 0.55},
    "tableau": {"power bi": 0.7, "data visualization": 0.65},
    "power bi": {"tableau": 0.7, "data visualization": 0.65},
    "nlp": {"transformers": 0.65, "llm": 0.55},
    "transformers": {"nlp": 0.6, "huggingface": 0.75, "llm": 0.7},
    "llm": {"transformers": 0.7, "nlp": 0.6, "huggingface": 0.55},
    "huggingface": {"transformers": 0.75, "nlp": 0.5, "llm": 0.55},
    "docker": {"kubernetes": 0.55},
    "kubernetes": {"docker": 0.55},
    "aws": {"gcp": 0.45, "azure": 0.45},
    "gcp": {"aws": 0.45, "azure": 0.45},
    "azure": {"aws": 0.45, "gcp": 0.45},
    "next.js": {"react": 0.7, "typescript": 0.4},
    "information retrieval": {"elasticsearch": 0.6, "vector databases": 0.6},
    "elasticsearch": {"information retrieval": 0.6},
}


def _build_alias_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, meta in SKILL_TAXONOMY.items():
        lookup[canonical.lower()] = canonical
        for alias in meta["aliases"]:  # type: ignore[index]
            lookup[str(alias).lower()] = canonical
    return lookup


ALIAS_TO_CANONICAL: dict[str, str] = _build_alias_lookup()


def normalize_skill(skill: str) -> str:
    """Normalize a skill string to its canonical taxonomy name when known."""
    cleaned = re.sub(r"\s+", " ", skill.strip().lower())
    return ALIAS_TO_CANONICAL.get(cleaned, cleaned)


def normalize_skills(skills: Iterable[str]) -> list[str]:
    """Deduplicate and normalize a collection of skills preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for s in skills:
        norm = normalize_skill(s)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def extract_skills_from_text(text: str) -> list[str]:
    """Extract canonical skills from free-form resume or JD text."""
    lowered = text.lower()
    # Sort longest surface forms first so multi-word skills match before tokens
    candidates = sorted(ALIAS_TO_CANONICAL.keys(), key=len, reverse=True)
    found: set[str] = set()
    for form in candidates:
        # Guard single-letter 'r' against initials ("R. Sharma") or "R&D"
        if form == "r":
            if re.search(r"(?<![A-Za-z0-9])R(?![A-Za-z0-9&\.])", text):
                found.add("r")
            continue
        # Handle special characters like c++, a/b testing, next.js, ci/cd
        escaped = re.escape(form)
        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
        if re.search(pattern, lowered):
            found.add(ALIAS_TO_CANONICAL[form])
    return sorted(found)


def compute_skill_alignment(
    required_skills: Iterable[str],
    preferred_skills: Iterable[str],
    candidate_skills: Iterable[str],
) -> dict[str, object]:
    """Compute exact + related-skill weighted coverage and skill gap lists."""
    req = normalize_skills(required_skills)
    pref = normalize_skills(preferred_skills)
    cand = set(normalize_skills(candidate_skills))

    matched_req: list[str] = []
    partial_req: list[str] = []
    missing_req: list[str] = []

    req_score_sum = 0.0
    for skill in req:
        if skill in cand:
            matched_req.append(skill)
            req_score_sum += 1.0
        else:
            # Check semantic neighbors
            neighbors = RELATED_SKILLS.get(skill, {})
            best_partial = max((w for n, w in neighbors.items() if n in cand), default=0.0)
            if best_partial > 0.0:
                partial_req.append(skill)
                req_score_sum += 0.55 * best_partial
            else:
                missing_req.append(skill)

    matched_pref = [s for s in pref if s in cand]
    missing_pref = [s for s in pref if s not in cand]

    req_coverage = req_score_sum / len(req) if req else 1.0
    pref_coverage = len(matched_pref) / len(pref) if pref else 1.0
    if req and pref:
        combined_score = 0.78 * req_coverage + 0.22 * pref_coverage
    elif req:
        combined_score = req_coverage
    elif pref:
        combined_score = pref_coverage
    else:
        combined_score = 1.0

    return {
        "score": round(min(1.0, combined_score), 4),
        "required_coverage": round(req_coverage, 4),
        "preferred_coverage": round(pref_coverage, 4),
        "matched_required": matched_req,
        "partial_required": partial_req,
        "missing_required": missing_req,
        "matched_preferred": matched_pref,
        "missing_preferred": missing_pref,
        "all_candidate_skills": sorted(cand),
    }
