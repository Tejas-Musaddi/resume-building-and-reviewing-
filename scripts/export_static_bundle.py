"""Export precomputed DS models, ontology, and benchmark results for static GitHub Pages mode."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation import run_ablation_benchmark
from src.ranker import DEFAULT_WEIGHTS, IntelligentResumeRanker
from src.skill_taxonomy import RELATED_SKILLS, SKILL_TAXONOMY


def main() -> None:
    data_dir = ROOT_DIR / "data"
    jobs = json.loads((data_dir / "jobs.json").read_text(encoding="utf-8"))
    resumes = json.loads((data_dir / "resumes.json").read_text(encoding="utf-8"))
    labels = json.loads((data_dir / "relevance_labels.json").read_text(encoding="utf-8"))

    job_texts = [f"{j['title']}\n{j['description']}" for j in jobs]
    ranker = IntelligentResumeRanker().fit(resumes, extra_corpus_texts=job_texts)
    benchmark = run_ablation_benchmark(resumes, jobs, labels)

    bundle = {
        "jobs": jobs,
        "resumes": resumes,
        "relevance_labels": labels,
        "benchmark": benchmark,
        "default_weights": DEFAULT_WEIGHTS,
        "skill_taxonomy": SKILL_TAXONOMY,
        "related_skills": RELATED_SKILLS,
        "lsa_model": {
            "vocab": ranker.vectorizer.vocab_,
            "idf": [round(float(x), 6) for x in ranker.vectorizer.idf_],
            "lsa_basis": [[round(float(v), 6) for v in row] for row in ranker.vectorizer.lsa_basis_],
        },
    }

    out_path = data_dir / "static_bundle.json"
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported static DS bundle to {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
