"""Automated unit and API integration tests for the resume ranking system."""

from __future__ import annotations

import io
import json
import sys
import unittest
import zipfile
from pathlib import Path

from fastapi import UploadFile

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import (
    RankRequest,
    evaluate_models,
    health,
    list_jobs,
    list_resumes,
    rank_candidates,
    upload_resume,
)
from src.document_parser import extract_text_from_bytes
from src.evaluation import ndcg_at_k, precision_at_k, run_ablation_benchmark
from src.preprocessing import extract_education_level, extract_years_experience, parse_document
from src.ranker import IntelligentResumeRanker
from src.skill_taxonomy import compute_skill_alignment, extract_skills_from_text, normalize_skill


class TestSkillAndPreprocessing(unittest.TestCase):
    def test_skill_alias_normalization(self) -> None:
        self.assertEqual(normalize_skill("k8s"), "kubernetes")
        self.assertEqual(normalize_skill("sklearn"), "scikit-learn")
        self.assertEqual(normalize_skill("ML"), "machine learning")
        extracted = extract_skills_from_text("Built REST APIs with FastAPI, Postgres, and k8s.")
        self.assertIn("fastapi", extracted)
        self.assertIn("postgresql", extracted)
        self.assertIn("kubernetes", extracted)

    def test_experience_and_education_extraction(self) -> None:
        text = "M.S. in Computer Science. 5+ years of industry experience with Python and SQL."
        self.assertEqual(extract_years_experience(text), 5.0)
        self.assertEqual(extract_education_level(text), "masters")
        profile = parse_document(text)
        self.assertIn("python", profile.skills)
        self.assertIn("sql", profile.skills)

    def test_partial_skill_credit(self) -> None:
        res = compute_skill_alignment(["apache spark"], [], ["pyspark"])
        self.assertEqual(res["partial_required"], ["apache spark"])
        self.assertGreater(res["score"], 0.3)


class TestDocumentParser(unittest.TestCase):
    def test_docx_extraction(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Jane Doe Python FastAPI</w:t></w:r></w:p></w:body></w:document>",
            )
        text = extract_text_from_bytes("resume.docx", buf.getvalue())
        self.assertIn("Jane Doe Python FastAPI", text)

    def test_sample_pdf_extraction(self) -> None:
        sample_pdf = ROOT_DIR / "data" / "sample_resumes" / "priya_nair_nlp_ml.pdf"
        text = extract_text_from_bytes(sample_pdf.name, sample_pdf.read_bytes())
        self.assertIn("Priya Nair", text)
        self.assertIn("PyTorch", text)


class TestRankerAndEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        data_dir = ROOT_DIR / "data"
        self.jobs = json.loads((data_dir / "jobs.json").read_text(encoding="utf-8"))
        self.resumes = json.loads((data_dir / "resumes.json").read_text(encoding="utf-8"))
        self.labels = json.loads((data_dir / "relevance_labels.json").read_text(encoding="utf-8"))

    def test_hybrid_ranker_beats_irrelevant_candidate(self) -> None:
        ranker = IntelligentResumeRanker().fit(self.resumes)
        ds_job = self.jobs[0]
        ranked = ranker.rank(ds_job, mode="hybrid")
        top_ids = [r["resume_id"] for r in ranked[:3]]
        self.assertIn("RES-001", top_ids)
        bottom_ids = [r["resume_id"] for r in ranked[-5:]]
        self.assertIn("RES-032", bottom_ids)  # Digital marketing resume ranked in bottom tier
        self.assertGreater(ranked[0]["match_percentage"], ranked[-1]["match_percentage"] + 40.0)

    def test_ir_metrics_math(self) -> None:
        self.assertAlmostEqual(precision_at_k([3, 2, 0, 1], 4, threshold=2), 0.5)
        self.assertAlmostEqual(ndcg_at_k([3, 2, 1, 0], [3, 2, 1, 0], 4), 1.0)

    def test_ablation_benchmark_runs(self) -> None:
        bench = run_ablation_benchmark(self.resumes, self.jobs, self.labels)
        hybrid_map = bench["models"]["Hybrid Multi-Signal (Ours)"]["MAP"]
        tfidf_map = bench["models"]["TF-IDF Cosine (Baseline)"]["MAP"]
        self.assertGreaterEqual(hybrid_map, tfidf_map)


class TestFastAPIEndpoints(unittest.TestCase):
    def test_health_jobs_resumes_and_rank(self) -> None:
        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertGreaterEqual(h["resumes_count"], 32)
        self.assertEqual(len(list_jobs()["jobs"]), h["jobs_count"])
        self.assertEqual(len(list_resumes()["resumes"]), h["resumes_count"])

        ranked = rank_candidates(RankRequest(job_id="JOB-002", mode="hybrid", top_k=5))
        self.assertEqual(len(ranked["results"]), 5)
        self.assertGreater(ranked["results"][0]["match_percentage"], 60.0)

    def test_ad_hoc_rank_and_evaluation_endpoint(self) -> None:
        ad_hoc = rank_candidates(
            RankRequest(
                job_title="NLP Engineer",
                job_description="Looking for Python, PyTorch, Transformers, NLP, and FastAPI experience.",
                top_k=3,
            )
        )
        self.assertEqual(len(ad_hoc["results"]), 3)
        eval_res = evaluate_models()
        self.assertIn("Hybrid Multi-Signal (Ours)", eval_res["models"])

    def test_upload_sample_pdf_handler(self) -> None:
        sample_pdf = ROOT_DIR / "data" / "sample_resumes" / "vikram_singh_backend.pdf"
        upload = UploadFile(
            filename="vikram_test.pdf",
            file=io.BytesIO(sample_pdf.read_bytes()),
        )
        res = upload_resume(file=upload, name="Vikram Upload Test", current_role="Backend Engineer")
        self.assertIn("fastapi", res["resume"]["skills"])


if __name__ == "__main__":
    unittest.main()
