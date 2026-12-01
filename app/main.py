"""FastAPI backend for the Intelligent Job Matching and Resume Ranking System."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.document_parser import extract_text_from_bytes
from src.evaluation import run_ablation_benchmark
from src.preprocessing import parse_document
from src.ranker import DEFAULT_WEIGHTS, IntelligentResumeRanker, RankingWeights
from src.skill_taxonomy import normalize_skills


DATA_DIR = ROOT_DIR / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"


class WeightConfig(BaseModel):
    skill_score: float = DEFAULT_WEIGHTS["skill_score"]
    semantic_lsa_score: float = DEFAULT_WEIGHTS["semantic_lsa_score"]
    bm25_score: float = DEFAULT_WEIGHTS["bm25_score"]
    experience_score: float = DEFAULT_WEIGHTS["experience_score"]
    education_score: float = DEFAULT_WEIGHTS["education_score"]


class RankRequest(BaseModel):
    job_id: Optional[str] = None
    job_title: Optional[str] = None
    job_description: Optional[str] = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_experience: Optional[float] = None
    education_required: Optional[str] = None
    mode: str = "hybrid"
    top_k: int = 12
    weights: Optional[WeightConfig] = None


class ResumeTextRequest(BaseModel):
    name: str
    current_role: str = "Candidate"
    text: str
    years_experience: Optional[float] = None
    education: Optional[str] = None


class JobCreateRequest(BaseModel):
    title: str
    department: str = "Custom"
    location: str = "Remote"
    description: str
    min_experience: Optional[float] = None
    education_required: Optional[str] = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)


class AppState:
    """In-memory repository and fitted ranker index."""

    def __init__(self) -> None:
        self.jobs: list[dict[str, Any]] = json.loads((DATA_DIR / "jobs.json").read_text(encoding="utf-8"))
        self.resumes: list[dict[str, Any]] = json.loads((DATA_DIR / "resumes.json").read_text(encoding="utf-8"))
        self.labels: dict[str, dict[str, int]] = json.loads(
            (DATA_DIR / "relevance_labels.json").read_text(encoding="utf-8")
        )
        self.ranker = IntelligentResumeRanker()
        self.learned_weights = RankingWeights()
        self.benchmark_cache: dict[str, Any] | None = None
        self.rebuild_index()

    def rebuild_index(self) -> None:
        job_texts = [f"{j['title']}\n{j['description']}" for j in self.jobs]
        self.ranker = IntelligentResumeRanker().fit(self.resumes, extra_corpus_texts=job_texts)
        benchmark_jobs = [j for j in self.jobs if j["id"] in self.labels]
        if benchmark_jobs:
            self.learned_weights = self.ranker.fit_ltr_weights(benchmark_jobs, self.labels)
        self.benchmark_cache = None


state = AppState()

app = FastAPI(
    title="Intelligent Job Matching & Resume Ranking System",
    description="Hybrid NLP, Skill Ontology, BM25/LSA & Learning-to-Rank Engine",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/styles.css")
def serve_styles() -> FileResponse:
    return FileResponse(STATIC_DIR / "styles.css")


@app.get("/app.js")
def serve_app_js() -> FileResponse:
    return FileResponse(STATIC_DIR / "app.js")


@app.get("/engine.js")
def serve_engine_js() -> FileResponse:
    return FileResponse(STATIC_DIR / "engine.js")


@app.get("/data/static_bundle.json")
def serve_static_bundle() -> FileResponse:
    return FileResponse(DATA_DIR / "static_bundle.json")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "jobs_count": len(state.jobs),
        "resumes_count": len(state.resumes),
        "default_weights": DEFAULT_WEIGHTS,
        "learned_weights": state.learned_weights.as_dict(),
    }


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    return {"jobs": state.jobs}


@app.post("/api/jobs")
def create_job(payload: JobCreateRequest) -> dict[str, Any]:
    parsed = parse_document(f"{payload.title}\n{payload.description}")
    job_id = f"JOB-CUSTOM-{len(state.jobs) + 1:03d}"
    req_skills = normalize_skills(payload.required_skills) if payload.required_skills else parsed.skills
    job = {
        "id": job_id,
        "title": payload.title.strip(),
        "department": payload.department.strip(),
        "location": payload.location.strip(),
        "min_experience": float(
            payload.min_experience if payload.min_experience is not None else parsed.years_experience
        ),
        "education_required": (payload.education_required or parsed.education_level or "bachelors").lower(),
        "required_skills": req_skills,
        "preferred_skills": normalize_skills(payload.preferred_skills),
        "description": payload.description.strip(),
    }
    state.jobs.append(job)
    state.rebuild_index()
    return {"job": job}


@app.get("/api/resumes")
def list_resumes() -> dict[str, Any]:
    summaries = [
        {
            "id": r["id"],
            "name": r["name"],
            "current_role": r.get("current_role", "Candidate"),
            "years_experience": r.get("years_experience", 0),
            "education": r.get("education", "bachelors"),
            "skills": r.get("skills", []),
            "preview": r["text"][:220] + ("..." if len(r["text"]) > 220 else ""),
            "text": r["text"],
        }
        for r in state.resumes
    ]
    return {"resumes": summaries}


def _register_resume(
    name: str,
    current_role: str,
    text: str,
    years_experience: Optional[float] = None,
    education: Optional[str] = None,
) -> dict[str, Any]:
    parsed = parse_document(text)
    resume_id = f"RES-U{len(state.resumes) + 1:03d}"
    resume = {
        "id": resume_id,
        "name": name.strip() or resume_id,
        "current_role": current_role.strip() or "Uploaded Candidate",
        "years_experience": float(
            years_experience if years_experience is not None else parsed.years_experience
        ),
        "education": (education or parsed.education_level or "bachelors").lower(),
        "skills": parsed.skills,
        "text": text.strip(),
    }
    state.resumes.append(resume)
    state.rebuild_index()
    return resume


@app.post("/api/resumes/text")
def add_resume_text(payload: ResumeTextRequest) -> dict[str, Any]:
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Resume text cannot be empty.")
    resume = _register_resume(
        name=payload.name,
        current_role=payload.current_role,
        text=payload.text,
        years_experience=payload.years_experience,
        education=payload.education,
    )
    return {"resume": resume}


@app.post("/api/resumes/upload")
def upload_resume(
    file: UploadFile = File(...),
    name: str = Form(""),
    current_role: str = Form("Uploaded Candidate"),
) -> dict[str, Any]:
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        text = extract_text_from_bytes(file.filename or "resume.txt", data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    inferred_name = name.strip() or Path(file.filename or "Candidate").stem.replace("_", " ").title()
    resume = _register_resume(name=inferred_name, current_role=current_role, text=text)
    return {"resume": resume}


@app.post("/api/rank")
def rank_candidates(payload: RankRequest) -> dict[str, Any]:
    job: dict[str, Any]
    if payload.job_id:
        found = next((j for j in state.jobs if j["id"] == payload.job_id), None)
        if not found:
            raise HTTPException(status_code=404, detail=f"Job '{payload.job_id}' not found.")
        job = dict(found)
    elif payload.job_description and payload.job_description.strip():
        title = (payload.job_title or "Custom Role").strip()
        parsed = parse_document(f"{title}\n{payload.job_description}")
        req_skills = normalize_skills(payload.required_skills) if payload.required_skills else parsed.skills
        job = {
            "id": "AD-HOC",
            "title": title,
            "department": "Ad-hoc Query",
            "location": "Custom",
            "min_experience": float(
                payload.min_experience if payload.min_experience is not None else parsed.years_experience
            ),
            "education_required": (payload.education_required or parsed.education_level or "bachelors").lower(),
            "required_skills": req_skills,
            "preferred_skills": normalize_skills(payload.preferred_skills),
            "description": payload.job_description.strip(),
        }
    else:
        raise HTTPException(status_code=400, detail="Provide either job_id or job_description.")

    mode = payload.mode.lower()
    if mode == "learned":
        weights = state.learned_weights
        engine_mode = "hybrid"
    elif payload.weights is not None:
        weights = RankingWeights(**payload.weights.model_dump())
        engine_mode = mode
    else:
        weights = RankingWeights()
        engine_mode = mode

    ranked = state.ranker.rank(job, weights=weights, mode=engine_mode, top_k=payload.top_k)
    ground_truth = state.labels.get(job["id"], {})
    for item in ranked:
        if item["resume_id"] in ground_truth:
            item["ground_truth_relevance"] = ground_truth[item["resume_id"]]

    return {
        "job": job,
        "mode": mode,
        "weights_used": weights.as_dict(),
        "total_resumes_evaluated": len(state.resumes),
        "results": ranked,
    }


@app.get("/api/evaluate")
def evaluate_models() -> dict[str, Any]:
    if state.benchmark_cache is None:
        benchmark_jobs = [j for j in state.jobs if j["id"] in state.labels]
        benchmark_resumes = [r for r in state.resumes if not r["id"].startswith("RES-U")]
        state.benchmark_cache = run_ablation_benchmark(benchmark_resumes, benchmark_jobs, state.labels)
    return state.benchmark_cache
