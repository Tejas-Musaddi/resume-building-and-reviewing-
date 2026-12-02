"""FastAPI backend for the Intelligent Job Matching and Resume Ranking System."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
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
from src.skill_taxonomy import RELATED_SKILLS, SKILL_TAXONOMY, normalize_skills


DATA_DIR = ROOT_DIR / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"
PORTAL_STATE_PATH = DATA_DIR / "portal_state.json"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _seed_users() -> list[dict[str, Any]]:
    demo_pw = _hash_password("demo123")
    return [
        {
            "id": "USR-CAND-DEMO",
            "name": "Priya Nair",
            "email": "priya.nair@demo.ai",
            "password_hash": demo_pw,
            "role": "candidate",
            "headline": "Machine Learning & NLP Engineer",
            "resume_id": "RES-002",
        },
        {
            "id": "USR-CAND-DS",
            "name": "Aarav Mehta",
            "email": "aarav.mehta@demo.ai",
            "password_hash": demo_pw,
            "role": "candidate",
            "headline": "Senior Data Scientist",
            "resume_id": "RES-001",
        },
        {
            "id": "USR-HR-DEMO",
            "name": "Anjali Rao",
            "email": "hr@talentpulse.ai",
            "password_hash": demo_pw,
            "role": "hr",
            "company": "TalentPulse AI Labs",
            "headline": "Head of Technical Recruiting",
        },
    ]


def _seed_applications(
    jobs: list[dict[str, Any]],
    resumes: list[dict[str, Any]],
    ranker: IntelligentResumeRanker,
) -> list[dict[str, Any]]:
    """Generate realistic initial Candidate Requests & Shortlisted entries for HR Demo."""
    specs = [
        ("JOB-002", "RES-002", "shortlisted", "priya.nair@demo.ai", "Strong PyTorch + semantic search alignment; schedule technical screen.", "Applied via Best Match Finder — 4 yrs fine-tuning BERT & Qdrant retrieval."),
        ("JOB-002", "RES-011", "interview", "siddharth.rao@demo.ai", "Panel scheduled for Friday 11:00 AM IST.", "Built hybrid BM25 + neural ranking microservices at DocuFind."),
        ("JOB-001", "RES-001", "shortlisted", "aarav.mehta@demo.ai", "Top DS match (XGBoost, PySpark, Bayesian A/B testing).", "Excited to lead experimentation & predictive modeling initiatives."),
        ("JOB-001", "RES-003", "pending", "rohan.kulkarni@demo.ai", "", "5+ yrs credit risk modeling & statistical hypothesis testing."),
        ("JOB-004", "RES-005", "pending", "vikram.singh@demo.ai", "", "High-throughput FastAPI, Postgres, Redis & Kubernetes experience."),
        ("JOB-005", "RES-006", "shortlisted", "ananya.gupta@demo.ai", "Great Spark + Kafka + Snowflake pipeline background.", "Interested in streaming ETL architecture role."),
        ("JOB-003", "RES-004", "pending", "sneha.verma@demo.ai", "", "4 yrs BigQuery, dbt, Tableau & Growth experimentation."),
        ("JOB-007", "RES-008", "interview", "meera.krishnan@demo.ai", "PhD Computer Vision + ONNX/CUDA optimization.", "Published vision perception scientist seeking applied research role."),
    ]
    jobs_map = {j["id"]: j for j in jobs}
    resumes_map = {r["id"]: r for r in resumes}
    seeded: list[dict[str, Any]] = []
    for idx, (job_id, res_id, status, email, notes, cover) in enumerate(specs, start=1):
        job = jobs_map.get(job_id)
        resume = resumes_map.get(res_id)
        if not job or not resume:
            continue
        analysis = ranker.score_resume_against_job(
            resume_text=resume["text"],
            job=job,
            explicit_skills=resume.get("skills"),
            years_experience=resume.get("years_experience"),
            education=resume.get("education"),
            candidate_name=resume["name"],
        )
        seeded.append(
            {
                "id": f"APP-{idx:03d}",
                "job_id": job["id"],
                "job_title": job["title"],
                "resume_id": resume["id"],
                "candidate_name": resume["name"],
                "candidate_email": email,
                "current_role": resume.get("current_role", "Candidate"),
                "years_experience": resume.get("years_experience", 0),
                "education": resume.get("education", "bachelors"),
                "skills": resume.get("skills", []),
                "match_percentage": analysis["match_percentage"],
                "features": analysis["features"],
                "skill_analysis": analysis["skill_analysis"],
                "explanation": analysis["explanation"],
                "cover_note": cover,
                "status": status,
                "hr_notes": notes,
                "created_at": _utc_now_iso(),
                "updated_at": _utc_now_iso(),
            }
        )
    return seeded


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
    top_k: int = Field(default=12, ge=1, le=100)
    weights: Optional[WeightConfig] = None


class ResumeTextRequest(BaseModel):
    name: str
    current_role: str = "Candidate"
    text: str
    years_experience: Optional[float] = None
    education: Optional[str] = None


class CandidateSaveResumeRequest(BaseModel):
    resume_id: Optional[str] = None
    name: str
    current_role: str = "Candidate"
    text: str
    years_experience: Optional[float] = None
    education: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    email: Optional[str] = None


class ResumeTestRequest(BaseModel):
    resume_text: str
    candidate_name: str = "Candidate"
    skills: list[str] = Field(default_factory=list)
    years_experience: Optional[float] = None
    education: Optional[str] = None
    job_id: Optional[str] = None
    job_title: Optional[str] = None
    job_description: Optional[str] = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_experience: Optional[float] = None
    education_required: Optional[str] = None
    mode: str = "hybrid"


class JobFinderRequest(BaseModel):
    resume_text: str
    skills: list[str] = Field(default_factory=list)
    years_experience: Optional[float] = None
    education: Optional[str] = None
    top_k: int = Field(default=10, ge=1, le=50)
    mode: str = "hybrid"


class JobCreateRequest(BaseModel):
    title: str
    department: str = "Custom"
    location: str = "Remote"
    description: str
    min_experience: Optional[float] = None
    education_required: Optional[str] = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)


class LoginRequest(BaseModel):
    email: str
    password: str
    role: Literal["candidate", "hr"]


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    role: Literal["candidate", "hr"]
    company: str = ""
    headline: str = ""


class ApplicationCreateRequest(BaseModel):
    job_id: str
    resume_id: Optional[str] = None
    candidate_name: str
    candidate_email: str = "candidate@demo.ai"
    current_role: str = "Candidate"
    resume_text: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    years_experience: Optional[float] = None
    education: Optional[str] = None
    cover_note: str = ""


class ApplicationUpdateRequest(BaseModel):
    status: Optional[Literal["pending", "shortlisted", "interview", "rejected"]] = None
    hr_notes: Optional[str] = None


class ShortlistFromRankRequest(BaseModel):
    job_id: str
    resume_id: str
    status: Literal["shortlisted", "interview", "rejected", "pending"] = "shortlisted"
    hr_notes: str = ""


def _resolve_job_payload(
    jobs: list[dict[str, Any]],
    job_id: Optional[str],
    job_title: Optional[str],
    job_description: Optional[str],
    required_skills: list[str],
    preferred_skills: list[str],
    min_experience: Optional[float],
    education_required: Optional[str],
) -> dict[str, Any]:
    if job_id:
        found = next((j for j in jobs if j["id"] == job_id), None)
        if not found:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return dict(found)
    if job_description and job_description.strip():
        title = (job_title or "Custom Role").strip()
        parsed = parse_document(f"{title}\n{job_description}")
        req_skills = normalize_skills(required_skills) if required_skills else parsed.skills
        return {
            "id": "AD-HOC",
            "title": title,
            "department": "Ad-hoc Query",
            "location": "Custom",
            "min_experience": float(min_experience if min_experience is not None else parsed.years_experience),
            "education_required": (education_required or parsed.education_level or "bachelors").lower(),
            "required_skills": req_skills,
            "preferred_skills": normalize_skills(preferred_skills),
            "description": job_description.strip(),
        }
    raise HTTPException(status_code=400, detail="Provide either job_id or job_description.")


class AppState:
    """In-memory repository, fitted ranker index, and optional JSON persistence."""

    def __init__(self) -> None:
        self.base_jobs: list[dict[str, Any]] = json.loads((DATA_DIR / "jobs.json").read_text(encoding="utf-8"))
        self.base_resumes: list[dict[str, Any]] = json.loads((DATA_DIR / "resumes.json").read_text(encoding="utf-8"))
        self.labels: dict[str, dict[str, int]] = json.loads(
            (DATA_DIR / "relevance_labels.json").read_text(encoding="utf-8")
        )
        self.jobs: list[dict[str, Any]] = []
        self.resumes: list[dict[str, Any]] = []
        self.users: list[dict[str, Any]] = []
        self.applications: list[dict[str, Any]] = []
        self.ranker = IntelligentResumeRanker()
        self.learned_weights = RankingWeights()
        self.benchmark_cache: dict[str, Any] | None = None
        self.load_or_init()

    def _persistence_enabled(self) -> bool:
        return os.environ.get("DISABLE_PORTAL_PERSISTENCE") != "1"

    def load_or_init(self) -> None:
        self.jobs = [dict(j) for j in self.base_jobs]
        self.resumes = [dict(r) for r in self.base_resumes]
        self.users = _seed_users()
        self.rebuild_index()
        self.applications = _seed_applications(self.jobs, self.resumes, self.ranker)

        if self._persistence_enabled() and PORTAL_STATE_PATH.exists():
            try:
                saved = json.loads(PORTAL_STATE_PATH.read_text(encoding="utf-8"))
                custom_jobs = saved.get("custom_jobs", [])
                custom_resumes = saved.get("custom_resumes", [])
                if custom_jobs:
                    existing_ids = {j["id"] for j in self.jobs}
                    for cj in custom_jobs:
                        if cj["id"] not in existing_ids:
                            self.jobs.append(cj)
                if custom_resumes:
                    res_map = {r["id"]: i for i, r in enumerate(self.resumes)}
                    for cr in custom_resumes:
                        if cr["id"] in res_map:
                            self.resumes[res_map[cr["id"]]] = cr
                        else:
                            self.resumes.append(cr)
                if custom_jobs or custom_resumes:
                    self.rebuild_index()
                if saved.get("users"):
                    self.users = saved["users"]
                if saved.get("applications") is not None:
                    self.applications = saved["applications"]
            except Exception:
                # Fall back cleanly to seeded state if saved JSON is corrupted
                pass

    def save_state(self) -> None:
        if not self._persistence_enabled():
            return
        base_job_ids = {j["id"] for j in self.base_jobs}
        base_res_map = {r["id"]: r for r in self.base_resumes}
        custom_jobs = [j for j in self.jobs if j["id"] not in base_job_ids]
        custom_resumes = [
            r for r in self.resumes
            if r["id"] not in base_res_map or r != base_res_map[r["id"]]
        ]
        payload = {
            "custom_jobs": custom_jobs,
            "custom_resumes": custom_resumes,
            "users": self.users,
            "applications": self.applications,
        }
        PORTAL_STATE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def reset_demo_state(self) -> None:
        if PORTAL_STATE_PATH.exists() and self._persistence_enabled():
            PORTAL_STATE_PATH.unlink(missing_ok=True)
        self.jobs = [dict(j) for j in self.base_jobs]
        self.resumes = [dict(r) for r in self.base_resumes]
        self.users = _seed_users()
        self.rebuild_index()
        self.applications = _seed_applications(self.jobs, self.resumes, self.ranker)

    def rebuild_index(self) -> None:
        job_texts = [f"{j['title']}\n{j['description']}" for j in self.jobs]
        self.ranker = IntelligentResumeRanker().fit(self.resumes, extra_corpus_texts=job_texts)
        benchmark_jobs = [j for j in self.jobs if j["id"] in self.labels]
        if benchmark_jobs:
            self.learned_weights = self.ranker.fit_ltr_weights(benchmark_jobs, self.labels)
        self.benchmark_cache = None

    def next_job_id(self) -> str:
        existing = {j["id"] for j in self.jobs}
        idx = len(self.jobs) + 1
        while f"JOB-CUSTOM-{idx:03d}" in existing:
            idx += 1
        return f"JOB-CUSTOM-{idx:03d}"

    def next_resume_id(self) -> str:
        existing = {r["id"] for r in self.resumes}
        idx = len(self.resumes) + 1
        while f"RES-U{idx:03d}" in existing:
            idx += 1
        return f"RES-U{idx:03d}"

    def next_app_id(self) -> str:
        existing = {a["id"] for a in self.applications}
        idx = len(self.applications) + 1
        while f"APP-{idx:03d}" in existing:
            idx += 1
        return f"APP-{idx:03d}"


state = AppState()

app = FastAPI(
    title="TalentPulse AI — Intelligent Job Matching & Resume Ranking System",
    description="Dual-Portal Candidate & HR Platform with Hybrid NLP, Skill Ontology, BM25/LSA & Learning-to-Rank",
    version="2.0.0",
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
        "applications_count": len(state.applications),
        "default_weights": DEFAULT_WEIGHTS,
        "learned_weights": state.learned_weights.as_dict(),
    }


@app.get("/api/taxonomy")
def get_taxonomy() -> dict[str, Any]:
    return {
        "skills": [
            {"name": k, "category": str(v["category"]), "aliases": list(v["aliases"])}  # type: ignore[arg-type]
            for k, v in SKILL_TAXONOMY.items()
        ],
        "related_skills": RELATED_SKILLS,
    }


def _public_user(u: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in u.items() if k != "password_hash"}


@app.post("/api/auth/login")
def login_portal(payload: LoginRequest) -> dict[str, Any]:
    email = payload.email.strip().lower()
    pw_hash = _hash_password(payload.password)
    user = next(
        (u for u in state.users if u["email"].lower() == email and u["role"] == payload.role),
        None,
    )
    if not user or user["password_hash"] != pw_hash:
        raise HTTPException(status_code=401, detail="Invalid email, password, or portal role.")
    return {"token": f"tok-{uuid.uuid4().hex[:16]}", "user": _public_user(user)}


@app.post("/api/auth/register")
def register_portal(payload: RegisterRequest) -> dict[str, Any]:
    email = payload.email.strip().lower()
    if not payload.name.strip() or not email or len(payload.password) < 4:
        raise HTTPException(status_code=400, detail="Name, valid email, and password (4+ chars) are required.")
    if any(u["email"].lower() == email and u["role"] == payload.role for u in state.users):
        raise HTTPException(status_code=409, detail="An account with this email already exists in this portal.")

    new_user: dict[str, Any] = {
        "id": f"USR-{uuid.uuid4().hex[:8].upper()}",
        "name": payload.name.strip(),
        "email": email,
        "password_hash": _hash_password(payload.password),
        "role": payload.role,
        "headline": payload.headline.strip() or ("Job Seeker" if payload.role == "candidate" else "Talent Recruiter"),
    }
    if payload.role == "hr":
        new_user["company"] = payload.company.strip() or "Partner Company"

    state.users.append(new_user)
    state.save_state()
    return {"token": f"tok-{uuid.uuid4().hex[:16]}", "user": _public_user(new_user)}


@app.post("/api/demo/reset")
def reset_demo() -> dict[str, Any]:
    state.reset_demo_state()
    return {"status": "reset", "applications_count": len(state.applications)}


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    return {"jobs": state.jobs}


@app.post("/api/jobs")
def create_job(payload: JobCreateRequest) -> dict[str, Any]:
    if not payload.title.strip() or not payload.description.strip():
        raise HTTPException(status_code=400, detail="Job title and description are required.")
    parsed = parse_document(f"{payload.title}\n{payload.description}")
    job_id = state.next_job_id()
    req_skills = normalize_skills(payload.required_skills) if payload.required_skills else parsed.skills
    job = {
        "id": job_id,
        "title": payload.title.strip(),
        "department": payload.department.strip() or "Custom",
        "location": payload.location.strip() or "Remote",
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
    state.save_state()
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
    explicit_skills: Optional[list[str]] = None,
    resume_id: Optional[str] = None,
) -> dict[str, Any]:
    parsed = parse_document(text, explicit_skills=explicit_skills)
    existing_idx = next((i for i, r in enumerate(state.resumes) if resume_id and r["id"] == resume_id), None)
    assigned_id = resume_id if existing_idx is not None else state.next_resume_id()
    resume = {
        "id": assigned_id,
        "name": name.strip() or assigned_id,
        "current_role": current_role.strip() or "Uploaded Candidate",
        "years_experience": float(
            years_experience if years_experience is not None else parsed.years_experience
        ),
        "education": (education or parsed.education_level or "bachelors").lower(),
        "skills": parsed.skills,
        "text": text.strip(),
    }
    if existing_idx is not None:
        state.resumes[existing_idx] = resume
    else:
        state.resumes.append(resume)
    state.rebuild_index()
    state.save_state()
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
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB limit.")
    try:
        text = extract_text_from_bytes(file.filename or "resume.txt", data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    inferred_name = name.strip() or Path(file.filename or "Candidate").stem.replace("_", " ").title()
    resume = _register_resume(name=inferred_name, current_role=current_role, text=text)
    return {"resume": resume}


@app.post("/api/candidate/save-resume")
def save_candidate_resume(payload: CandidateSaveResumeRequest) -> dict[str, Any]:
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Resume text cannot be empty.")
    resume = _register_resume(
        name=payload.name,
        current_role=payload.current_role,
        text=payload.text,
        years_experience=payload.years_experience,
        education=payload.education,
        explicit_skills=payload.skills or None,
        resume_id=payload.resume_id,
    )
    if payload.email:
        for u in state.users:
            if u["email"].lower() == payload.email.strip().lower() and u["role"] == "candidate":
                u["resume_id"] = resume["id"]
                u["name"] = resume["name"]
                u["headline"] = resume["current_role"]
        state.save_state()
    return {"resume": resume}


@app.post("/api/candidate/test-resume")
def test_candidate_resume(payload: ResumeTestRequest) -> dict[str, Any]:
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="Resume text cannot be empty.")
    job = _resolve_job_payload(
        state.jobs,
        payload.job_id,
        payload.job_title,
        payload.job_description,
        payload.required_skills,
        payload.preferred_skills,
        payload.min_experience,
        payload.education_required,
    )
    weights = state.learned_weights if payload.mode.lower() == "learned" else RankingWeights()
    return state.ranker.score_resume_against_job(
        resume_text=payload.resume_text,
        job=job,
        explicit_skills=payload.skills or None,
        years_experience=payload.years_experience,
        education=payload.education,
        weights=weights,
        candidate_name=payload.candidate_name,
    )


@app.post("/api/candidate/test-resume-file")
def test_candidate_resume_file(
    file: UploadFile = File(...),
    job_id: str = Form(""),
    job_title: str = Form(""),
    job_description: str = Form(""),
    candidate_name: str = Form("Candidate"),
) -> dict[str, Any]:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB limit.")
    try:
        text = extract_text_from_bytes(file.filename or "resume.txt", data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = _resolve_job_payload(
        state.jobs,
        job_id.strip() or None,
        job_title.strip() or None,
        job_description.strip() or None,
        [],
        [],
        None,
        None,
    )
    res = state.ranker.score_resume_against_job(
        resume_text=text,
        job=job,
        candidate_name=candidate_name.strip() or "Candidate",
    )
    res["extracted_text"] = text
    return res


@app.post("/api/candidate/find-jobs")
def find_best_jobs(payload: JobFinderRequest) -> dict[str, Any]:
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="Resume text cannot be empty.")
    weights = state.learned_weights if payload.mode.lower() == "learned" else RankingWeights()
    ranked_jobs = state.ranker.recommend_jobs_for_resume(
        resume_text=payload.resume_text,
        jobs=state.jobs,
        explicit_skills=payload.skills or None,
        years_experience=payload.years_experience,
        education=payload.education,
        weights=weights,
        top_k=payload.top_k,
    )
    return {"total_jobs_evaluated": len(state.jobs), "results": ranked_jobs}


@app.get("/api/applications")
def list_applications(
    job_id: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    candidate_email: Optional[str] = Query(default=None),
    resume_id: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    items = state.applications
    if job_id:
        items = [a for a in items if a["job_id"] == job_id]
    if status:
        items = [a for a in items if a["status"] == status]
    if candidate_email:
        email_l = candidate_email.strip().lower()
        items = [a for a in items if a.get("candidate_email", "").lower() == email_l]
    if resume_id:
        items = [a for a in items if a.get("resume_id") == resume_id]

    counts = {
        "total": len(state.applications),
        "pending": sum(1 for a in state.applications if a["status"] == "pending"),
        "shortlisted": sum(1 for a in state.applications if a["status"] == "shortlisted"),
        "interview": sum(1 for a in state.applications if a["status"] == "interview"),
        "rejected": sum(1 for a in state.applications if a["status"] == "rejected"),
    }
    return {"applications": sorted(items, key=lambda x: x["match_percentage"], reverse=True), "counts": counts}


@app.post("/api/applications")
def submit_application(payload: ApplicationCreateRequest) -> dict[str, Any]:
    job = next((j for j in state.jobs if j["id"] == payload.job_id), None)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{payload.job_id}' not found.")

    resume_obj = next((r for r in state.resumes if payload.resume_id and r["id"] == payload.resume_id), None)
    resume_text = (payload.resume_text or (resume_obj["text"] if resume_obj else "")).strip()
    if not resume_text:
        raise HTTPException(status_code=400, detail="Provide either a valid resume_id or resume_text.")

    if resume_obj is None:
        resume_obj = _register_resume(
            name=payload.candidate_name,
            current_role=payload.current_role,
            text=resume_text,
            years_experience=payload.years_experience,
            education=payload.education,
            explicit_skills=payload.skills or None,
        )

    existing = next(
        (
            a
            for a in state.applications
            if a["job_id"] == job["id"]
            and (
                a["resume_id"] == resume_obj["id"]
                or a.get("candidate_email", "").lower() == payload.candidate_email.strip().lower()
            )
        ),
        None,
    )
    if existing:
        raise HTTPException(status_code=409, detail="You have already applied to this role.")

    analysis = state.ranker.score_resume_against_job(
        resume_text=resume_obj["text"],
        job=job,
        explicit_skills=resume_obj.get("skills"),
        years_experience=resume_obj.get("years_experience"),
        education=resume_obj.get("education"),
        candidate_name=resume_obj["name"],
    )
    now = _utc_now_iso()
    app_record = {
        "id": state.next_app_id(),
        "job_id": job["id"],
        "job_title": job["title"],
        "resume_id": resume_obj["id"],
        "candidate_name": resume_obj["name"],
        "candidate_email": payload.candidate_email.strip().lower(),
        "current_role": resume_obj.get("current_role", payload.current_role),
        "years_experience": resume_obj.get("years_experience", 0),
        "education": resume_obj.get("education", "bachelors"),
        "skills": resume_obj.get("skills", []),
        "match_percentage": analysis["match_percentage"],
        "features": analysis["features"],
        "skill_analysis": analysis["skill_analysis"],
        "explanation": analysis["explanation"],
        "cover_note": payload.cover_note.strip(),
        "status": "pending",
        "hr_notes": "",
        "created_at": now,
        "updated_at": now,
    }
    state.applications.append(app_record)
    state.save_state()
    return {"application": app_record}


@app.patch("/api/applications/{app_id}")
def update_application(app_id: str, payload: ApplicationUpdateRequest) -> dict[str, Any]:
    record = next((a for a in state.applications if a["id"] == app_id), None)
    if not record:
        raise HTTPException(status_code=404, detail=f"Application '{app_id}' not found.")
    if payload.status is not None:
        record["status"] = payload.status
    if payload.hr_notes is not None:
        record["hr_notes"] = payload.hr_notes.strip()
    record["updated_at"] = _utc_now_iso()
    state.save_state()
    return {"application": record}


@app.post("/api/hr/shortlist")
def shortlist_from_ranker(payload: ShortlistFromRankRequest) -> dict[str, Any]:
    job = next((j for j in state.jobs if j["id"] == payload.job_id), None)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{payload.job_id}' not found.")
    resume = next((r for r in state.resumes if r["id"] == payload.resume_id), None)
    if not resume:
        raise HTTPException(status_code=404, detail=f"Resume '{payload.resume_id}' not found.")

    existing = next(
        (a for a in state.applications if a["job_id"] == job["id"] and a["resume_id"] == resume["id"]),
        None,
    )
    now = _utc_now_iso()
    if existing:
        existing["status"] = payload.status
        if payload.hr_notes:
            existing["hr_notes"] = payload.hr_notes.strip()
        existing["updated_at"] = now
        state.save_state()
        return {"application": existing}

    analysis = state.ranker.score_resume_against_job(
        resume_text=resume["text"],
        job=job,
        explicit_skills=resume.get("skills"),
        years_experience=resume.get("years_experience"),
        education=resume.get("education"),
        candidate_name=resume["name"],
    )
    app_record = {
        "id": state.next_app_id(),
        "job_id": job["id"],
        "job_title": job["title"],
        "resume_id": resume["id"],
        "candidate_name": resume["name"],
        "candidate_email": f"{resume['id'].lower()}@pool.local",
        "current_role": resume.get("current_role", "Candidate"),
        "years_experience": resume.get("years_experience", 0),
        "education": resume.get("education", "bachelors"),
        "skills": resume.get("skills", []),
        "match_percentage": analysis["match_percentage"],
        "features": analysis["features"],
        "skill_analysis": analysis["skill_analysis"],
        "explanation": analysis["explanation"],
        "cover_note": "Shortlisted directly by HR from AI Rank Studio.",
        "status": payload.status,
        "hr_notes": payload.hr_notes.strip(),
        "created_at": now,
        "updated_at": now,
    }
    state.applications.append(app_record)
    state.save_state()
    return {"application": app_record}


@app.post("/api/rank")
def rank_candidates(payload: RankRequest) -> dict[str, Any]:
    job = _resolve_job_payload(
        state.jobs,
        payload.job_id,
        payload.job_title,
        payload.job_description,
        payload.required_skills,
        payload.preferred_skills,
        payload.min_experience,
        payload.education_required,
    )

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
