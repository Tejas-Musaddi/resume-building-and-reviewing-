# Intelligent Job Matching and Resume Ranking System

A dual-portal Data Science & Recruiting platform (**Candidate Portal** + **HR / Company Portal**) powered by **automated resume parsing, semantic job-candidate matching, explainable multi-signal ranking, and Information Retrieval (IR) evaluation**.

## Key Features

- **Landing & Interactive Demo Pages**: Dedicated walkthrough pages for both portals with 1-click live demo access (`priya.nair@demo.ai` for Candidate, `hr@talentpulse.ai` for HR, password `demo123`).
- **Candidate Portal**:
  - **AI Resume Builder**: Multi-section editor with skill-taxonomy autocomplete, live ATS-formatted preview, `.txt` download, and print-to-PDF export.
  - **ATS Resume Tester**: Evaluate built, pasted, or uploaded (`.pdf`, `.docx`, `.txt`, `.md`) resumes against target jobs with signal breakdowns and improvement tips.
  - **Best Job For You Finder**: Ranks all open jobs against the candidate's profile with skill-gap highlights and 1-click Apply.
  - **My Applications Tracker**: Real-time application status synced with the HR Portal.
- **HR / Company Portal**:
  - **Candidate Requests Inbox**: Incoming applications automatically scored with Hybrid NLP, with 1-click **Shortlist / Interview / Reject** and recruiter feedback notes.
  - **Shortlisted Candidates Pipeline**: Finalist filtering, side-by-side candidate comparison, and CSV export.
  - **AI Rank & Match Studio**: Interactive weight tuning, Learned LTR mode, custom JD testing, and full resume inspection.
  - **Jobs & Talent Pool Manager + IR Evaluation Lab**: Publish new roles, upload resumes, and inspect Precision@K, Recall@K, MAP, MRR, and NDCG@K ablation metrics.

## Project Structure

```text
-Intelligent-Job-Matching-Resume-Ranking-System/
├── app/
│   ├── main.py                      # FastAPI backend API, auth/portal state & static server
│   └── static/
│       ├── index.html               # Dual-Portal UI (Landing, Demos, Auth, Candidate, HR)
│       ├── styles.css               # Obsidian dark-glass & ice-blue styling + print PDF styles
│       ├── app.js                   # Frontend state, portal views, SVG charts & API calls
│       └── engine.js                # Pure-browser DS engine mirror for static GitHub Pages mode
├── data/
│   ├── jobs.json                    # Benchmark job descriptions
│   ├── resumes.json                 # Diverse candidate resume dataset
│   ├── relevance_labels.json        # Graded ground-truth relevance (0–3)
│   ├── static_bundle.json           # Precomputed static DS bundle for GitHub Pages
│   └── sample_resumes/              # Sample PDF & TXT resumes for upload testing
├── docs/
│   └── PROJECT_PROPOSAL.md          # Academic DS synopsis, math & methodology
├── notebooks/
│   └── experimentation_and_evaluation.ipynb  # Executed DS analysis notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py             # Text cleaning, section & entity extraction
│   ├── document_parser.py           # TXT, MD, DOCX & PDF resume text extraction
│   ├── skill_taxonomy.py            # Normalized skill ontology & synonym graph
│   ├── vectorizer.py                # Pure NumPy/SciPy TF-IDF, BM25 & LSA embeddings
│   ├── ranker.py                    # Hybrid multi-signal ranker, LTR & Candidate ATS tools
│   └── evaluation.py                # Precision@K, Recall@K, MRR, MAP & NDCG@K
├── tests/
│   └── test_pipeline.py             # End-to-end unit & API integration tests
├── scripts/
│   ├── generate_dataset.py          # Reproducible dataset & sample PDF generator
│   ├── run_benchmark.py             # CLI evaluation & model comparison script
│   ├── export_static_bundle.py      # Exports static_bundle.json for GitHub Pages
│   └── build_notebook.py            # Rebuilds & executes the experimentation notebook
└── requirements.txt
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated tests
python -m unittest discover -s tests -v

# 3. Run ranking benchmark & ablation study
python scripts/run_benchmark.py

# 4. Launch the interactive web app
uvicorn app.main:app --reload --port 8000
```

Then open `http://localhost:8000` in your browser.
