# Intelligent Job Matching and Resume Ranking System

A complete, end-to-end Data Science project for **automated resume parsing, semantic job-candidate matching, explainable multi-signal ranking, and Information Retrieval (IR) evaluation**.

## Project Structure

```text
intelligent-job-matching-resume-ranking/
├── app/
│   ├── main.py                  # FastAPI backend API & static server
│   └── static/
│       ├── index.html           # Interactive Recruiter & DS Dashboard
│       ├── styles.css           # Modern analytical UI styling
│       └── app.js               # Frontend state, API calls & SVG charts
├── data/
│   ├── jobs.json                # Benchmark job descriptions
│   ├── resumes.json             # Diverse candidate resume dataset
│   ├── relevance_labels.json    # Graded ground-truth relevance (0–3)
│   └── sample_resumes/          # Sample PDF & TXT resumes for upload testing
├── docs/
│   └── PROJECT_PROPOSAL.md      # Academic DS synopsis, math & methodology
├── notebooks/
│   └── experimentation_and_evaluation.ipynb  # Executed DS analysis notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # Text cleaning, section & entity extraction
│   ├── document_parser.py       # TXT, MD, DOCX & PDF resume text extraction
│   ├── skill_taxonomy.py        # Normalized skill ontology & synonym graph
│   ├── vectorizer.py            # Pure NumPy/SciPy TF-IDF, BM25 & LSA embeddings
│   ├── ranker.py                # Hybrid multi-signal ranker + LTR weight optimizer
│   └── evaluation.py            # Precision@K, Recall@K, MRR, MAP & NDCG@K
├── tests/
│   └── test_pipeline.py         # End-to-end unit & API integration tests
├── scripts/
│   ├── generate_dataset.py      # Reproducible dataset & sample PDF generator
│   └── run_benchmark.py         # CLI evaluation & model comparison script
└── requirements.txt
```

## Quick Start

```bash
# 1. Run automated tests
python -m unittest discover -s tests -v

# 2. Run ranking benchmark & ablation study
python scripts/run_benchmark.py

# 3. Launch the interactive web app
uvicorn app.main:app --reload --port 8000
```

Then open `http://localhost:8000` in your browser.
