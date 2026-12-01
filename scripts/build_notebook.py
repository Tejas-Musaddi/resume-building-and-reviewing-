"""Build and execute the Data Science experimentation and evaluation notebook."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import nbformat as nbf


ROOT_DIR = Path(__file__).resolve().parents[1]
NB_PATH = ROOT_DIR / "notebooks" / "experimentation_and_evaluation.ipynb"


def _execute_code_cell(code: str, namespace: dict[str, object], exec_count: int) -> nbf.NotebookNode:
    cell = nbf.v4.new_code_cell(code)
    cell["execution_count"] = exec_count
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, f"<cell-{exec_count}>", "exec"), namespace)
    output_text = buf.getvalue()
    if output_text:
        cell["outputs"] = [
            nbf.v4.new_output(output_type="stream", name="stdout", text=output_text)
        ]
    return cell


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    namespace: dict[str, object] = {}
    cells = [
        nbf.v4.new_markdown_cell(
            "# Intelligent Job Matching and Resume Ranking System\n"
            "## Data Science Experimentation, Modeling & IR Evaluation Notebook\n\n"
            "This notebook walks through:\n"
            "1. Exploratory Data Analysis (EDA) of the Job Description & Candidate Resume corpus.\n"
            "2. NLP Preprocessing & Skill Ontology Normalization.\n"
            "3. Multi-Signal Feature Extraction (TF-IDF, Okapi BM25, LSA SVD Embeddings, Skill Alignment, Seniority & Education Fit).\n"
            "4. Information Retrieval Evaluation (`P@3`, `P@5`, `R@5`, `NDCG@5`, `NDCG@10`, `MAP`, `MRR`) across Baselines vs. Hybrid Ranker vs. Leave-One-Job-Out Learned LTR.\n"
            "5. Explainable Candidate Ranking Case Study."
        ),
        _execute_code_cell(
            "import json\n"
            "import sys\n"
            "from collections import Counter\n"
            "from pathlib import Path\n\n"
            "import numpy as np\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if not (ROOT / 'data').exists():\n"
            "    ROOT = ROOT / 'intelligent-job-matching-resume-ranking'\n"
            "if str(ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(ROOT))\n\n"
            "from src.evaluation import run_ablation_benchmark\n"
            "from src.ranker import IntelligentResumeRanker\n\n"
            "data_dir = ROOT / 'data'\n"
            "jobs = json.loads((data_dir / 'jobs.json').read_text(encoding='utf-8'))\n"
            "resumes = json.loads((data_dir / 'resumes.json').read_text(encoding='utf-8'))\n"
            "labels = json.loads((data_dir / 'relevance_labels.json').read_text(encoding='utf-8'))\n\n"
            "print(f'Loaded {len(jobs)} jobs and {len(resumes)} resumes.')\n",
            namespace,
            1,
        ),
        nbf.v4.new_markdown_cell("## 1. Exploratory Data Analysis (EDA)"),
        _execute_code_cell(
            "exp_years = [r['years_experience'] for r in resumes]\n"
            "edu_counts = Counter(r['education'] for r in resumes)\n"
            "skill_counts = Counter(s for r in resumes for s in r['skills'])\n"
            "rel_dist = Counter(v for job_map in labels.values() for v in job_map.values())\n\n"
            "print(f'Experience years -> min: {min(exp_years)}, median: {np.median(exp_years):.1f}, max: {max(exp_years)}')\n"
            "print('Education distribution:', dict(edu_counts))\n"
            "print('Graded relevance distribution (0-3):', dict(sorted(rel_dist.items())))\n"
            "print('Top 12 skills across candidate pool:')\n"
            "for skill, count in skill_counts.most_common(12):\n"
            "    print(f'  {skill:<22} {count}')\n",
            namespace,
            2,
        ),
        nbf.v4.new_markdown_cell("## 2. Ablation Benchmark & Leave-One-Job-Out LTR Evaluation"),
        _execute_code_cell(
            "results = run_ablation_benchmark(resumes, jobs, labels)\n"
            "header = f\"{'Model':<28} {'P@3':>7} {'P@5':>7} {'R@5':>7} {'NDCG@5':>8} {'NDCG@10':>8} {'MAP':>7} {'MRR':>7}\"\n"
            "print(header)\n"
            "print('-' * len(header))\n"
            "for model_name, m in results['models'].items():\n"
            "    print(f\"{model_name:<28} {m['P@3']:>7.4f} {m['P@5']:>7.4f} {m['R@5']:>7.4f} {m['NDCG@5']:>8.4f} {m['NDCG@10']:>8.4f} {m['MAP']:>7.4f} {m['MRR']:>7.4f}\")\n\n"
            "print('\\nLearned LTR Weights:')\n"
            "for k, v in results['learned_weights'].items():\n"
            "    print(f'  {k:<22} {v:.4f}')\n",
            namespace,
            3,
        ),
        nbf.v4.new_markdown_cell("## 3. Explainable Case Study: Senior Data Scientist (JOB-001)"),
        _execute_code_cell(
            "job_texts = [f\"{j['title']}\\n{j['description']}\" for j in jobs]\n"
            "ranker = IntelligentResumeRanker().fit(resumes, extra_corpus_texts=job_texts)\n"
            "target_job = jobs[0]\n"
            "top_candidates = ranker.rank(target_job, mode='hybrid', top_k=5)\n\n"
            "print(f\"Top 5 Ranked Candidates for {target_job['id']}: {target_job['title']}\\n\")\n"
            "for c in top_candidates:\n"
            "    gt = labels[target_job['id']][c['resume_id']]\n"
            "    print(f\"#{c['rank']} {c['name']} ({c['match_percentage']}% | GT={gt}/3)\")\n"
            "    print(f\"   Features: {c['features']}\")\n"
            "    print(f\"   {c['explanation']}\\n\")\n",
            namespace,
            4,
        ),
    ]
    nb["cells"] = cells
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(NB_PATH))
    print(f"Built and executed notebook with live outputs -> {NB_PATH}")


if __name__ == "__main__":
    main()
