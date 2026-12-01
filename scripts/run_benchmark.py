"""CLI script to run ranking benchmark and print model ablation table."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation import run_ablation_benchmark


def main() -> None:
    data_dir = ROOT_DIR / "data"
    jobs = json.loads((data_dir / "jobs.json").read_text(encoding="utf-8"))
    resumes = json.loads((data_dir / "resumes.json").read_text(encoding="utf-8"))
    labels = json.loads((data_dir / "relevance_labels.json").read_text(encoding="utf-8"))

    results = run_ablation_benchmark(resumes, jobs, labels)
    print(f"Benchmark evaluated on {results['num_jobs']} jobs x {results['num_resumes']} resumes\n")

    header = f"{'Model':<28} {'P@3':>7} {'P@5':>7} {'R@5':>7} {'NDCG@5':>8} {'NDCG@10':>8} {'MAP':>7} {'MRR':>7}"
    print(header)
    print("-" * len(header))
    for model_name, metrics in results["models"].items():
        print(
            f"{model_name:<28} "
            f"{metrics['P@3']:>7.4f} "
            f"{metrics['P@5']:>7.4f} "
            f"{metrics['R@5']:>7.4f} "
            f"{metrics['NDCG@5']:>8.4f} "
            f"{metrics['NDCG@10']:>8.4f} "
            f"{metrics['MAP']:>7.4f} "
            f"{metrics['MRR']:>7.4f}"
        )

    print("\nLearned LTR Feature Weights:")
    for k, v in results["learned_weights"].items():
        print(f"  - {k}: {v:.4f}")


if __name__ == "__main__":
    main()
