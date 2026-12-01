# Project Proposal & Technical Report: Intelligent Job Matching and Resume Ranking System

## 1. Abstract

Recruiting teams process large volumes of unstructured resumes where exact keyword matching fails due to vocabulary mismatch (e.g., `ml` vs. `machine learning`, `k8s` vs. `kubernetes`, `sklearn` vs. `scikit-learn`) and lacks awareness of seniority, education, and skill hierarchy. This project presents an **Intelligent Job Matching and Resume Ranking System** combining **Natural Language Processing (NLP)**, a **canonical Skill Ontology with semantic neighbor partial credit**, **Okapi BM25**, **Latent Semantic Analysis (LSA via Truncated SVD)**, and a **constrained Learning-to-Rank (LTR)** scoring layer. Evaluated across 8 technical job roles and 32 diverse candidate resumes with graded relevance judgments (`0–3`), the **Hybrid Multi-Signal Ranker** achieves **P@3 = 1.0000**, **P@5 = 0.8750**, **NDCG@5 = 0.9937**, **MAP = 0.9852**, and **MRR = 1.0000**, outperforming all single-signal baselines while providing transparent, human-readable skill-gap explanations.

---

## 2. Problem Statement & Objectives

### Problem
Traditional Applicant Tracking Systems (ATS) rely on rigid Boolean keyword filters, causing:
1. **Vocabulary Mismatch**: Qualified candidates using abbreviations or related tools are penalized.
2. **Lack of Graded Relevance**: Binary filtering cannot distinguish an ideal match from a borderline candidate.
3. **Zero Explainability**: Recruiters receive opaque scores without understanding matched vs. missing competencies.

### Objectives
- Parse multi-format resumes (`.txt`, `.md`, `.docx`, `.pdf`) into structured profiles (skills, years of experience, education level).
- Normalize technical and domain skills via an alias-aware ontology and soft semantic neighbor graph.
- Combine lexical (**TF-IDF**, **Okapi BM25**), latent semantic (**LSA SVD**), and structured fit (**Skill**, **Experience**, **Education**) signals into a calibrated ranking score.
- Benchmark models rigorously using Information Retrieval metrics (**Precision@K**, **Recall@K**, **NDCG@K**, **MAP**, **MRR**) and Leave-One-Job-Out Cross-Validation.
- Deliver an interactive **FastAPI + Web Dashboard** for real-time ranking, weight tuning, and evaluation.

---

## 3. System Architecture & Mathematical Formulation

```text
Resume (.pdf/.docx/.txt) & Job Description
        │
        ▼
[Document Parser & NLP Preprocessor]
  ├─ Tokenization, stopword removal, suffix normalization, unigrams + bigrams
  ├─ Regex & span extraction: Years of experience, Education level
  └─ Canonical Skill Ontology + Synonym Normalization (e.g. k8s -> kubernetes)
        │
        ├──► Skill Alignment Score (exact + related-skill partial credit)
        ├──► LSA Semantic Similarity (unit-normalized SVD cosine over TF-IDF)
        ├──► Okapi BM25 Lexical Relevance (query-normalized [0, 1])
        ├──► Experience Fit Score (asymmetric seniority curve)
        └──► Education Compatibility Score (ordinal alignment)
        │
        ▼
[Hybrid Multi-Signal Ranker / SLSQP Learned LTR]
        │
        ▼
Ranked Candidate Leaderboard + Feature Attribution + Skill-Gap Explanation
```

### Hybrid Scoring Function
For a job $q$ and candidate resume $d$, the composite score $S(q, d) \in [0, 1]$ is:

$$S(q, d) = w_1 s_{\text{skill}}(q, d) + w_2 s_{\text{LSA}}(q, d) + w_3 s_{\text{BM25}}(q, d) + w_4 s_{\text{exp}}(q, d) + w_5 s_{\text{edu}}(q, d)$$

subject to $w_i \ge 0$ and $\sum_{i=1}^{5} w_i = 1$.

---

## 4. Benchmark Evaluation Results

Evaluated on **8 Job Descriptions × 32 Resumes** (256 graded relevance pairs, scale `0–3`, binary relevance threshold `>= 2`):

| Model | P@3 | P@5 | R@5 | NDCG@5 | NDCG@10 | MAP | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF Cosine (Baseline) | 1.0000 | 0.8250 | 0.8281 | 0.9766 | 0.9671 | 0.9503 | 1.0000 |
| Okapi BM25 (Lexical) | 1.0000 | 0.8250 | 0.8281 | 0.9758 | 0.9634 | 0.9469 | 1.0000 |
| LSA SVD (Semantic) | 1.0000 | 0.7750 | 0.7656 | 0.9182 | 0.8927 | 0.8677 | 1.0000 |
| Skill Ontology Only | 1.0000 | 0.8500 | 0.8490 | 0.9879 | 0.9941 | 0.9678 | 1.0000 |
| **Hybrid Multi-Signal (Ours)** | **1.0000** | **0.8750** | **0.8698** | **0.9937** | 0.9938 | **0.9852** | **1.0000** |
| Learned LTR (LOO-CV) | 1.0000 | 0.8500 | 0.8490 | 0.9879 | **0.9940** | 0.9675 | 1.0000 |

### Key Findings
- Incorporating synonym normalization and semantic skill neighbors (`Skill Ontology`) improves `MAP` from `0.9503` (TF-IDF) to `0.9678`.
- Combining all five complementary signals (`Hybrid Multi-Signal`) achieves the strongest ranking quality across `P@5` (`0.8750`), `NDCG@5` (`0.9937`), and `MAP` (`0.9852`).
