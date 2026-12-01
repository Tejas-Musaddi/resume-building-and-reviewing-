"""Reproducible benchmark dataset and sample resume generator.

Generates:
- data/jobs.json: 8 diverse job descriptions across Data Science, ML, Engineering, and Analytics.
- data/resumes.json: 32 realistic candidate resumes with varying seniority, skills, and aliases.
- data/relevance_labels.json: Graded relevance judgments (0-3) for IR evaluation.
- data/sample_resumes/: Sample PDF and TXT resumes for upload testing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
SAMPLE_DIR = DATA_DIR / "sample_resumes"


JOBS: list[dict[str, Any]] = [
    {
        "id": "JOB-001",
        "title": "Senior Data Scientist",
        "department": "Applied AI & Analytics",
        "location": "Bengaluru / Hybrid",
        "min_experience": 4,
        "education_required": "bachelors",
        "required_skills": [
            "python", "sql", "machine learning", "scikit-learn",
            "statistics", "a/b testing", "pandas", "feature engineering",
        ],
        "preferred_skills": [
            "xgboost", "pyspark", "docker", "mlflow", "deep learning",
        ],
        "description": (
            "We are hiring a Senior Data Scientist with 4+ years of industry experience "
            "to design predictive models, experimentation frameworks, and causal inference "
            "pipelines. You will build end-to-end supervised and unsupervised machine learning "
            "solutions using Python, Pandas, Scikit-Learn, and XGBoost, run rigorous A/B tests "
            "with statistical hypothesis testing, query large analytical warehouses with SQL and "
            "PySpark, and track experiments using MLflow and Docker. Bachelor's or Master's in "
            "Computer Science, Statistics, or a quantitative field required."
        ),
    },
    {
        "id": "JOB-002",
        "title": "Machine Learning Engineer (NLP & Search)",
        "department": "Search & Recommendations",
        "location": "Remote",
        "min_experience": 3,
        "education_required": "bachelors",
        "required_skills": [
            "python", "nlp", "pytorch", "transformers",
            "information retrieval", "docker", "fastapi", "deep learning",
        ],
        "preferred_skills": [
            "huggingface", "vector databases", "kubernetes", "aws", "mlops",
        ],
        "description": (
            "Join our Search & Ranking team as a Machine Learning Engineer (3+ years experience). "
            "You will architect semantic search, ranking, and Natural Language Processing (NLP) "
            "models using PyTorch, Transformers, and HuggingFace, build vector retrieval pipelines "
            "for information retrieval, and deploy low-latency inference microservices using FastAPI, "
            "Docker, and Kubernetes on AWS. Strong software engineering and MLOps fundamentals expected."
        ),
    },
    {
        "id": "JOB-003",
        "title": "Data Analyst - Product & Growth",
        "department": "Business Intelligence",
        "location": "Mumbai / Hybrid",
        "min_experience": 2,
        "education_required": "bachelors",
        "required_skills": [
            "sql", "python", "tableau", "power bi",
            "excel", "statistics", "data visualization", "a/b testing",
        ],
        "preferred_skills": [
            "pandas", "bigquery", "dbt", "product analytics",
        ],
        "description": (
            "Looking for a Data Analyst with 2+ years of experience to partner with Product "
            "and Growth teams. Responsibilities include writing complex SQL queries in BigQuery, "
            "building executive dashboards in Tableau and Power BI, analyzing funnel metrics and "
            "A/B testing results using Excel and Python Pandas, and transforming analytical models "
            "with dbt. Strong communication and data storytelling skills required."
        ),
    },
    {
        "id": "JOB-004",
        "title": "Backend Software Engineer (Python)",
        "department": "Core Platform",
        "location": "Hyderabad / Hybrid",
        "min_experience": 3,
        "education_required": "bachelors",
        "required_skills": [
            "python", "fastapi", "postgresql", "rest api",
            "docker", "redis", "git", "unit testing",
        ],
        "preferred_skills": [
            "kubernetes", "aws", "ci/cd", "celery", "microservices",
        ],
        "description": (
            "We need a Backend Software Engineer with 3+ years of experience building scalable "
            "REST APIs and distributed microservices in Python and FastAPI. You will design "
            "relational schemas in PostgreSQL, implement caching with Redis and async task queues "
            "with Celery, maintain high unit testing coverage, and ship containerized services "
            "via Docker, Kubernetes, and CI/CD pipelines on AWS."
        ),
    },
    {
        "id": "JOB-005",
        "title": "Data Engineer (Cloud & Streaming)",
        "department": "Data Platform",
        "location": "Pune / Hybrid",
        "min_experience": 3,
        "education_required": "bachelors",
        "required_skills": [
            "python", "sql", "apache spark", "airflow",
            "etl", "aws", "kafka", "data warehousing",
        ],
        "preferred_skills": [
            "snowflake", "dbt", "terraform", "docker", "postgresql",
        ],
        "description": (
            "Seeking a Data Engineer with 3+ years of hands-on experience building reliable batch "
            "and streaming ETL pipelines. Core stack includes Python, SQL, Apache Spark (PySpark), "
            "Apache Kafka, and Apache Airflow orchestrated on AWS and Snowflake. Experience with dbt, "
            "Terraform infrastructure-as-code, Docker, and cloud data warehousing is a strong plus."
        ),
    },
    {
        "id": "JOB-006",
        "title": "Frontend React Developer",
        "department": "Web Experience",
        "location": "Remote",
        "min_experience": 2,
        "education_required": "bachelors",
        "required_skills": [
            "javascript", "typescript", "react", "html",
            "css", "rest api", "git", "unit testing",
        ],
        "preferred_skills": [
            "next.js", "tailwind css", "graphql", "ci/cd",
        ],
        "description": (
            "We are looking for a Frontend Developer with 2+ years of experience crafting "
            "accessible, responsive web applications using React, TypeScript, JavaScript, HTML, "
            "and CSS (Tailwind CSS). You will integrate REST API and GraphQL backends, optimize "
            "Next.js rendering performance, and write automated unit testing suites."
        ),
    },
    {
        "id": "JOB-007",
        "title": "Computer Vision Research Scientist",
        "department": "Perception AI",
        "location": "Bengaluru",
        "min_experience": 3,
        "education_required": "masters",
        "required_skills": [
            "python", "pytorch", "computer vision", "opencv",
            "deep learning", "tensorflow", "machine learning",
        ],
        "preferred_skills": [
            "docker", "cuda", "onnx", "mlops", "statistics",
        ],
        "description": (
            "Master's or PhD required with 3+ years of research and applied experience in "
            "Computer Vision and Deep Learning. You will train object detection, segmentation, "
            "and multimodal models using PyTorch, TensorFlow, OpenCV, and CUDA optimization, "
            "exporting models via ONNX inside reproducible Docker containers."
        ),
    },
    {
        "id": "JOB-008",
        "title": "MLOps & Cloud Platform Engineer",
        "department": "AI Infrastructure",
        "location": "Remote",
        "min_experience": 4,
        "education_required": "bachelors",
        "required_skills": [
            "kubernetes", "docker", "aws", "terraform",
            "ci/cd", "mlops", "python", "linux",
        ],
        "preferred_skills": [
            "mlflow", "prometheus", "fastapi", "apache airflow",
        ],
        "description": (
            "Seeking a Senior MLOps & Cloud Platform Engineer (4+ years experience) to manage "
            "GPU training clusters and model serving infrastructure. Must have deep expertise in "
            "Kubernetes, Docker, AWS, Terraform, Linux, CI/CD automation, Python scripting, "
            "MLflow registries, and Prometheus observability."
        ),
    },
]


RESUMES: list[dict[str, Any]] = [
    {
        "id": "RES-001",
        "name": "Aarav Mehta",
        "current_role": "Senior Data Scientist",
        "years_experience": 6,
        "education": "masters",
        "skills": ["python", "sql", "machine learning", "scikit-learn", "xgboost", "pandas", "statistics", "a/b testing", "feature engineering", "pyspark", "mlflow", "docker"],
        "text": (
            "Aarav Mehta | Senior Data Scientist | 6 years experience\n"
            "Education: M.S. in Data Science, IIT Madras\n"
            "Summary: Senior Data Scientist with 6 years of experience building churn prediction, "
            "dynamic pricing, and experimentation platforms.\n"
            "Experience:\n"
            "- Lead Data Scientist at FinPulse (2023-2026): Designed gradient boosted trees (XGBoost, "
            "Scikit-Learn) and feature engineering pipelines on PySpark; ran 40+ randomized A/B testing "
            "experiments using Bayesian and frequentist statistics; tracked models with MLflow and Docker.\n"
            "- Data Scientist at ShopGrid (2020-2023): Built customer propensity models using Python, "
            "Pandas, SQL, and Deep Learning baselines.\n"
            "Skills: Python, SQL, Machine Learning, Scikit-Learn, XGBoost, Pandas, Statistics, "
            "A/B Testing, Feature Engineering, PySpark, MLflow, Docker."
        ),
    },
    {
        "id": "RES-002",
        "name": "Priya Nair",
        "current_role": "Data Scientist (NLP & ML)",
        "years_experience": 4,
        "education": "masters",
        "skills": ["python", "machine learning", "nlp", "pytorch", "transformers", "huggingface", "information retrieval", "fastapi", "docker", "vector databases", "deep learning"],
        "text": (
            "Priya Nair | Machine Learning & NLP Engineer | 4 years experience\n"
            "Education: Master of Technology in Computer Science (AI Specialization)\n"
            "Summary: Applied ML Engineer specializing in semantic search, document ranking, and NLP.\n"
            "Experience:\n"
            "- ML Engineer at QueryCraft (2023-2026): Fine-tuned BERT and sentence transformers with "
            "PyTorch and HuggingFace for information retrieval and resume-job matching; deployed "
            "FastAPI microservices with Qdrant vector databases on AWS and Kubernetes.\n"
            "- Junior ML Scientist (2022-2023): Built text classification and NER pipelines using "
            "Deep Learning, Python, and Docker.\n"
            "Skills: Python, PyTorch, NLP, Transformers, HuggingFace, Information Retrieval, "
            "FastAPI, Docker, Kubernetes, AWS, Vector Databases, MLOps, Deep Learning."
        ),
    },
    {
        "id": "RES-003",
        "name": "Rohan Kulkarni",
        "current_role": "Applied ML Specialist",
        "years_experience": 5,
        "education": "bachelors",
        "skills": ["python", "sql", "machine learning", "scikit-learn", "pandas", "statistics", "a/b testing", "feature engineering", "tableau"],
        "text": (
            "Rohan Kulkarni | Data Scientist | 5 years experience\n"
            "Education: B.Tech in Computer Science\n"
            "Summary: 5+ years delivering statistical modeling, credit risk scoring, and experimentation.\n"
            "Experience:\n"
            "- Data Scientist at LendWise (2022-2026): Developed logistic regression and random forest "
            "models using Python, sklearn, Pandas, and SQL. Conducted hypothesis testing and A/B testing "
            "for underwriting policies and built feature engineering pipelines.\n"
            "- Business Analyst (2021-2022): Automated KPI reporting in SQL and Tableau.\n"
            "Skills: Python, SQL, ML, sklearn, Pandas, Statistics, A/B Testing, Feature Engineering, Tableau."
        ),
    },
    {
        "id": "RES-004",
        "name": "Sneha Verma",
        "current_role": "Senior Product Data Analyst",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["sql", "python", "tableau", "power bi", "excel", "statistics", "data visualization", "a/b testing", "pandas", "bigquery", "dbt", "product analytics"],
        "text": (
            "Sneha Verma | Senior Product Data Analyst | 4 years experience\n"
            "Education: B.Sc. in Statistics & Economics\n"
            "Summary: Product analytics specialist turning user telemetry into growth decisions.\n"
            "Experience:\n"
            "- Senior Data Analyst at StreamNow (2023-2026): Built dbt models over BigQuery, designed "
            "executive Tableau and Power BI dashboards, analyzed funnel conversion and A/B testing "
            "experiments using SQL, Excel, and Python Pandas.\n"
            "- Data Analyst at RetailEdge (2022-2023): Created cohort retention and data visualization reports.\n"
            "Skills: SQL, Python, Tableau, Power BI, Excel, Statistics, Data Visualization, A/B Testing, "
            "Pandas, BigQuery, dbt, Product Analytics."
        ),
    },
    {
        "id": "RES-005",
        "name": "Vikram Singh",
        "current_role": "Backend Python Developer",
        "years_experience": 5,
        "education": "bachelors",
        "skills": ["python", "fastapi", "postgresql", "rest api", "docker", "redis", "git", "unit testing", "kubernetes", "aws", "ci/cd", "celery", "microservices"],
        "text": (
            "Vikram Singh | Senior Backend Engineer | 5 years experience\n"
            "Education: B.E. in Information Technology\n"
            "Summary: Backend Python engineer focused on high-throughput distributed APIs.\n"
            "Experience:\n"
            "- Backend Engineer at CloudPay (2022-2026): Architected FastAPI microservices backed by "
            "PostgreSQL, Redis caching, and Celery background workers; maintained 92% pytest unit testing "
            "coverage; automated CI/CD deployments to AWS EKS (Kubernetes) using Docker and Git.\n"
            "- Software Developer (2021-2022): Built REST API integrations in Python and Postgres.\n"
            "Skills: Python, FastAPI, PostgreSQL, REST API, Docker, Redis, Git, Unit Testing, "
            "Kubernetes, AWS, CI/CD, Celery, Microservices."
        ),
    },
    {
        "id": "RES-006",
        "name": "Ananya Gupta",
        "current_role": "Lead Data Engineer",
        "years_experience": 5,
        "education": "bachelors",
        "skills": ["python", "sql", "apache spark", "airflow", "etl", "aws", "kafka", "data warehousing", "snowflake", "dbt", "terraform", "docker"],
        "text": (
            "Ananya Gupta | Data Engineer | 5 years experience\n"
            "Education: B.Tech in Computer Engineering\n"
            "Summary: Cloud Data Engineer building petabyte-scale batch and streaming pipelines.\n"
            "Experience:\n"
            "- Data Engineer at OmniData (2022-2026): Built real-time Kafka ingestion and Apache Spark "
            "(PySpark) ETL workflows orchestrated with Apache Airflow on AWS and Snowflake data warehousing; "
            "provisioned infra with Terraform, dbt, and Docker.\n"
            "- Associate Data Engineer (2021-2022): Migrated legacy SQL warehouses to cloud pipelines.\n"
            "Skills: Python, SQL, PySpark, Apache Spark, Airflow, ETL, AWS, Kafka, Data Warehousing, "
            "Snowflake, dbt, Terraform, Docker."
        ),
    },
    {
        "id": "RES-007",
        "name": "Kabir Joshi",
        "current_role": "Frontend Engineer",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["javascript", "typescript", "react", "html", "css", "rest api", "git", "unit testing", "next.js", "tailwind css", "graphql"],
        "text": (
            "Kabir Joshi | Frontend React Developer | 4 years experience\n"
            "Education: B.Tech in Software Engineering\n"
            "Summary: Frontend engineer building responsive SaaS applications with React and TypeScript.\n"
            "Experience:\n"
            "- Frontend Engineer at DesignFlow (2023-2026): Led migration to Next.js, TypeScript, React, "
            "and Tailwind CSS; integrated REST API and GraphQL endpoints; enforced Jest unit testing and Git CI/CD.\n"
            "- UI Developer (2022-2023): Crafted semantic HTML5 and CSS3 component libraries in JS.\n"
            "Skills: JavaScript, TypeScript, React, HTML, CSS, REST API, Git, Unit Testing, Next.js, "
            "Tailwind CSS, GraphQL."
        ),
    },
    {
        "id": "RES-008",
        "name": "Dr. Meera Krishnan",
        "current_role": "Computer Vision Scientist",
        "years_experience": 5,
        "education": "phd",
        "skills": ["python", "pytorch", "computer vision", "opencv", "deep learning", "tensorflow", "machine learning", "docker", "cuda", "onnx", "statistics"],
        "text": (
            "Dr. Meera Krishnan | Computer Vision Research Scientist | 5 years experience\n"
            "Education: Ph.D. in Computer Vision & Deep Learning\n"
            "Summary: Research scientist building real-time perception and visual inspection models.\n"
            "Experience:\n"
            "- Research Scientist at VisionLab (2022-2026): Developed object detection, semantic "
            "segmentation, and optical inspection networks using PyTorch, TensorFlow, OpenCV, and CUDA; "
            "optimized inference via ONNX Runtime in Docker containers.\n"
            "Skills: Python, PyTorch, Computer Vision, OpenCV, Deep Learning, TensorFlow, ML, "
            "Docker, CUDA, ONNX, Statistics."
        ),
    },
    {
        "id": "RES-009",
        "name": "Arjun Deshmukh",
        "current_role": "Senior MLOps Engineer",
        "years_experience": 6,
        "education": "masters",
        "skills": ["kubernetes", "docker", "aws", "terraform", "ci/cd", "mlops", "python", "linux", "mlflow", "prometheus", "fastapi", "airflow"],
        "text": (
            "Arjun Deshmukh | Senior MLOps & Cloud Platform Engineer | 6 years experience\n"
            "Education: M.S. in Cloud Computing\n"
            "Summary: Infrastructure and MLOps specialist automating ML training and production serving.\n"
            "Experience:\n"
            "- Staff MLOps Engineer at ScaleAI Ops (2022-2026): Managed multi-region Kubernetes (EKS) "
            "GPU clusters on AWS using Terraform, Docker, Linux, and GitHub Actions CI/CD; built "
            "MLflow model registries, Prometheus monitoring, FastAPI gateways, and Airflow pipelines.\n"
            "Skills: k8s, Kubernetes, Docker, AWS, Terraform, CI/CD, MLOps, Python, Linux, MLflow, "
            "Prometheus, FastAPI, Airflow."
        ),
    },
    {
        "id": "RES-010",
        "name": "Divya Sharma",
        "current_role": "Junior Data Scientist",
        "years_experience": 1,
        "education": "bachelors",
        "skills": ["python", "sql", "machine learning", "scikit-learn", "pandas", "statistics"],
        "text": (
            "Divya Sharma | Junior Data Scientist | 1 year experience\n"
            "Education: B.Sc. in Mathematics & Computing\n"
            "Summary: Early-career data scientist passionate about predictive modeling and analytics.\n"
            "Experience:\n"
            "- Associate Data Scientist at InsightHub (2025-2026): Built regression and classification "
            "baselines using Python, Pandas, Scikit-Learn, and SQL. Assisted with descriptive statistics.\n"
            "Skills: Python, SQL, Machine Learning, Scikit-Learn, Pandas, Statistics."
        ),
    },
    {
        "id": "RES-011",
        "name": "Siddharth Rao",
        "current_role": "NLP & Search Engineer",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["python", "nlp", "pytorch", "transformers", "information retrieval", "docker", "fastapi", "deep learning", "huggingface", "elasticsearch"],
        "text": (
            "Siddharth Rao | Search & NLP Engineer | 4 years experience\n"
            "Education: B.Tech in Computer Science\n"
            "Summary: 4 years building BM25 + neural hybrid search and ranking systems.\n"
            "Experience:\n"
            "- Search ML Engineer at DocuFind (2022-2026): Built hybrid lexical-semantic retrieval "
            "combining BM25 with PyTorch and HuggingFace Transformers; served ranking APIs using FastAPI "
            "and Docker containers.\n"
            "Skills: Python, NLP, PyTorch, Transformers, Information Retrieval, Docker, FastAPI, "
            "Deep Learning, HuggingFace."
        ),
    },
    {
        "id": "RES-012",
        "name": "Neha Kapoor",
        "current_role": "BI & Analytics Engineer",
        "years_experience": 3,
        "education": "masters",
        "skills": ["sql", "tableau", "power bi", "excel", "data visualization", "dbt", "bigquery", "python"],
        "text": (
            "Neha Kapoor | Business Intelligence Analyst | 3 years experience\n"
            "Education: MBA in Business Analytics\n"
            "Summary: BI analyst experienced in executive reporting, SQL modeling, and dashboarding.\n"
            "Experience:\n"
            "- BI Analyst at FinServe (2023-2026): Created financial dashboards in Tableau, Power BI, "
            "and Excel; authored dbt transformations in BigQuery and automated data checks in Python.\n"
            "Skills: SQL, Tableau, Power BI, Excel, Data Visualization, dbt, BigQuery, Python."
        ),
    },
    {
        "id": "RES-013",
        "name": "Karan Malhotra",
        "current_role": "Full-Stack Engineer (Python + React)",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["python", "fastapi", "postgresql", "rest api", "docker", "git", "javascript", "typescript", "react", "html", "css", "unit testing"],
        "text": (
            "Karan Malhotra | Full-Stack Software Engineer | 4 years experience\n"
            "Education: B.E. in Computer Science\n"
            "Summary: Full-stack engineer shipping production React/TypeScript frontends and FastAPI backends.\n"
            "Experience:\n"
            "- Software Engineer at SaaSify (2022-2026): Built REST APIs with Python, FastAPI, and "
            "PostgreSQL; developed SPA interfaces in React, TypeScript, HTML, and CSS; containerized "
            "with Docker and maintained unit testing with pytest and Jest.\n"
            "Skills: Python, FastAPI, PostgreSQL, REST API, Docker, Git, JavaScript, TypeScript, "
            "React, HTML, CSS, Unit Testing."
        ),
    },
    {
        "id": "RES-014",
        "name": "Ishita Banerjee",
        "current_role": "Analytics & Data Science Manager",
        "years_experience": 7,
        "education": "masters",
        "skills": ["python", "sql", "machine learning", "statistics", "a/b testing", "pandas", "scikit-learn", "xgboost", "tableau", "feature engineering"],
        "text": (
            "Ishita Banerjee | Lead Data Scientist | 7 years experience\n"
            "Education: M.Stat, Indian Statistical Institute\n"
            "Summary: Quantitative leader with 7 years in experimentation, forecasting, and ML modeling.\n"
            "Experience:\n"
            "- Lead Data Scientist at CartMax (2021-2026): Owned demand forecasting and personalization "
            "models (XGBoost, Scikit-Learn, Pandas, Feature Engineering) and A/B testing governance.\n"
            "- Data Analyst (2019-2021): Built SQL and Tableau analytics suites.\n"
            "Skills: Python, SQL, Machine Learning, Statistics, A/B Testing, Pandas, Scikit-Learn, "
            "XGBoost, Tableau, Feature Engineering."
        ),
    },
    {
        "id": "RES-015",
        "name": "Aditya Menon",
        "current_role": "Big Data & ETL Engineer",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["python", "sql", "apache spark", "airflow", "etl", "aws", "kafka", "data warehousing", "postgresql", "docker"],
        "text": (
            "Aditya Menon | Senior Data Engineer | 4 years experience\n"
            "Education: B.Tech in Electronics & Communication\n"
            "Summary: Data engineer specializing in Spark distributed processing and streaming ingestion.\n"
            "Experience:\n"
            "- Data Engineer at LogStream (2022-2026): Operated Kafka event buses, PySpark / Apache Spark "
            "ETL pipelines, and Apache Airflow DAGs writing to AWS Redshift and PostgreSQL data warehousing.\n"
            "Skills: Python, SQL, Apache Spark, Airflow, ETL, AWS, Kafka, Data Warehousing, PostgreSQL, Docker."
        ),
    },
    {
        "id": "RES-016",
        "name": "Tanvi Kulkarni",
        "current_role": "Deep Learning Engineer (CV & NLP)",
        "years_experience": 3,
        "education": "masters",
        "skills": ["python", "pytorch", "tensorflow", "deep learning", "computer vision", "opencv", "nlp", "machine learning", "docker"],
        "text": (
            "Tanvi Kulkarni | Deep Learning Engineer | 3 years experience\n"
            "Education: M.S. in Artificial Intelligence\n"
            "Summary: Multimodal deep learning engineer working across vision and text architectures.\n"
            "Experience:\n"
            "- Deep Learning Engineer at MedScan AI (2023-2026): Built diagnostic imaging CNNs and vision "
            "transformers using PyTorch, TensorFlow, and OpenCV; packaged inference services with Docker.\n"
            "Skills: Python, PyTorch, TensorFlow, Deep Learning, Computer Vision, OpenCV, NLP, ML, Docker."
        ),
    },
    {
        "id": "RES-017",
        "name": "Rahul Chatterjee",
        "current_role": "Cloud DevOps Engineer",
        "years_experience": 5,
        "education": "bachelors",
        "skills": ["kubernetes", "docker", "aws", "terraform", "ci/cd", "linux", "python", "prometheus", "git"],
        "text": (
            "Rahul Chatterjee | DevOps & Site Reliability Engineer | 5 years experience\n"
            "Education: B.E. in Computer Science\n"
            "Summary: Cloud platform engineer managing Kubernetes clusters, IaC, and observability.\n"
            "Experience:\n"
            "- SRE at NetScale (2021-2026): Automated AWS infrastructure with Terraform, ran production "
            "Kubernetes and Docker workloads on Linux, built CI/CD pipelines, Python tooling, and Prometheus alerts.\n"
            "Skills: Kubernetes, Docker, AWS, Terraform, CI/CD, Linux, Python, Prometheus, Git."
        ),
    },
    {
        "id": "RES-018",
        "name": "Pooja Iyer",
        "current_role": "Junior Frontend Developer",
        "years_experience": 2,
        "education": "bachelors",
        "skills": ["javascript", "react", "html", "css", "git", "tailwind css", "rest api"],
        "text": (
            "Pooja Iyer | Frontend Developer | 2 years experience\n"
            "Education: B.Sc. in Computer Science\n"
            "Summary: UI developer building clean React interfaces and consuming REST APIs.\n"
            "Experience:\n"
            "- Frontend Developer at PixelWeb (2024-2026): Built component libraries in React, JavaScript, "
            "HTML, CSS, and Tailwind CSS, collaborating via Git.\n"
            "Skills: JavaScript, React, HTML, CSS, Git, Tailwind CSS, REST API."
        ),
    },
    {
        "id": "RES-019",
        "name": "Nikhil Jain",
        "current_role": "Platform & Backend Engineer",
        "years_experience": 3,
        "education": "bachelors",
        "skills": ["python", "fastapi", "postgresql", "rest api", "docker", "redis", "git", "unit testing", "linux"],
        "text": (
            "Nikhil Jain | Backend Python Engineer | 3 years experience\n"
            "Education: B.Tech in Information Technology\n"
            "Summary: Python backend developer experienced in FastAPI, PostgreSQL, and Redis.\n"
            "Experience:\n"
            "- Software Engineer at PayCore (2023-2026): Built REST API endpoints in FastAPI, tuned "
            "PostgreSQL queries, added Redis rate limiting, and wrote automated unit testing suites.\n"
            "Skills: Python, FastAPI, PostgreSQL, REST API, Docker, Redis, Git, Unit Testing, Linux."
        ),
    },
    {
        "id": "RES-020",
        "name": "Shruti Desai",
        "current_role": "Quantitative Marketing Analyst",
        "years_experience": 3,
        "education": "bachelors",
        "skills": ["sql", "excel", "tableau", "statistics", "a/b testing", "data visualization", "product analytics", "python"],
        "text": (
            "Shruti Desai | Growth & Marketing Analyst | 3 years experience\n"
            "Education: B.A. in Economics & Statistics\n"
            "Summary: Growth analyst specializing in campaign attribution, A/B testing, and SQL analytics.\n"
            "Experience:\n"
            "- Growth Analyst at AdPulse (2023-2026): Measured lift via A/B testing and statistics, "
            "built Tableau dashboards, Excel financial models, and SQL cohort queries.\n"
            "Skills: SQL, Excel, Tableau, Statistics, A/B Testing, Data Visualization, Product Analytics, Python."
        ),
    },
    {
        "id": "RES-021",
        "name": "Manish Tiwari",
        "current_role": "ML Research Intern / Graduate",
        "years_experience": 1,
        "education": "masters",
        "skills": ["python", "pytorch", "computer vision", "opencv", "deep learning", "nlp", "huggingface"],
        "text": (
            "Manish Tiwari | AI Graduate & Research Assistant | 1 year experience\n"
            "Education: M.Tech in Artificial Intelligence\n"
            "Summary: Graduate researcher focused on PyTorch vision and NLP transformers.\n"
            "Experience:\n"
            "- Research Assistant (2025-2026): Implemented image segmentation in PyTorch and OpenCV, "
            "and experimented with HuggingFace NLP models.\n"
            "Skills: Python, PyTorch, Computer Vision, OpenCV, Deep Learning, NLP, HuggingFace."
        ),
    },
    {
        "id": "RES-022",
        "name": "Saurabh Saxena",
        "current_role": "Senior Java Backend Architect",
        "years_experience": 7,
        "education": "bachelors",
        "skills": ["java", "spring boot", "microservices", "postgresql", "kafka", "docker", "kubernetes", "aws", "rest api"],
        "text": (
            "Saurabh Saxena | Senior Java Engineer | 7 years experience\n"
            "Education: B.Tech in Computer Science\n"
            "Summary: Enterprise Java and Spring Boot architect building distributed banking backends.\n"
            "Experience:\n"
            "- Staff Engineer at BankTech (2019-2026): Designed Java Spring Boot microservices, Kafka "
            "event pipelines, PostgreSQL databases, and Kubernetes deployments on AWS.\n"
            "Skills: Java, Spring Boot, Microservices, PostgreSQL, Kafka, Docker, Kubernetes, AWS, REST API."
        ),
    },
    {
        "id": "RES-023",
        "name": "Riya Sen",
        "current_role": "AI Product Manager",
        "years_experience": 5,
        "education": "masters",
        "skills": ["product analytics", "sql", "a/b testing", "agile", "roadmap", "tableau", "data visualization"],
        "text": (
            "Riya Sen | Technical Product Manager | 5 years experience\n"
            "Education: MBA, IIM Bangalore\n"
            "Summary: Product Manager leading B2B analytics and AI search product roadmaps.\n"
            "Experience:\n"
            "- Senior PM at CloudSuite (2022-2026): Defined KPI frameworks, partnered with DS teams on "
            "A/B testing and product analytics, queried SQL metrics, and presented Tableau insights.\n"
            "Skills: Product Analytics, SQL, A/B Testing, Agile, Roadmap, Tableau, Data Visualization."
        ),
    },
    {
        "id": "RES-024",
        "name": "Harsh Vardhan",
        "current_role": "Data Science & Engineering Hybrid",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["python", "sql", "pyspark", "apache spark", "machine learning", "scikit-learn", "airflow", "etl", "aws", "pandas", "docker"],
        "text": (
            "Harsh Vardhan | ML Data Engineer | 4 years experience\n"
            "Education: B.Tech in Data Science & Engineering\n"
            "Summary: Bridges data engineering and machine learning productionization.\n"
            "Experience:\n"
            "- ML Data Engineer at FleetIQ (2022-2026): Built PySpark ETL pipelines orchestrated via "
            "Airflow on AWS, engineered ML features in Pandas, and trained Scikit-Learn models in Docker.\n"
            "Skills: Python, SQL, PySpark, Apache Spark, Machine Learning, Scikit-Learn, Airflow, ETL, "
            "AWS, Pandas, Docker."
        ),
    },
    {
        "id": "RES-025",
        "name": "Kriti Agarwal",
        "current_role": "Senior UI/UX & React Engineer",
        "years_experience": 5,
        "education": "bachelors",
        "skills": ["javascript", "typescript", "react", "next.js", "html", "css", "tailwind css", "graphql", "unit testing", "git", "ci/cd"],
        "text": (
            "Kriti Agarwal | Senior Frontend Architect | 5 years experience\n"
            "Education: B.Des & B.Tech Minor in CS\n"
            "Summary: Senior frontend engineer building design systems and high-speed React apps.\n"
            "Experience:\n"
            "- Lead Frontend Engineer at StudioApp (2021-2026): Architected TypeScript, React, and Next.js "
            "platforms with Tailwind CSS, GraphQL clients, unit testing, and Git CI/CD pipelines.\n"
            "Skills: JavaScript, TypeScript, React, Next.js, HTML, CSS, Tailwind CSS, GraphQL, "
            "Unit Testing, Git, CI/CD."
        ),
    },
    {
        "id": "RES-026",
        "name": "Deepak Mishra",
        "current_role": "Robotics & Computer Vision Engineer",
        "years_experience": 4,
        "education": "masters",
        "skills": ["python", "c++", "opencv", "pytorch", "computer vision", "deep learning", "cuda", "onnx", "linux", "docker"],
        "text": (
            "Deepak Mishra | Computer Vision & Perception Engineer | 4 years experience\n"
            "Education: M.S. in Robotics\n"
            "Summary: Perception engineer deploying real-time vision models on edge GPUs.\n"
            "Experience:\n"
            "- Perception Engineer at AutoDrive (2022-2026): Trained PyTorch object detectors, wrote "
            "OpenCV & CUDA image preprocessors, and exported TensorRT/ONNX pipelines in Docker on Linux.\n"
            "Skills: Python, C++, OpenCV, PyTorch, Computer Vision, Deep Learning, CUDA, ONNX, Linux, Docker."
        ),
    },
    {
        "id": "RES-027",
        "name": "Aishwarya Pillai",
        "current_role": "NLP Data Scientist",
        "years_experience": 3,
        "education": "masters",
        "skills": ["python", "nlp", "transformers", "huggingface", "pytorch", "scikit-learn", "pandas", "sql", "machine learning", "statistics", "information retrieval"],
        "text": (
            "Aishwarya Pillai | NLP Data Scientist | 3 years experience\n"
            "Education: M.S. in Computational Linguistics\n"
            "Summary: NLP data scientist working on document similarity, topic modeling, and retrieval.\n"
            "Experience:\n"
            "- NLP Scientist at LegalTech (2023-2026): Built semantic document matching using PyTorch, "
            "Transformers, HuggingFace, and Scikit-Learn TF-IDF; evaluated retrieval ranking using "
            "Precision@K and NDCG in Python and SQL.\n"
            "Skills: Python, NLP, Transformers, HuggingFace, PyTorch, Scikit-Learn, Pandas, SQL, "
            "Machine Learning, Statistics, Information Retrieval."
        ),
    },
    {
        "id": "RES-028",
        "name": "Gaurav Bhatt",
        "current_role": "Database Administrator",
        "years_experience": 6,
        "education": "bachelors",
        "skills": ["sql", "postgresql", "linux", "aws", "data warehousing", "etl", "bash"],
        "text": (
            "Gaurav Bhatt | Senior Database Administrator | 6 years experience\n"
            "Education: B.E. in Computer Applications\n"
            "Summary: DBA focused on PostgreSQL performance tuning, replication, and cloud migrations.\n"
            "Experience:\n"
            "- Senior DBA at CoreBank (2020-2026): Managed high-availability PostgreSQL clusters on "
            "Linux and AWS, tuned SQL query plans, and supported nightly ETL data warehousing jobs.\n"
            "Skills: SQL, PostgreSQL, Linux, AWS, Data Warehousing, ETL, Bash."
        ),
    },
    {
        "id": "RES-029",
        "name": "Swati Kulkarni",
        "current_role": "Statistician & Clinical Data Scientist",
        "years_experience": 5,
        "education": "phd",
        "skills": ["python", "r", "statistics", "a/b testing", "machine learning", "scikit-learn", "pandas", "sql", "feature engineering", "xgboost"],
        "text": (
            "Swati Kulkarni | Senior Biostatistician & Data Scientist | 5 years experience\n"
            "Education: Ph.D. in Applied Statistics\n"
            "Summary: Statistician applying causal inference, experimental design, and predictive modeling.\n"
            "Experience:\n"
            "- Senior Data Scientist at BioMetrics (2021-2026): Designed randomized controlled trials and "
            "A/B testing frameworks; built survival and classification models in Python (Pandas, "
            "Scikit-Learn, XGBoost) and SQL with rigorous feature engineering.\n"
            "Skills: Python, R, Statistics, A/B Testing, Machine Learning, Scikit-Learn, Pandas, SQL, "
            "Feature Engineering, XGBoost."
        ),
    },
    {
        "id": "RES-030",
        "name": "Varun Chopra",
        "current_role": "Cloud Security & Linux Admin",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["linux", "aws", "terraform", "docker", "ci/cd", "networking", "python"],
        "text": (
            "Varun Chopra | Cloud Infrastructure & Security Engineer | 4 years experience\n"
            "Education: B.Tech in Information Security\n"
            "Summary: Infrastructure engineer automating IAM, VPC security, and Linux hardening.\n"
            "Experience:\n"
            "- Cloud Engineer at SecOps (2022-2026): Managed AWS accounts with Terraform, automated "
            "Linux server patching in Python, and secured Docker CI/CD runners.\n"
            "Skills: Linux, AWS, Terraform, Docker, CI/CD, Networking, Python."
        ),
    },
    {
        "id": "RES-031",
        "name": "Meenakshi Sundaram",
        "current_role": "ML Platform & Backend Engineer",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["python", "fastapi", "docker", "kubernetes", "aws", "mlops", "mlflow", "postgresql", "redis", "ci/cd", "terraform"],
        "text": (
            "Meenakshi Sundaram | MLOps & Backend Platform Engineer | 4 years experience\n"
            "Education: B.Tech in Computer Science\n"
            "Summary: Builds production ML serving APIs and Kubernetes platform tooling.\n"
            "Experience:\n"
            "- Platform Engineer at ModelHost (2022-2026): Built FastAPI model gateways backed by "
            "PostgreSQL and Redis; deployed MLflow and GPU workers on AWS Kubernetes via Terraform, "
            "Docker, and CI/CD.\n"
            "Skills: Python, FastAPI, Docker, Kubernetes, AWS, MLOps, MLflow, PostgreSQL, Redis, "
            "CI/CD, Terraform."
        ),
    },
    {
        "id": "RES-032",
        "name": "Tarun Malhotra",
        "current_role": "Digital Marketing & Content Specialist",
        "years_experience": 4,
        "education": "bachelors",
        "skills": ["seo", "copywriting", "excel", "google analytics", "social media"],
        "text": (
            "Tarun Malhotra | Digital Marketing Specialist | 4 years experience\n"
            "Education: B.Com in Marketing\n"
            "Summary: Content strategist driving organic SEO growth and paid acquisition campaigns.\n"
            "Experience:\n"
            "- Marketing Lead at BrandBoost (2022-2026): Managed SEO audits, Google Analytics funnels, "
            "copywriting, and campaign reporting in Excel.\n"
            "Skills: SEO, Copywriting, Excel, Google Analytics, Social Media."
        ),
    },
]


def compute_graded_relevance(job: dict[str, Any], resume: dict[str, Any]) -> int:
    """Compute principled ground-truth graded relevance (0-3) based on domain fit,
    required/preferred skill coverage, seniority, and education alignment."""
    req = set(job["required_skills"])
    pref = set(job["preferred_skills"])
    cand = set(resume["skills"])

    req_cov = len(req & cand) / max(len(req), 1)
    pref_cov = len(pref & cand) / max(len(pref), 1)
    exp_ok = resume["years_experience"] >= job["min_experience"]

    edu_rank = {"bachelors": 1, "masters": 2, "phd": 3}
    edu_ok = edu_rank.get(resume["education"], 1) >= edu_rank.get(job["education_required"], 1)

    if req_cov >= 0.75 and exp_ok and edu_ok:
        return 3
    if req_cov >= 0.50 and (exp_ok or pref_cov >= 0.40):
        return 2
    if req_cov >= 0.30 or (req_cov >= 0.25 and pref_cov >= 0.25):
        return 1
    return 0


def write_sample_pdf(path: Path, title: str, lines: list[str]) -> None:
    """Create a clean text-extractable PDF resume using ReportLab."""
    c = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter
    y = height - 60
    c.setFont("Helvetica-Bold", 14)
    c.drawString(54, y, title)
    y -= 26
    c.setFont("Helvetica", 10.5)
    for line in lines:
        if y < 60:
            c.showPage()
            c.setFont("Helvetica", 10.5)
            y = height - 60
        c.drawString(54, y, line)
        y -= 16
    c.save()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    (DATA_DIR / "jobs.json").write_text(json.dumps(JOBS, indent=2), encoding="utf-8")
    (DATA_DIR / "resumes.json").write_text(json.dumps(RESUMES, indent=2), encoding="utf-8")

    labels: dict[str, dict[str, int]] = {}
    for job in JOBS:
        labels[job["id"]] = {}
        for resume in RESUMES:
            labels[job["id"]][resume["id"]] = compute_graded_relevance(job, resume)

    (DATA_DIR / "relevance_labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    # Sample TXT & PDF resumes for upload testing
    sample_txt = RESUMES[0]["text"]
    (SAMPLE_DIR / "aarav_mehta_senior_ds.txt").write_text(sample_txt, encoding="utf-8")

    write_sample_pdf(
        SAMPLE_DIR / "priya_nair_nlp_ml.pdf",
        "Priya Nair - Machine Learning & NLP Engineer",
        RESUMES[1]["text"].splitlines(),
    )
    write_sample_pdf(
        SAMPLE_DIR / "vikram_singh_backend.pdf",
        "Vikram Singh - Senior Backend Python Engineer",
        RESUMES[4]["text"].splitlines(),
    )

    print(f"Generated {len(JOBS)} jobs, {len(RESUMES)} resumes, and sample files in {DATA_DIR}")


if __name__ == "__main__":
    main()
