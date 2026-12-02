"""NLP preprocessing, entity extraction, and section parsing for resumes & JDs."""

from __future__ import annotations

from datetime import datetime
import re
from dataclasses import dataclass

from src.skill_taxonomy import extract_skills_from_text, normalize_skills


STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "you", "your", "we", "our", "they", "their", "this", "these",
        "those", "into", "over", "using", "used", "use", "build", "built", "work",
        "working", "strong", "plus", "required", "preferred", "experience", "years",
        "year", "team", "teams", "role", "looking", "seeking", "join",
    }
)

EDUCATION_LEVELS: dict[str, int] = {
    "high_school": 0,
    "bachelors": 1,
    "masters": 2,
    "phd": 3,
}

EDUCATION_PATTERNS: list[tuple[str, str]] = [
    ("phd", r"\b(ph\.?\s*d\.?|doctorate|doctoral)\b"),
    ("masters", r"\b(m\.?\s*s\.?|m\.?\s*tech|m\.?\s*stat|mba|master'?s|masters)\b"),
    ("bachelors", r"\b(b\.?\s*tech|b\.?\s*e\.?|b\.?\s*sc|b\.?\s*s\.?|b\.?\s*a\.?|b\.?\s*com|b\.?\s*des|bachelor'?s|bachelors)\b"),
    ("high_school", r"\b(high\s*school|secondary\s*school|diploma|ged|12th)\b"),
]


@dataclass
class ParsedProfile:
    """Structured representation extracted from raw resume or job text."""

    raw_text: str
    normalized_text: str
    tokens: list[str]
    ngrams: list[str]
    skills: list[str]
    years_experience: float
    education_level: str
    sections: dict[str, str]


def clean_text(text: str) -> str:
    """Lowercase and normalize punctuation while keeping technical tokens intact."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.lower()
    text = re.sub(r"[^a-z0-9\+\#\.\-/&\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def simple_lemmatize(token: str) -> str:
    """Lightweight deterministic suffix normalization avoiding external NLTK downloads."""
    if len(token) <= 4:
        return token
    for suffix, repl in (
        ("ization", "ize"),
        ("ational", "ate"),
        ("fulness", "ful"),
        ("iveness", "ive"),
        ("ements", "e"),
        ("ment", ""),
        ("ings", ""),
        ("ing", ""),
        ("ies", "y"),
        ("ied", "y"),
        ("ers", "er"),
        ("ed", ""),
        ("es", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + repl
    if token.endswith("s") and not token.endswith("ss") and len(token) > 4:
        return token[:-1]
    return token


def tokenize(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> list[str]:
    """Tokenize text into unigrams."""
    cleaned = clean_text(text)
    raw_tokens = re.findall(r"[a-z0-9][a-z0-9\+\#\.\-/]*", cleaned)
    tokens: list[str] = []
    for tok in raw_tokens:
        tok = tok.strip(".-/")
        if not tok or (remove_stopwords and tok in STOPWORDS):
            continue
        if lemmatize:
            tok = simple_lemmatize(tok)
        if len(tok) >= 2 or tok in {"r", "c"}:
            tokens.append(tok)
    return tokens


def generate_ngrams(tokens: list[str], ngram_range: tuple[int, int] = (1, 2)) -> list[str]:
    """Generate unigrams and bigrams from a token list."""
    min_n, max_n = ngram_range
    grams: list[str] = []
    n_tok = len(tokens)
    for n in range(min_n, max_n + 1):
        for i in range(0, n_tok - n + 1):
            grams.append(" ".join(tokens[i : i + n]))
    return grams


def extract_years_experience(text: str) -> float:
    """Extract years of experience from explicit mentions or date ranges."""
    lowered = text.lower()
    explicit = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:industry\s+|hands-on\s+|applied\s+)?(?:experience)?", lowered)
    if explicit:
        vals = [float(v) for v in explicit if float(v) <= 45]
        if vals:
            return max(vals)

    # Fallback: estimate span from YYYY-YYYY ranges
    ranges = re.findall(r"((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2}|present|current)", lowered)
    if ranges:
        current_year = datetime.now().year
        starts = [int(s) for s, _ in ranges]
        ends = [current_year if e in {"present", "current"} else int(e) for _, e in ranges]
        return float(max(0, max(ends) - min(starts)))
    return 0.0


def extract_education_level(text: str) -> str:
    """Detect highest mentioned education level."""
    lowered = text.lower()
    for level, pattern in EDUCATION_PATTERNS:
        if re.search(pattern, lowered):
            return level
    return "bachelors"


SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "profile", "objective", "about", "professional summary"),
    "education": ("education", "academic background", "academics", "qualifications"),
    "experience": ("experience", "work experience", "professional experience", "employment"),
    "skills": ("skills", "technical skills", "core skills", "competencies", "tech stack"),
    "projects": ("projects", "key projects", "selected projects"),
    "certifications": ("certifications", "certificates", "awards", "licenses"),
}


def extract_sections(text: str) -> dict[str, str]:
    """Split resume text into common structural sections."""
    alias_lookup = {alias: key for key, aliases in SECTION_ALIASES.items() for alias in aliases}
    sorted_aliases = sorted(alias_lookup.keys(), key=len, reverse=True)
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower().rstrip(":")
        matched_alias = next(
            (a for a in sorted_aliases if low == a or low.startswith(f"{a}:")),
            None,
        )
        if matched_alias:
            current = alias_lookup[matched_alias]
            sections.setdefault(current, [])
            rest = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
            if rest:
                sections[current].append(rest)
        else:
            sections.setdefault(current, []).append(stripped)
    return {k: "\n".join(v) for k, v in sections.items() if v}


def parse_document(text: str, explicit_skills: list[str] | None = None) -> ParsedProfile:
    """Parse raw text into normalized tokens, n-grams, skills, and metadata."""
    tokens = tokenize(text)
    ngrams = generate_ngrams(tokens, (1, 2))
    extracted = extract_skills_from_text(text)
    if explicit_skills:
        skills = normalize_skills([*explicit_skills, *extracted])
    else:
        skills = extracted
    return ParsedProfile(
        raw_text=text,
        normalized_text=clean_text(text),
        tokens=tokens,
        ngrams=ngrams,
        skills=skills,
        years_experience=extract_years_experience(text),
        education_level=extract_education_level(text),
        sections=extract_sections(text),
    )
