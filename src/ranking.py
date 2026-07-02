"""
ranking.py
==========

Stage 2 of the HireLens pipeline: deterministic reranking.

Combines the Stage 1 semantic retrieval score with several grounded,
fully explainable signals (skill overlap, title fit, experience fit,
profile completeness) into a single normalized final score, and
produces deterministic, template-based reasoning strings derived only
from verified source fields (never from an LLM).

Exports the final top-100 shortlist to:
    outputs/top_100_candidates_submission.csv
"""

from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd

from .retrieval import RetrievedCandidate

logger = logging.getLogger("hirelens.ranking")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Fixed, deterministic signal weights. Must sum to 1.0.
SIGNAL_WEIGHTS: Dict[str, float] = {
    "semantic": 0.40,
    "skill_overlap": 0.25,
    "title_fit": 0.15,
    "experience_fit": 0.10,
    "profile_completeness": 0.10,
}

TOP_N = 100
OUTPUT_CSV_PATH = "outputs/top_100_candidates_submission.csv"

# A controlled vocabulary used to deterministically extract required
# skills from free-text job descriptions. Extend as needed.
KNOWN_SKILLS_VOCAB: List[str] = [
    "python", "java", "c++", "c#", "javascript", "typescript", "sql",
    "nosql", "mongodb", "postgresql", "mysql", "aws", "azure", "gcp",
    "docker", "kubernetes", "terraform", "linux", "git", "rest api",
    "graphql", "machine learning", "deep learning", "nlp",
    "computer vision", "pytorch", "tensorflow", "scikit-learn",
    "pandas", "numpy", "spark", "hadoop", "airflow", "kafka",
    "react", "angular", "vue", "node.js", "django", "flask",
    "fastapi", "microservices", "ci/cd", "jenkins", "data engineering",
    "data science", "data analysis", "etl", "tableau", "power bi",
    "excel", "agile", "scrum", "qdrant", "vector database",
    "embeddings", "llm", "generative ai", "devops", "security",
    "networking", "android", "ios", "swift", "kotlin", "golang", "go",
    "rust", "selenium", "testing", "qa", "automation",
    "nlp", "computer vision", "image classification", "speech recognition",
    "fine-tuning llms", "lora", "gans", "tts", "feature engineering",
    "statistical modeling", "milvus", "weights & biases", "bentoml",
    "apache beam", "project management", "marketing", "kafka", "react",
    "typescript",
]

# Skills counted as "AI core skills" in the exported reasoning string.
# Deterministic, fixed vocabulary — independent of any specific JD.
AI_CORE_SKILLS_VOCAB: set[str] = {
    "machine learning", "deep learning", "nlp", "computer vision",
    "pytorch", "tensorflow", "scikit-learn", "image classification",
    "speech recognition", "fine-tuning llms", "lora", "gans", "tts",
    "feature engineering", "statistical modeling", "embeddings",
    "llm", "generative ai", "weights & biases", "bentoml",
    "vector database", "milvus", "data science", "data engineering",
    "prompt engineering", "transformers", "bert", "gpt", "rag",
    "mlops", "ai", "artificial intelligence",
}


@dataclass
class RankedCandidate:
    """A fully scored, explainable candidate after Stage 2 reranking."""

    candidate_id: str
    name: str
    final_score: float
    semantic_score: float
    skill_overlap_score: float
    title_fit_score: float
    experience_fit_score: float
    profile_completeness_score: float
    ai_core_skill_count: int
    recruiter_response_rate: float | None
    reasoning: str
    record: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JobRequirements:
    """Deterministically parsed requirements extracted from a JD."""

    raw_text: str
    required_skills: List[str] = field(default_factory=list)
    title_keywords: List[str] = field(default_factory=list)
    min_experience_years: float = 0.0


def parse_job_description(job_description: str) -> JobRequirements:
    """
    Deterministically extract required skills, title keywords, and a
    minimum experience requirement from a raw job description string.

    No LLM is used. Extraction is rule-based and fully reproducible.
    """
    text = (job_description or "").lower()

    required_skills = sorted(
        {skill for skill in KNOWN_SKILLS_VOCAB if skill in text}
    )

    # Title keywords: pull from the first line / first sentence, which
    # conventionally carries the role title in most JD formats.
    first_line = job_description.strip().split("\n")[0] if job_description else ""
    title_keywords = [
        w.strip(".,:;()").lower()
        for w in re.findall(r"[A-Za-z][A-Za-z\-/]+", first_line)
        if len(w) > 2
    ]

    # Minimum experience: look for patterns like "3+ years",
    # "minimum 5 years", "at least 2 years".
    min_experience_years = 0.0
    match = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*years", text)
    if match:
        try:
            min_experience_years = float(match.group(1))
        except ValueError:
            min_experience_years = 0.0

    return JobRequirements(
        raw_text=job_description or "",
        required_skills=required_skills,
        title_keywords=title_keywords,
        min_experience_years=min_experience_years,
    )


def _normalize(value: float, min_value: float, max_value: float) -> float:
    """Min-max normalize a value into [0, 1], safely handling zero range."""
    if max_value <= min_value:
        return 0.0
    normalized = (value - min_value) / (max_value - min_value)
    return max(0.0, min(1.0, normalized))


def compute_skill_overlap(
    candidate_skills: Sequence[str],
    required_skills: Sequence[str],
    skill_weights: Dict[str, float] | None = None,
) -> float:
    """
    Weighted overlap between candidate skills and JD-required skills.

    When `skill_weights` (proficiency-derived, in [0, 1]) is supplied,
    each matched required skill contributes its proficiency weight
    instead of a flat 1.0, so a candidate who is "advanced" in a
    required skill scores higher than one who only lists it at
    "beginner" level. Falls back to a flat Jaccard-style overlap when
    no weights are available. Returns 0.0 when the JD specifies no
    extractable skills.
    """
    if not required_skills:
        return 0.0
    candidate_set = {s.lower() for s in candidate_skills}
    required_set = {s.lower() for s in required_skills}
    if not candidate_set:
        return 0.0

    overlap = candidate_set & required_set
    if not overlap:
        return 0.0

    if skill_weights:
        weighted_sum = sum(skill_weights.get(skill, 0.6) for skill in overlap)
        return min(1.0, weighted_sum / len(required_set))

    return len(overlap) / len(required_set)


def compute_title_fit(candidate_title: str, title_keywords: Sequence[str]) -> float:
    """
    Deterministic title-fit score using sequence matching between the
    candidate's title and the JD title keywords.
    """
    if not candidate_title or not title_keywords:
        return 0.0
    candidate_title_lower = candidate_title.lower()
    jd_title_text = " ".join(title_keywords)
    ratio = difflib.SequenceMatcher(
        None, candidate_title_lower, jd_title_text
    ).ratio()
    return max(0.0, min(1.0, ratio))


def compute_experience_fit(
    candidate_years: float, min_required_years: float
) -> float:
    """
    Deterministic experience-fit score.

    - If the JD specifies no minimum, score by a soft cap at 10 years.
    - If the candidate meets/exceeds the requirement, score is 1.0,
      tapering down slightly for very large overqualification gaps
      is intentionally NOT applied (kept simple and deterministic).
    - If the candidate falls short, score scales linearly with how
      close they are to the requirement.
    """
    if min_required_years <= 0:
        return _normalize(candidate_years, 0.0, 10.0)

    if candidate_years >= min_required_years:
        return 1.0

    return _normalize(candidate_years, 0.0, min_required_years)


def compute_profile_completeness(record: Dict[str, Any]) -> float:
    """
    Deterministic completeness score.

    If the source data already carries a verified, platform-computed
    completeness score (`redrob_profile_completeness_score`, derived
    from `redrob_signals.profile_completeness_score`), that grounded
    value is used directly. Otherwise, completeness is derived from
    the presence of key, verifiable profile fields.
    """
    platform_score = record.get("redrob_profile_completeness_score")
    if isinstance(platform_score, (int, float)):
        return max(0.0, min(1.0, float(platform_score)))

    fields_to_check = [
        "name",
        "title",
        "skills",
        "experience_years",
        "summary",
        "education",
    ]
    present = 0
    for field_name in fields_to_check:
        value = record.get(field_name)
        if isinstance(value, (list, dict)):
            if value:
                present += 1
        elif isinstance(value, str):
            if value.strip():
                present += 1
        elif isinstance(value, (int, float)):
            if value > 0:
                present += 1
    return present / len(fields_to_check)


def compute_ai_core_skill_count(record: Dict[str, Any]) -> int:
    """
    Deterministically count how many of a candidate's verified skills
    fall within the fixed AI_CORE_SKILLS_VOCAB vocabulary.
    """
    candidate_skills = {s.lower() for s in record.get("skills", [])}
    return len(candidate_skills & AI_CORE_SKILLS_VOCAB)


def generate_reasoning(
    record: Dict[str, Any],
    ai_core_skill_count: int,
) -> str:
    """
    Generate deterministic, template-based reasoning grounded only in
    verified source fields, matching the required submission format:

        "{title} with {years} yrs; {N} AI core skills; response rate {rate}."

    No generative model is used — every value is pulled directly from
    the candidate's normalized source record.
    """
    title = record.get("title") or "Unspecified Role"
    experience_years = record.get("experience_years", 0.0)
    response_rate = record.get("recruiter_response_rate")
    response_rate_value = response_rate if isinstance(response_rate, (int, float)) else 0.0

    return (
        f"{title} with {experience_years:.1f} yrs; "
        f"{ai_core_skill_count} AI core skills; "
        f"response rate {response_rate_value:.2f}."
    )


def rerank_candidates(
    retrieved: List[RetrievedCandidate],
    job_description: str,
) -> List[RankedCandidate]:
    """
    Apply Stage 2 deterministic reranking to a Stage 1 retrieved pool.

    Parameters
    ----------
    retrieved : List[RetrievedCandidate]
        Output of CandidateRetriever.retrieve().
    job_description : str
        Raw job description text.

    Returns
    -------
    List[RankedCandidate]
        Candidates sorted by descending final_score, de-duplicated by
        candidate_id.
    """
    if not retrieved:
        logger.warning("No retrieved candidates supplied for reranking.")
        return []

    requirements = parse_job_description(job_description)
    logger.info(
        "Parsed JD requirements: %d skill(s), min_experience=%.1f, "
        "title_keywords=%s",
        len(requirements.required_skills),
        requirements.min_experience_years,
        requirements.title_keywords,
    )

    semantic_scores = [r.semantic_score for r in retrieved]
    min_sem, max_sem = min(semantic_scores), max(semantic_scores)

    ranked: List[RankedCandidate] = []
    seen_ids = set()

    for item in retrieved:
        candidate_id = item.candidate_id
        if candidate_id in seen_ids:
            continue
        seen_ids.add(candidate_id)

        record = item.record
        normalized_semantic = _normalize(item.semantic_score, min_sem, max_sem)

        skill_overlap_score = compute_skill_overlap(
            record.get("skills", []),
            requirements.required_skills,
            record.get("skill_weights"),
        )
        title_fit_score = compute_title_fit(
            record.get("title", ""), requirements.title_keywords
        )
        experience_fit_score = compute_experience_fit(
            float(record.get("experience_years", 0.0)),
            requirements.min_experience_years,
        )
        profile_completeness_score = compute_profile_completeness(record)
        ai_core_skill_count = compute_ai_core_skill_count(record)
        recruiter_response_rate = record.get("recruiter_response_rate")

        final_score = (
            SIGNAL_WEIGHTS["semantic"] * normalized_semantic
            + SIGNAL_WEIGHTS["skill_overlap"] * skill_overlap_score
            + SIGNAL_WEIGHTS["title_fit"] * title_fit_score
            + SIGNAL_WEIGHTS["experience_fit"] * experience_fit_score
            + SIGNAL_WEIGHTS["profile_completeness"] * profile_completeness_score
        )

        reasoning = generate_reasoning(record, ai_core_skill_count)

        ranked.append(
            RankedCandidate(
                candidate_id=candidate_id,
                name=str(record.get("name", candidate_id)),
                final_score=round(final_score, 3),
                semantic_score=round(normalized_semantic, 6),
                skill_overlap_score=round(skill_overlap_score, 6),
                title_fit_score=round(title_fit_score, 6),
                experience_fit_score=round(experience_fit_score, 6),
                profile_completeness_score=round(profile_completeness_score, 6),
                ai_core_skill_count=ai_core_skill_count,
                recruiter_response_rate=recruiter_response_rate,
                reasoning=reasoning,
                record=record,
            )
        )

    # Deterministic sort: by score desc, tie-broken by candidate_id asc
    # for full reproducibility.
    ranked.sort(key=lambda c: (-c.final_score, c.candidate_id))

    logger.info("Reranking complete: %d unique candidate(s) scored.", len(ranked))
    return ranked


def export_top_n_csv(
    ranked: List[RankedCandidate],
    output_path: str = OUTPUT_CSV_PATH,
    top_n: int = TOP_N,
) -> pd.DataFrame:
    """
    Slice exactly the top N ranked, de-duplicated candidates and export
    them to a CSV file with columns: candidate_id, rank, score, reasoning
    (matching the required hackathon submission format exactly).

    Parameters
    ----------
    ranked : List[RankedCandidate]
        Output of rerank_candidates(), already sorted descending.
    output_path : str
        Destination CSV path.
    top_n : int
        Number of rows to export (sliced as ranked[:top_n]).

    Returns
    -------
    pd.DataFrame
        The exported DataFrame.
    """
    top_slice = ranked[:top_n]

    rows = [
        {
            "candidate_id": c.candidate_id,
            "rank": rank,
            "score": round(c.final_score, 3),
            "reasoning": c.reasoning,
        }
        for rank, c in enumerate(top_slice, start=1)
    ]

    df = pd.DataFrame(rows, columns=["candidate_id", "rank", "score", "reasoning"])

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    logger.info(
        "Exported %d row(s) to '%s'.", len(df), output_file
    )
    return df
