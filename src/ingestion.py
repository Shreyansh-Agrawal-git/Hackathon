"""
ingestion.py
============

Loads raw candidate records (JSON array OR newline-delimited JSON
/ NDJSON / JSONL — auto-detected) and a JSON schema, validates every
record defensively against the schema, isolates invalid records
instead of crashing the pipeline, normalizes the nested
"Redrob-style" candidate profile into a flat set of derived fields
used by retrieval/ranking, and returns only valid candidate records
to downstream stages.

Designed to scale to ~100k+ records without ever materializing the
full raw file as a single parsed JSON object in memory: NDJSON files
are streamed line-by-line, and JSON-array files are streamed with
`ijson` when available (falling back to a single `json.load` only if
`ijson` is not installed).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from jsonschema import Draft7Validator, ValidationError

logger = logging.getLogger("hirelens.ingestion")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

LOG_EVERY = 10_000

PROFICIENCY_WEIGHTS: Dict[str, float] = {
    "beginner": 0.4,
    "intermediate": 0.7,
    "advanced": 1.0,
    "expert": 1.0,
}
DEFAULT_PROFICIENCY_WEIGHT = 0.6


class IngestionError(Exception):
    """Raised when a required input file is missing, unreadable, or malformed."""


# --------------------------------------------------------------------------
# Raw record streaming (format auto-detection: JSON array vs NDJSON/JSONL)
# --------------------------------------------------------------------------

def _detect_format(path: Path) -> str:
    """
    Peek at the start of the file to decide whether it is a single
    JSON array/object or newline-delimited JSON.

    Returns
    -------
    str
        "array" if the file is a single top-level JSON array,
        "object" if the file is a single top-level JSON object
        (e.g. {"candidates": [...]}),
        "ndjson" otherwise (one JSON object per line).
    """
    with path.open("r", encoding="utf-8") as fh:
        first_line = fh.readline()
        second_line = fh.readline()

    stripped_first = first_line.lstrip()
    if not stripped_first:
        raise IngestionError(f"File '{path}' appears to be empty.")

    first_char = stripped_first[0]
    if first_char == "[":
        return "array"

    if first_char == "{":
        # Disambiguate NDJSON (one full JSON object per line) from a
        # single top-level JSON object spanning many lines: if the
        # first line alone already parses as valid JSON, and there is
        # a non-empty second line, treat it as NDJSON.
        if second_line.strip():
            try:
                json.loads(first_line)
                return "ndjson"
            except json.JSONDecodeError:
                return "object"
        # Only one line in the whole file but it starts with '{':
        # could still be NDJSON with exactly one record, or a single
        # JSON object. Either path is handled correctly by the
        # "object"-shaped reader only if it has a wrapper key, so try
        # NDJSON-style single-line parsing first.
        try:
            json.loads(first_line)
            return "ndjson"
        except json.JSONDecodeError:
            return "object"

    raise IngestionError(
        f"File '{path}' does not start with '[' or '{{' — not recognized JSON."
    )


def iter_raw_candidates(candidates_path: str | Path) -> Iterator[Dict[str, Any]]:
    """
    Stream raw candidate dictionaries from candidates.json regardless
    of whether it is stored as a JSON array, an object with a
    "candidates"/"data" key, or as NDJSON (one JSON object per line).

    This never loads the entire 100k-record file as one Python object
    when the file is NDJSON, and uses `ijson` (if installed) to stream
    a top-level JSON array without loading it fully into memory either.

    Parameters
    ----------
    candidates_path : str | Path
        Path to the candidates file.

    Yields
    ------
    Dict[str, Any]
        Raw (unvalidated) candidate dictionaries, in file order.
    """
    path = Path(candidates_path)
    if not path.exists():
        raise IngestionError(f"Required input file not found: {path}")

    fmt = _detect_format(path)
    logger.info("Detected input format for '%s': %s", path, fmt)

    if fmt == "ndjson":
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping unparsable NDJSON line %d: %s", line_no, exc
                    )
                    continue
                if isinstance(record, dict):
                    yield record
                else:
                    logger.warning(
                        "Skipping NDJSON line %d: not a JSON object (got %s).",
                        line_no,
                        type(record).__name__,
                    )
        return

    if fmt == "object":
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        records = None
        for key in ("candidates", "data", "records"):
            if isinstance(payload.get(key), list):
                records = payload[key]
                break
        if records is None:
            raise IngestionError(
                "Top-level JSON object must contain a 'candidates', 'data', "
                "or 'records' array field."
            )
        for record in records:
            if isinstance(record, dict):
                yield record
            else:
                logger.warning(
                    "Skipping record: not a JSON object (got %s).",
                    type(record).__name__,
                )
        return

    # fmt == "array": stream with ijson if available, else fall back to
    # a single json.load (still correct, just not memory-streamed).
    try:
        import ijson  # type: ignore

        with path.open("rb") as fh:
            for record in ijson.items(fh, "item"):
                if isinstance(record, dict):
                    yield record
                else:
                    logger.warning(
                        "Skipping array item: not a JSON object (got %s).",
                        type(record).__name__,
                    )
    except ImportError:
        logger.warning(
            "ijson is not installed; loading the entire JSON array into "
            "memory. For 100k+ record files, `pip install ijson` is "
            "recommended for lower memory usage."
        )
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, list):
            raise IngestionError(f"Expected a top-level JSON array in '{path}'.")
        for record in payload:
            if isinstance(record, dict):
                yield record
            else:
                logger.warning(
                    "Skipping array item: not a JSON object (got %s).",
                    type(record).__name__,
                )


def load_raw_candidates(candidates_path: str | Path) -> List[Dict[str, Any]]:
    """
    Materialize all raw candidate dictionaries into a list.

    Prefer `iter_raw_candidates` directly for very large files; this
    helper exists for convenience and backward compatibility on
    small/medium datasets.
    """
    records = list(iter_raw_candidates(candidates_path))
    logger.info("Loaded %d raw candidate record(s).", len(records))
    return records


# --------------------------------------------------------------------------
# Schema loading
# --------------------------------------------------------------------------

def load_schema(schema_path: str | Path) -> Dict[str, Any]:
    """
    Load the candidate JSON schema from disk.

    Parameters
    ----------
    schema_path : str | Path
        Path to candidate_schema.json

    Returns
    -------
    Dict[str, Any]
        Parsed JSON schema.
    """
    schema_path = Path(schema_path)
    if not schema_path.exists():
        raise IngestionError(f"Required schema file not found: {schema_path}")

    logger.info("Loading candidate schema from '%s'", schema_path)
    try:
        with schema_path.open("r", encoding="utf-8") as fh:
            schema = json.load(fh)
    except json.JSONDecodeError as exc:
        raise IngestionError(f"Schema file '{schema_path}' is not valid JSON: {exc}") from exc

    if not isinstance(schema, dict):
        raise IngestionError("Schema file must contain a single JSON object.")

    Draft7Validator.check_schema(schema)
    logger.info("Schema loaded and verified successfully.")
    return schema


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def _safe_candidate_id(record: Dict[str, Any], index: int) -> str:
    """Best-effort, defensive extraction of a human-readable candidate id."""
    for key in ("candidate_id", "id"):
        value = record.get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            return str(value)

    profile = record.get("profile")
    if isinstance(profile, dict):
        for key in ("anonymized_name", "name", "email"):
            value = profile.get(key)
            if isinstance(value, (str, int)) and str(value).strip():
                return str(value)

    for key in ("name", "email"):
        value = record.get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            return str(value)

    return f"record_{index}"


def validate_record(
    record: Dict[str, Any],
    validator: Draft7Validator,
) -> List[str]:
    """Return a list of human-readable validation error messages for a record."""
    errors: List[ValidationError] = sorted(
        validator.iter_errors(record), key=lambda e: list(e.path)
    )
    return [
        f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
        for err in errors
    ]


# --------------------------------------------------------------------------
# Normalization: nested "Redrob-style" profile -> flat derived fields
# --------------------------------------------------------------------------

def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_skill_entry(entry: Any) -> Tuple[str, float, Dict[str, Any]]:
    """
    Normalize a single skill entry (either a plain string or a
    {"name", "proficiency", "endorsements", "duration_months"} object)
    into (lowercase_name, proficiency_weight, raw_details).
    """
    if isinstance(entry, str):
        name = entry.strip().lower()
        return name, DEFAULT_PROFICIENCY_WEIGHT, {"name": entry}

    if isinstance(entry, dict):
        name = str(entry.get("name", "")).strip().lower()
        proficiency = str(entry.get("proficiency", "")).strip().lower()
        weight = PROFICIENCY_WEIGHTS.get(proficiency, DEFAULT_PROFICIENCY_WEIGHT)
        return name, weight, entry

    return "", DEFAULT_PROFICIENCY_WEIGHT, {}


def _normalize_education(raw_education: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_education, list):
        return []
    normalized = []
    for edu in raw_education:
        if isinstance(edu, dict):
            normalized.append(edu)
        elif isinstance(edu, str) and edu.strip():
            normalized.append({"degree": edu.strip()})
    return normalized


def _normalize_career_history(raw_history: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_history, list):
        return []
    return [entry for entry in raw_history if isinstance(entry, dict)]


def normalize_candidate(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Defensively flatten a validated, nested candidate record into the
    flat field set consumed by retrieval.py and ranking.py, while
    preserving the original nested structure under `raw`.

    This never raises; missing or malformed nested fields degrade to
    safe empty defaults rather than propagating exceptions.
    """
    profile = record.get("profile")
    profile = profile if isinstance(profile, dict) else {}

    candidate_id = _safe_candidate_id(record, 0)

    name = str(profile.get("anonymized_name") or record.get("name") or candidate_id).strip()
    title = str(profile.get("current_title") or record.get("title") or "").strip()
    headline = str(profile.get("headline") or "").strip()
    summary = str(profile.get("summary") or record.get("summary") or "").strip()
    location = str(profile.get("location") or "").strip()
    country = str(profile.get("country") or "").strip()
    current_company = str(profile.get("current_company") or "").strip()
    current_industry = str(profile.get("current_industry") or "").strip()
    experience_years = _coerce_float(
        profile.get("years_of_experience", record.get("experience_years", 0.0))
    )

    raw_skills = record.get("skills", [])
    skills: List[str] = []
    skill_weights: Dict[str, float] = {}
    skill_details: List[Dict[str, Any]] = []
    if isinstance(raw_skills, list):
        for entry in raw_skills:
            name_lc, weight, details = _normalize_skill_entry(entry)
            if not name_lc:
                continue
            skills.append(name_lc)
            skill_weights[name_lc] = max(skill_weights.get(name_lc, 0.0), weight)
            skill_details.append(details)
    elif isinstance(raw_skills, str):
        skills = [s.strip().lower() for s in raw_skills.split(",") if s.strip()]
        skill_weights = {s: DEFAULT_PROFICIENCY_WEIGHT for s in skills}

    education = _normalize_education(record.get("education"))
    career_history = _normalize_career_history(record.get("career_history"))
    certifications = record.get("certifications") if isinstance(record.get("certifications"), list) else []
    languages = record.get("languages") if isinstance(record.get("languages"), list) else []

    redrob_signals = record.get("redrob_signals")
    redrob_signals = redrob_signals if isinstance(redrob_signals, dict) else {}
    profile_completeness_raw = redrob_signals.get("profile_completeness_score")
    profile_completeness_score = None
    if isinstance(profile_completeness_raw, (int, float)):
        profile_completeness_score = max(0.0, min(1.0, float(profile_completeness_raw) / 100.0))
    open_to_work = bool(redrob_signals.get("open_to_work_flag", False))

    recruiter_response_rate = redrob_signals.get("recruiter_response_rate")
    if not isinstance(recruiter_response_rate, (int, float)):
        recruiter_response_rate = None

    normalized: Dict[str, Any] = {
        "candidate_id": candidate_id,
        "name": name,
        "title": title,
        "headline": headline,
        "summary": summary,
        "location": location,
        "country": country,
        "current_company": current_company,
        "current_industry": current_industry,
        "experience_years": experience_years,
        "skills": skills,
        "skill_weights": skill_weights,
        "skill_details": skill_details,
        "education": education,
        "career_history": career_history,
        "certifications": certifications,
        "languages": languages,
        "redrob_profile_completeness_score": profile_completeness_score,
        "open_to_work": open_to_work,
        "recruiter_response_rate": recruiter_response_rate,
        "raw": record,
    }
    return normalized


# --------------------------------------------------------------------------
# High-level entry points
# --------------------------------------------------------------------------

def iter_valid_candidates(
    candidates_path: str | Path,
    schema_path: str | Path,
    dedupe: bool = True,
) -> Iterator[Dict[str, Any]]:
    """
    Stream validated, normalized candidate records without
    materializing the full raw file or the full output list in memory
    at once (other than the de-duplication id set, which is small
    relative to full records).

    Parameters
    ----------
    candidates_path : str | Path
        Path to candidates.json (array or NDJSON).
    schema_path : str | Path
        Path to candidate_schema.json
    dedupe : bool
        If True, skip records whose candidate_id has already been
        yielded.

    Yields
    ------
    Dict[str, Any]
        Normalized, schema-valid candidate records.
    """
    schema = load_schema(schema_path)
    validator = Draft7Validator(schema)

    seen_ids: set[str] = set()
    total = 0
    valid_count = 0
    invalid_count = 0
    duplicate_count = 0

    for idx, record in enumerate(iter_raw_candidates(candidates_path)):
        total += 1
        candidate_id = _safe_candidate_id(record, idx)

        errors = validate_record(record, validator)
        if errors:
            invalid_count += 1
            if invalid_count <= 50 or invalid_count % 1000 == 0:
                logger.warning(
                    "Candidate '%s' (index %d) failed schema validation: %s",
                    candidate_id,
                    idx,
                    "; ".join(errors[:3]),
                )
        else:
            if dedupe:
                if candidate_id in seen_ids:
                    duplicate_count += 1
                    continue
                seen_ids.add(candidate_id)

            valid_count += 1
            yield normalize_candidate(record)

        if total % LOG_EVERY == 0:
            logger.info(
                "Ingestion progress: %d processed | %d valid | %d invalid | %d duplicate",
                total,
                valid_count,
                invalid_count,
                duplicate_count,
            )

    logger.info(
        "Ingestion finished: %d total | %d valid | %d invalid | %d duplicate",
        total,
        valid_count,
        invalid_count,
        duplicate_count,
    )


def get_valid_candidates(
    candidates_path: str | Path,
    schema_path: str | Path,
    max_candidates: int | None = None,
) -> List[Dict[str, Any]]:
    """
    High-level entry point: load, validate, normalize, and return only
    valid candidate records as a materialized list.

    For very large (~100k+) datasets where you don't need the full
    list in memory at once (e.g. for streamed indexing), prefer
    `iter_valid_candidates` directly.

    Parameters
    ----------
    candidates_path : str | Path
        Path to candidates.json
    schema_path : str | Path
        Path to candidate_schema.json
    max_candidates : int | None
        If supplied, stop after this many valid candidates have been
        collected. Useful for quickly testing the pipeline against a
        subset of a 100k-record file.

    Returns
    -------
    List[Dict[str, Any]]
        Normalized, schema-valid candidate records.
    """
    results: List[Dict[str, Any]] = []
    for candidate in iter_valid_candidates(candidates_path, schema_path):
        results.append(candidate)
        if max_candidates is not None and len(results) >= max_candidates:
            logger.info("Reached max_candidates=%d limit; stopping ingestion.", max_candidates)
            break

    logger.info("Ingestion returned %d usable candidate record(s).", len(results))
    return results
