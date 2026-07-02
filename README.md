# HireLens

A deterministic candidate retrieval and ranking system for hiring, built for
the **India Runs Data & AI Challenge**.

HireLens implements a two-stage pipeline:

1. **Stage 1 — Semantic Retrieval**: candidate profiles and the job
   description are embedded with `sentence-transformers` and matched via a
   `Qdrant` vector index to produce a manageable candidate pool.
2. **Stage 2 — Deterministic Reranking**: the pool is rescored using fully
   grounded, explainable signals (semantic match, skill overlap, title fit,
   experience fit, profile completeness). No LLM is used anywhere in scoring
   or reasoning generation — reasoning is template-based and derived strictly
   from verified source fields.

The pipeline exports a top-100 shortlist to CSV and produces evaluation
charts (MRR, nDCG, grounding proxy).

---

## Project Structure

```
HireLens/
├── .streamlit/
│   └── config.toml               # corporate light theme (no gradients)
├── data/
│   ├── candidates.jsonl          # <- place your real dataset here (not included)
│   └── candidate_schema.json     # JSON Schema used for validation
├── outputs/
│   ├── top_100_candidates_submission.csv
│   ├── fig1_retrieval_metrics.png
│   └── fig2_relevancy_distribution.png
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── ranking.py
│   └── evaluation.py
├── app.py                        # Streamlit dashboard (frontend)
├── generate_sample_data.py       # optional: generates synthetic test data only
├── main.py                       # CLI pipeline entry point
├── requirements.txt
├── validate_submission.py        # official challenge CSV validator
└── README.md
```

---

## Requirements

- Python 3.11+
- pip

---

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Required Input Files

The pipeline expects two files in `data/`:

| File                          | Purpose                                   |
|--------------------------------|-------------------------------------------|
| `data/candidates.jsonl`        | **Not included** — place your real dataset here. NDJSON (one JSON object per line) or a JSON array, auto-detected by content, not by extension |
| `data/candidate_schema.json`   | JSON Schema used to validate each record (already included, matches the nested profile format below) |

This project does **not** ship with any candidate data. **To use your own
dataset**: place your file at `data/candidates.jsonl` and just run
`python main.py` or `streamlit run app.py` — no flags needed. If you'd rather
keep your original filename, pass it explicitly:

```bash
python main.py --candidates-path data/your_filename.jsonl
```

If you want to smoke-test the pipeline before plugging in real data, you can
optionally generate a deterministic synthetic NDJSON dataset with:

```bash
python generate_sample_data.py            # writes data/candidates.jsonl (300 records)
python generate_sample_data.py --count 5000
```

### Candidate record format

HireLens expects a nested, "Redrob-style" candidate profile per record:

```json
{
  "candidate_id": "CAND_0000001",
  "profile": {
    "anonymized_name": "Ira Vora",
    "headline": "Backend Engineer | SQL, Spark, Cloud",
    "summary": "Software / data professional with 6.9 years of experience...",
    "location": "Toronto",
    "country": "Canada",
    "years_of_experience": 6.9,
    "current_title": "Backend Engineer",
    "current_company": "Mindtree",
    "current_company_size": "10001+",
    "current_industry": "IT Services"
  },
  "career_history": [
    {"company": "Mindtree", "title": "Backend Engineer", "start_date": "2024-03-08",
     "end_date": null, "duration_months": 27, "is_current": true,
     "industry": "IT Services", "company_size": "10001+",
     "description": "Implemented streaming data pipelines on Kafka and Spark Streaming."}
  ],
  "education": [
    {"institution": "Lovely Professional University", "degree": "B.E.",
     "field_of_study": "Computer Science", "start_year": 2017, "end_year": 2020,
     "grade": "8.24 CGPA", "tier": "tier_3"}
  ],
  "skills": [
    {"name": "NLP", "proficiency": "advanced", "endorsements": 37, "duration_months": 26}
  ],
  "certifications": [],
  "languages": [{"language": "English", "proficiency": "professional"}],
  "redrob_signals": {
    "profile_completeness_score": 86.9,
    "open_to_work_flag": true
  }
}
```

`data/candidates.jsonl` can hold this as either:
- **NDJSON**: one such object per line (recommended for 100k+ record files — this is what `ingestion.py` streams line-by-line without ever loading the full file into memory), or
- **A single JSON array** of these objects (streamed via `ijson` if installed, otherwise loaded fully into memory).

The ingestion layer (`src/ingestion.py`) flattens this nested structure into
the flat fields (`name`, `title`, `skills`, `experience_years`,
`skill_weights`, `recruiter_response_rate`, etc.) consumed by retrieval and
ranking, while keeping the original nested record available under `raw` for
traceability. Format detection reads the file's content, not its extension,
so `.json`, `.jsonl`, or any other extension all work.

### Working with very large (100k+) candidate files

```bash
# Quick smoke-test against the first 2,000 valid candidates only
python main.py --max-candidates 2000

# Full 100k run, larger embedding/indexing batches, fresh index
python main.py --reset-index --batch-size 512
```

For 100k+ JSON-array files (not NDJSON), install `ijson` (already in
`requirements.txt`) so the array is streamed rather than fully loaded:

```bash
pip install ijson
```

---

## Running the Pipeline

Run with the built-in default job description:

```bash
python main.py
```

Run with a custom job description supplied directly:

```bash
python main.py --jd "Senior Python Backend Engineer, 5+ years, FastAPI, AWS, Docker, PostgreSQL"
```

Run with a job description loaded from a text file:

```bash
python main.py --jd-file path/to/job_description.txt
```

Other useful flags:

```bash
python main.py --top-k 300                 # widen the Stage 1 retrieval pool
python main.py --reset-index                # force a full re-embed/rebuild of the Qdrant collection
python main.py --max-candidates 5000        # cap ingestion/indexing (fast iteration on big files)
python main.py --batch-size 512             # larger embedding/upsert batches for 100k-scale runs
python main.py --candidates-path data/candidates.jsonl --schema-path data/candidate_schema.json
```

**Re-running with the same dataset is fast.** If a Qdrant collection already
exists on disk from a prior run, `main.py` detects it and skips the
(expensive) embedding/indexing step entirely — it only re-runs the fast
ingestion pass to populate candidate metadata, then goes straight to
retrieval. This means you can re-run with a different `--jd` as many times
as you like without re-embedding 100k records each time. Pass
`--reset-index` only when you actually want to force a full rebuild — e.g.
after changing the underlying dataset file without renaming it.

### What happens when you run it

1. **Ingestion** — loads and validates `data/candidates.jsonl` against
   `data/candidate_schema.json`; invalid records are logged and isolated.
2. **Indexing & Retrieval** — embeds all valid candidates, indexes them into
   a local on-disk Qdrant collection (`./qdrant_storage`), and retrieves the
   top semantic matches for the job description.
3. **Reranking** — deterministically rescales and combines semantic score,
   skill overlap, title fit, experience fit, and profile completeness into a
   single final score, with grounded template-based reasoning per candidate.
4. **Export** — writes exactly the top 100 ranked, de-duplicated candidates
   to CSV.
5. **Evaluation** — computes MRR, nDCG@10, and a grounding proxy, and saves
   two PNG charts.
6. **Summary** — prints an execution summary to the console.

---

## Frontend Dashboard (Streamlit)

`app.py` provides an enterprise-style web dashboard over the same backend
modules used by `main.py` — no separate pipeline to maintain.

Launch it with:

```bash
streamlit run app.py
```

This opens a browser tab (default `http://localhost:8501`) with:

- **Header** — corporate title bar with live "Data Engine" / "Schema
  Validation" status badges.
- **Sidebar** — upload a candidates file (`.json` / `.jsonl`) to override the
  repository default, a slider controlling how many ranked rows are shown in
  the grid, a file-size readout, an on-demand "Validate full dataset count"
  button (full-file validation is never run automatically, so page load stays
  instant regardless of file size), and an "Advanced engine settings" panel
  (Stage 1 retrieval pool size, indexing batch size).
- **Step 1** — paste a raw job description and click
  `[ Execute Candidate Matching Engine ]`. Spinners track ingestion → indexing
  → retrieval → reranking → evaluation as each stage runs.
- **Step 2** — once a run completes, two tabs appear:
  - **Candidate Match Matrix** — interactive grid of the ranked shortlist
    (`Candidate`, `Rank`, `Score`, `Reasoning`).
  - **System Performance Metrics** — `fig1_retrieval_metrics.png` and
    `fig2_relevancy_distribution.png` side by side, ready to screenshot or
    copy straight into a slide deck.

The dashboard writes the same `outputs/top_100_candidates_submission.csv`,
`outputs/fig1_retrieval_metrics.png`, and `outputs/fig2_relevancy_distribution.png`
artifacts as the CLI — running one does not invalidate the other.

There is no cap on how many candidates get indexed: clicking
`[ Execute Candidate Matching Engine ]` streams and embeds the **entire**
dataset every run, the same as `main.py`. For very large files (hundreds of
MB / 100k+ records), this means the first click after loading a new dataset
will take meaningfully longer — the page itself stays responsive (status
badges and the sidebar render instantly), but the spinner during indexing
will run for as long as embedding the full file takes on your hardware.

---

## Output Artifacts

| Path                                              | Description                                   |
|----------------------------------------------------|------------------------------------------------|
| `outputs/top_100_candidates_submission.csv`        | Columns (exact): `candidate_id, rank, score, reasoning` |
| `outputs/fig1_retrieval_metrics.png`               | Bar chart: MRR, nDCG@10, grounding proxy       |
| `outputs/fig2_relevancy_distribution.png`          | Histogram of final score distribution          |

The `reasoning` column follows a fixed, deterministic template generated
only from verified source fields — no LLM is involved:

```
{current_title} with {years_of_experience:.1f} yrs; {N} AI core skills; response rate {recruiter_response_rate:.2f}.
```

Example: `HR Manager with 6.1 yrs; 9 AI core skills; response rate 0.76.`

- **AI core skills** = the count of the candidate's listed skills that fall
  within a fixed AI/ML vocabulary (`AI_CORE_SKILLS_VOCAB` in `src/ranking.py`
  — e.g. NLP, machine learning, computer vision, LLM fine-tuning, embeddings).
- **response rate** = the candidate's own `redrob_signals.recruiter_response_rate`
  field, carried through ingestion unchanged.

---

## Submission Validation

`validate_submission.py` is the official challenge validator (provided
as-is from the hackathon brief). It checks the exact rules graders will
apply: header row, exactly 100 data rows, `candidate_id` format
(`CAND_XXXXXXX`), unique ranks 1–100, scores non-increasing by rank, and
ties broken by `candidate_id` ascending.

Run it against the pipeline's output before submitting:

```bash
python validate_submission.py outputs/top_100_candidates_submission.csv
```

A passing run prints `Submission is valid.` Two things the validator
checks that are **outside this codebase's control**, worth confirming
yourself before you submit:

- **`candidate_id` format** — the validator requires exactly `CAND_` followed
  by 7 digits. This is whatever your source dataset already has in its
  `candidate_id` field; ingestion passes it through unchanged. If your real
  file has any IDs that don't match that exact shape, the validator will
  flag those specific rows.
- **Filename** — the brief requires the submitted file to be named after
  your registered participant ID (e.g. `team_xxx.csv`), not
  `top_100_candidates_submission.csv`. Rename (or copy) the file
  accordingly as your final step before upload — the validator checks this
  too, so run it against the *renamed* file as your last sanity check.


---

## Notes on Determinism

- No generative/LLM model is used for scoring or reasoning — all scores and
  reasoning text are computed from explicit, verifiable rules and source
  fields.
- Sorting ties are broken by `candidate_id` ascending for full
  reproducibility.
- Relevance labels used for MRR/nDCG are derived from the same grounded
  signals (skill overlap / experience fit thresholds) rather than from any
  external or generative judgment, since no human-labeled relevance set is
  assumed to exist.
- Qdrant runs embedded/on-disk (`qdrant_storage/`) by default — no external
  server is required. To use a standalone Qdrant server instead, pass
  `qdrant_url="http://localhost:6333"` to `CandidateRetriever` in `main.py`.
