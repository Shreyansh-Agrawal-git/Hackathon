"""
app.py
======

HireLens // Intelligent Candidate Retrieval Engine
Enterprise-grade Streamlit dashboard front end.

Wires directly into the existing backend pipeline:
    - src.ingestion   -> candidate loading / schema validation counts
    - src.retrieval   -> embedding + Qdrant semantic search (Stage 1)
    - src.ranking     -> deterministic two-stage reranking (Stage 2) + CSV export
    - src.evaluation  -> MRR / nDCG / grounding proxy + chart rendering

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.evaluation import FIG1_PATH, FIG2_PATH, run_evaluation
from src.ingestion import IngestionError, iter_valid_candidates
from src.ranking import OUTPUT_CSV_PATH, TOP_N, export_top_n_csv, rerank_candidates
from src.retrieval import CandidateRetriever

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

DEFAULT_CANDIDATES_PATH = "data/candidates.jsonl"
DEFAULT_SCHEMA_PATH = "data/candidate_schema.json"
APP_QDRANT_PATH = "./qdrant_storage_app"
UPLOAD_TMP_DIR = Path(tempfile.gettempdir()) / "hirelens_uploads"

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="HireLens // Candidate Retrieval Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Minimal corporate styling — neutral palette, no gradients, no bright colors
# --------------------------------------------------------------------------

st.markdown(
    """
    <style>
        html, body, [class*="css"] {
            font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        h1, h2, h3, h4 {
            color: #1c2733;
            font-weight: 600;
            letter-spacing: -0.01em;
        }
        .hl-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #14202e;
            margin-bottom: 0.1rem;
        }
        .hl-subtitle {
            font-size: 0.92rem;
            color: #6b7785;
            margin-bottom: 1.1rem;
        }
        .hl-badge-row {
            display: flex;
            gap: 0.6rem;
            margin-bottom: 1.6rem;
            flex-wrap: wrap;
        }
        .hl-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.32rem 0.75rem;
            border-radius: 4px;
            font-size: 0.80rem;
            font-weight: 600;
            border: 1px solid #d7dce1;
            background-color: #f5f6f8;
            color: #2b3440;
        }
        .hl-dot {
            height: 7px;
            width: 7px;
            border-radius: 50%;
            display: inline-block;
        }
        .hl-dot-ok { background-color: #2f7d52; }
        .hl-dot-bad { background-color: #a63d3d; }
        .hl-section-label {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #8993a1;
            margin-bottom: 0.35rem;
            margin-top: 0.2rem;
        }
        .hl-divider {
            border-top: 1px solid #e3e6ea;
            margin: 1.6rem 0 1.6rem 0;
        }
        section[data-testid="stSidebar"] {
            background-color: #fafbfc;
            border-right: 1px solid #e3e6ea;
        }
        div.stButton > button {
            background-color: #1c2733;
            color: #ffffff;
            border: none;
            border-radius: 4px;
            padding: 0.55rem 1.4rem;
            font-weight: 600;
            font-size: 0.88rem;
            letter-spacing: 0.01em;
        }
        div.stButton > button:hover {
            background-color: #2b3a4a;
            color: #ffffff;
        }
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.88rem;
        }
        [data-testid="stMetricValue"] {
            color: #1c2733;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Session state defaults
# --------------------------------------------------------------------------

if "pipeline_ran" not in st.session_state:
    st.session_state["pipeline_ran"] = False
if "ranked_df" not in st.session_state:
    st.session_state["ranked_df"] = None
if "metrics" not in st.session_state:
    st.session_state["metrics"] = {}
if "last_run_seconds" not in st.session_state:
    st.session_state["last_run_seconds"] = None
if "last_indexed_count" not in st.session_state:
    st.session_state["last_indexed_count"] = None


# --------------------------------------------------------------------------
# Cached backend accessors
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_retriever() -> CandidateRetriever:
    """
    Load the sentence-transformers model and open the local Qdrant store
    exactly once per app session, regardless of how many times the
    script reruns on user interaction.
    """
    return CandidateRetriever(qdrant_path=APP_QDRANT_PATH)


@st.cache_data(show_spinner=False)
def count_valid_candidates(candidates_path: str, schema_path: str, _file_signature: float) -> int:
    """
    Stream-count schema-valid candidates without materializing the full
    record list in memory. Cached and keyed off a file signature
    (mtime) so the count refreshes automatically when the underlying
    file changes (e.g. a new upload).
    """
    try:
        count = 0
        for _ in iter_valid_candidates(candidates_path, schema_path):
            count += 1
        return count
    except IngestionError:
        return -1


def file_signature(path: str) -> float:
    """Return a file's modification time, or 0.0 if it does not exist."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def format_file_size(num_bytes: float) -> str:
    """Human-readable file size, e.g. '465.1 MB'."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"


# --------------------------------------------------------------------------
# Header section
# --------------------------------------------------------------------------

st.markdown(
    '<div class="hl-title">HireLens // Intelligent Candidate Retrieval Engine</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hl-subtitle">Deterministic semantic retrieval & grounded reranking for high-volume candidate pools.</div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Sidebar — Configuration Control Panel
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="hl-section-label">Dataset</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload candidates file (.json / .jsonl)",
        type=["json", "jsonl"],
        help="NDJSON or JSON-array candidate exports. If left empty, the "
        "pipeline falls back to the local repository dataset.",
    )

    if uploaded_file is not None:
        UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
        candidates_path = str(UPLOAD_TMP_DIR / uploaded_file.name)
        with open(candidates_path, "wb") as fh:
            fh.write(uploaded_file.getvalue())
        st.caption(f"Using uploaded file: `{uploaded_file.name}`")
    else:
        candidates_path = DEFAULT_CANDIDATES_PATH
        st.caption(f"Using repository default: `{DEFAULT_CANDIDATES_PATH}`")

    schema_path = DEFAULT_SCHEMA_PATH

    st.markdown('<div class="hl-divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="hl-section-label">Display</div>', unsafe_allow_html=True)
    display_count = st.slider(
        "Candidates to display in grid",
        min_value=5,
        max_value=100,
        value=10,
        step=5,
    )

    st.markdown('<div class="hl-divider"></div>', unsafe_allow_html=True)

    with st.expander("Advanced engine settings"):
        retrieval_top_k = st.number_input(
            "Stage 1 semantic retrieval pool size",
            min_value=50,
            max_value=2000,
            value=200,
            step=50,
        )
        index_batch_size = st.number_input(
            "Indexing batch size",
            min_value=32,
            max_value=2048,
            value=256,
            step=32,
        )

    st.markdown('<div class="hl-divider"></div>', unsafe_allow_html=True)

    candidates_exist = Path(candidates_path).exists()
    schema_exists = Path(schema_path).exists()

    if candidates_exist:
        size_bytes = Path(candidates_path).stat().st_size
        size_label = format_file_size(size_bytes)
        st.metric("Dataset file size", size_label)
    else:
        st.metric("Dataset file size", "—")

    sig = file_signature(candidates_path)
    count_cache_key = f"validated_count::{candidates_path}::{sig}"

    if count_cache_key in st.session_state:
        st.metric("Validated candidates", f"{st.session_state[count_cache_key]:,}")
        if st.button("Re-check count", use_container_width=True):
            del st.session_state[count_cache_key]
            st.rerun()
    else:
        st.caption(
            "Full-file validation is not run automatically — for large "
            "files this avoids a slow page load. Check on demand below."
        )
        if st.button(
            "Validate full dataset count",
            use_container_width=True,
            disabled=not (candidates_exist and schema_exists),
        ):
            with st.spinner("Streaming and validating the full dataset against the schema..."):
                count = count_valid_candidates(candidates_path, schema_path, sig)
            st.session_state[count_cache_key] = count
            st.rerun()

# --------------------------------------------------------------------------
# Header status badges
# --------------------------------------------------------------------------

data_engine_connected = Path(candidates_path).exists()
schema_enforced = Path(schema_path).exists()

badge_data = (
    '<span class="hl-badge"><span class="hl-dot hl-dot-ok"></span>Data Engine: Connected</span>'
    if data_engine_connected
    else '<span class="hl-badge"><span class="hl-dot hl-dot-bad"></span>Data Engine: Disconnected</span>'
)
badge_schema = (
    '<span class="hl-badge"><span class="hl-dot hl-dot-ok"></span>Schema Validation: Enforced</span>'
    if schema_enforced
    else '<span class="hl-badge"><span class="hl-dot hl-dot-bad"></span>Schema Validation: Unavailable</span>'
)

st.markdown(
    f'<div class="hl-badge-row">{badge_data}{badge_schema}</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="hl-divider"></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Step 1 — Job Description Input
# --------------------------------------------------------------------------

st.markdown('<div class="hl-section-label">Step 1</div>', unsafe_allow_html=True)
st.subheader("Job Description Input")

jd_text = st.text_area(
    "Paste the raw job description below",
    height=200,
    placeholder=(
        "Example: Senior Backend Python Engineer with 4+ years of experience "
        "building production REST API services using Python, FastAPI, SQL/PostgreSQL, "
        "Docker, and AWS. Strong communication and ownership of delivery required."
    ),
    label_visibility="collapsed",
)

run_clicked = st.button("[ Execute Candidate Matching Engine ]", type="primary")

# --------------------------------------------------------------------------
# Pipeline execution
# --------------------------------------------------------------------------

if run_clicked:
    if not jd_text or not jd_text.strip():
        st.warning("Please provide a job description before executing the matching engine.")
    elif not data_engine_connected or not schema_enforced:
        st.error(
            "Data engine disconnected: the candidates file or schema file "
            "could not be found. Upload a dataset or check the repository paths."
        )
    else:
        pipeline_start = time.time()
        num_indexed = 0
        retriever = get_retriever()

        current_signature = (candidates_path, file_signature(candidates_path))
        already_indexed = st.session_state.get("indexed_signature") == current_signature

        try:
            if already_indexed:
                with st.spinner("Reusing existing semantic index for this dataset..."):
                    num_indexed = retriever.collection_point_count()
            else:
                with st.spinner(
                    "Streaming, validating, embedding, and indexing the full "
                    "candidate dataset — this may take a while for very large files..."
                ):
                    candidates_stream = iter_valid_candidates(candidates_path, schema_path)
                    retriever.reset_collection()
                    num_indexed = retriever.index_candidates(
                        candidates_stream, batch_size=int(index_batch_size)
                    )
                if num_indexed > 0:
                    st.session_state["indexed_signature"] = current_signature
        except IngestionError as exc:
            st.error(f"Ingestion failed: {exc}")

        if num_indexed == 0:
            st.error("No valid candidates were available after ingestion/indexing. Aborting run.")
        else:
            with st.spinner("Running semantic retrieval against the job description..."):
                retrieved_pool = retriever.retrieve(jd_text, top_k=int(retrieval_top_k))

            if not retrieved_pool:
                st.error("Semantic retrieval returned no candidates. Aborting run.")
            else:
                with st.spinner("Executing deterministic two-stage reranking..."):
                    ranked = rerank_candidates(retrieved_pool, jd_text)
                    exported_df = export_top_n_csv(
                        ranked, output_path=OUTPUT_CSV_PATH, top_n=TOP_N
                    )

                with st.spinner("Computing evaluation metrics & rendering performance charts..."):
                    metrics = run_evaluation(ranked)

                elapsed = round(time.time() - pipeline_start, 2)

                st.session_state["ranked_df"] = exported_df
                st.session_state["metrics"] = metrics
                st.session_state["pipeline_ran"] = True
                st.session_state["last_run_seconds"] = elapsed
                st.session_state["last_indexed_count"] = num_indexed

                st.success(
                    f"Matching engine executed successfully — {len(exported_df)} candidates "
                    f"ranked from a pool of {num_indexed:,} indexed records ({elapsed}s)."
                )

st.markdown('<div class="hl-divider"></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Step 2 — Analytics & Candidate Output Matrix
# --------------------------------------------------------------------------

st.markdown('<div class="hl-section-label">Step 2</div>', unsafe_allow_html=True)
st.subheader("Analytics & Candidate Output Matrix")

if not st.session_state["pipeline_ran"]:
    st.info("Awaiting Job Description input to execute pipeline analytics...")
else:
    summary_cols = st.columns(4)
    metrics = st.session_state["metrics"]
    summary_cols[0].metric("Candidates Ranked", f"{len(st.session_state['ranked_df']):,}")
    summary_cols[1].metric("MRR", f"{metrics.get('mrr', 0):.3f}")
    summary_cols[2].metric(
        "nDCG@10", f"{metrics.get('ndcg_at_10', metrics.get('ndcg_at_k', 0)):.3f}"
    )
    summary_cols[3].metric("Grounding Proxy", f"{metrics.get('grounding_proxy', 0):.3f}")

    st.write("")

    tab1, tab2 = st.tabs(["[ Candidate Match Matrix ]", "[ System Performance Metrics ]"])

    with tab1:
        raw_df: pd.DataFrame = st.session_state["ranked_df"]
        display_df = raw_df.rename(
            columns={
                "candidate_id": "Candidate",
                "rank": "Rank",
                "score": "Score",
                "reasoning": "Reasoning",
            }
        )
        display_df = display_df[["Candidate", "Rank", "Score", "Reasoning"]]
        display_df = display_df.head(int(display_count))

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Candidate": st.column_config.TextColumn("Candidate", width="medium"),
                "Rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
                "Score": st.column_config.NumberColumn("Score", format="%.3f", width="small"),
                "Reasoning": st.column_config.TextColumn("Reasoning", width="large"),
            },
        )

        st.caption(
            f"Displaying top {min(int(display_count), len(display_df))} of "
            f"{len(raw_df)} exported rows. Full shortlist saved to "
            f"`{OUTPUT_CSV_PATH}`."
        )

    with tab2:
        col1, col2 = st.columns(2)

        with col1:
            try:
                st.image(
                    FIG1_PATH,
                    caption="Retrieval & Ranking Quality Metrics",
                    use_container_width=True,
                )
            except Exception:
                st.warning("Awaiting pipeline execution to render charts.")

        with col2:
            try:
                st.image(
                    FIG2_PATH,
                    caption="Relevancy Score Distribution",
                    use_container_width=True,
                )
            except Exception:
                st.warning("Awaiting pipeline execution to render charts.")

        st.caption(
            f"Figures are written to `{FIG1_PATH}` and `{FIG2_PATH}` on each "
            f"execution and can be pulled directly into presentation decks."
        )
