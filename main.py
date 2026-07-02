"""
main.py
=======

Entry point for the HireLens candidate retrieval and ranking pipeline.

Usage
-----
    python main.py --jd "Looking for a Python backend engineer with 3+ years..."
    python main.py --jd-file path/to/job_description.txt
    python main.py            # uses the built-in default job description

Pipeline stages
---------------
1. Ingestion       : load + validate candidates.jsonl against candidate_schema.json
2. Retrieval       : embed + index candidates into Qdrant, semantic search
3. Ranking         : deterministic two-stage reranking, export top-100 CSV
4. Evaluation       : compute MRR / nDCG / grounding proxy, render PNG charts
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from src.evaluation import run_evaluation
from src.ingestion import IngestionError, get_valid_candidates, iter_valid_candidates
from src.ranking import OUTPUT_CSV_PATH, TOP_N, export_top_n_csv, rerank_candidates
from src.retrieval import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_QDRANT_PATH,
    CandidateRetriever,
)

logger = logging.getLogger("hirelens.main")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

DEFAULT_CANDIDATES_PATH = "data/candidates.jsonl"
DEFAULT_SCHEMA_PATH = "data/candidate_schema.json"
DEFAULT_RETRIEVAL_TOP_K = 200

DEFAULT_JOB_DESCRIPTION = (
    "Senior Backend Python Engineer\n"
    "We are hiring a Senior Backend Python Engineer with 4+ years of "
    "experience building production REST API services using Python, "
    "FastAPI or Django, and SQL/PostgreSQL. Experience with Docker, "
    "AWS, microservices, and CI/CD pipelines is required. Familiarity "
    "with machine learning or data engineering workflows is a plus."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the HireLens candidate retrieval & ranking pipeline."
    )
    parser.add_argument(
        "--jd",
        type=str,
        default=None,
        help="Raw job description text supplied directly on the command line.",
    )
    parser.add_argument(
        "--jd-file",
        type=str,
        default=None,
        help="Path to a text file containing the job description.",
    )
    parser.add_argument(
        "--candidates-path",
        type=str,
        default=DEFAULT_CANDIDATES_PATH,
        help=f"Path to the candidates file — NDJSON/.jsonl (one JSON object "
        f"per line) or a JSON array, auto-detected (default: {DEFAULT_CANDIDATES_PATH})",
    )
    parser.add_argument(
        "--schema-path",
        type=str,
        default=DEFAULT_SCHEMA_PATH,
        help=f"Path to candidate_schema.json (default: {DEFAULT_SCHEMA_PATH})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_RETRIEVAL_TOP_K,
        help=f"Stage 1 semantic retrieval pool size (default: {DEFAULT_RETRIEVAL_TOP_K})",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Optional cap on the number of valid candidates ingested/indexed "
        "(useful for quickly testing against a subset of a 100k-record file).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Embedding/indexing batch size for Qdrant upserts (default: 256).",
    )
    parser.add_argument(
        "--reset-index",
        action="store_true",
        help="Drop and rebuild the Qdrant collection before indexing.",
    )
    return parser.parse_args()


def resolve_job_description(args: argparse.Namespace) -> str:
    if args.jd_file:
        jd_path = Path(args.jd_file)
        if not jd_path.exists():
            logger.error("Job description file not found: %s", jd_path)
            sys.exit(1)
        return jd_path.read_text(encoding="utf-8")

    if args.jd:
        return args.jd

    logger.info("No job description supplied; using the built-in default JD.")
    return DEFAULT_JOB_DESCRIPTION


def run_pipeline(
    job_description: str,
    candidates_path: str = DEFAULT_CANDIDATES_PATH,
    schema_path: str = DEFAULT_SCHEMA_PATH,
    top_k: int = DEFAULT_RETRIEVAL_TOP_K,
    reset_index: bool = False,
    max_candidates: int | None = None,
    batch_size: int = 256,
) -> dict:
    """
    Execute the full HireLens pipeline end-to-end and return a summary
    dictionary of execution results.
    """
    pipeline_start = time.time()
    summary: dict = {}

    # ---------- Stage 0: Ingestion ----------
    logger.info("=== Stage 1/4: Ingestion ===")
    try:
        if max_candidates is not None:
            candidates = get_valid_candidates(
                candidates_path, schema_path, max_candidates=max_candidates
            )
        else:
            # Stream candidates directly into indexing without
            # materializing the full 100k-record list in memory.
            candidates = iter_valid_candidates(candidates_path, schema_path)
    except IngestionError as exc:
        logger.error("Ingestion failed: %s", exc)
        sys.exit(1)

    # ---------- Stage 1: Retrieval ----------
    logger.info("=== Stage 2/4: Semantic Retrieval (Qdrant) ===")
    retriever = CandidateRetriever(
        collection_name=DEFAULT_COLLECTION_NAME,
        qdrant_path=DEFAULT_QDRANT_PATH,
    )

    if reset_index:
        retriever.reset_collection()
        num_indexed = retriever.index_candidates(candidates, batch_size=batch_size)
    else:
        existing_count = retriever.collection_point_count()
        if existing_count > 0:
            logger.info(
                "Reusing existing Qdrant index with %d point(s); skipping "
                "re-embedding. Pass --reset-index to force a full rebuild.",
                existing_count,
            )
            num_indexed = retriever.populate_lookup(candidates)
        else:
            num_indexed = retriever.index_candidates(candidates, batch_size=batch_size)

    summary["num_valid_candidates"] = num_indexed

    if num_indexed == 0:
        logger.error("No valid candidates were indexed. Aborting.")
        sys.exit(1)

    retrieved_pool = retriever.retrieve(job_description, top_k=top_k)
    summary["retrieved_pool_size"] = len(retrieved_pool)

    if not retrieved_pool:
        logger.error("Retrieval returned no candidates. Aborting.")
        sys.exit(1)

    # ---------- Stage 2: Ranking ----------
    logger.info("=== Stage 3/4: Deterministic Reranking ===")
    ranked = rerank_candidates(retrieved_pool, job_description)
    df = export_top_n_csv(ranked, output_path=OUTPUT_CSV_PATH, top_n=TOP_N)
    summary["exported_rows"] = len(df)
    summary["csv_path"] = OUTPUT_CSV_PATH

    # ---------- Stage 3: Evaluation ----------
    logger.info("=== Stage 4/4: Evaluation ===")
    metrics = run_evaluation(ranked)
    summary["metrics"] = metrics

    summary["elapsed_seconds"] = round(time.time() - pipeline_start, 2)
    return summary


def print_execution_summary(summary: dict) -> None:
    print("\n" + "=" * 60)
    print("HireLens Pipeline Execution Summary")
    print("=" * 60)
    print(f"Valid candidates ingested : {summary.get('num_valid_candidates')}")
    print(f"Retrieved pool size       : {summary.get('retrieved_pool_size')}")
    print(f"Exported CSV rows         : {summary.get('exported_rows')}")
    print(f"CSV output path           : {summary.get('csv_path')}")
    metrics = summary.get("metrics", {})
    print(f"MRR                       : {metrics.get('mrr', 0):.4f}")
    for key, value in metrics.items():
        if key.startswith("ndcg_at_"):
            print(f"{key:<26}: {value:.4f}")
    print(f"Grounding proxy           : {metrics.get('grounding_proxy', 0):.4f}")

    fig1_path = metrics.get("fig1_path", "outputs/fig1_retrieval_metrics.png")
    fig2_path = metrics.get("fig2_path", "outputs/fig2_relevancy_distribution.png")
    fig1_ok = Path(fig1_path).exists()
    fig2_ok = Path(fig2_path).exists()
    print(f"Figure 1 (metrics bar)    : {fig1_path} {'[OK]' if fig1_ok else '[MISSING]'}")
    print(f"Figure 2 (score histogram): {fig2_path} {'[OK]' if fig2_ok else '[MISSING]'}")
    print(f"Total elapsed time (s)    : {summary.get('elapsed_seconds')}")
    print("=" * 60 + "\n")


def main() -> None:
    args = parse_args()
    job_description = resolve_job_description(args)

    logger.info("Job description (first 200 chars): %s", job_description[:200])

    summary = run_pipeline(
        job_description=job_description,
        candidates_path=args.candidates_path,
        schema_path=args.schema_path,
        top_k=args.top_k,
        reset_index=args.reset_index,
        max_candidates=args.max_candidates,
        batch_size=args.batch_size,
    )
    print_execution_summary(summary)


if __name__ == "__main__":
    main()
