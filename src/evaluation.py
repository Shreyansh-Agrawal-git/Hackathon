"""
evaluation.py
=============

Computes deterministic retrieval/ranking quality metrics for the
HireLens pipeline and renders diagnostic plots.

Because HireLens operates without external human-labeled relevance
judgments, relevance is derived deterministically from the same
grounded signals used during reranking (skill overlap and experience
fit against the parsed job description). This keeps every metric
fully reproducible and free of any LLM-generated judgment.

Metrics
-------
- MRR (Mean Reciprocal Rank)
- nDCG@k (normalized Discounted Cumulative Gain)
- Grounding/relevancy proxy (fraction of generated reasoning that is
  verifiably consistent with the candidate's own source fields)

Outputs
-------
- outputs/fig1_retrieval_metrics.png
- outputs/fig2_relevancy_distribution.png
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .ranking import RankedCandidate

logger = logging.getLogger("hirelens.evaluation")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

RELEVANCE_SKILL_OVERLAP_THRESHOLD = 0.5
RELEVANCE_EXPERIENCE_FIT_THRESHOLD = 0.75
DEFAULT_NDCG_K = 10

FIG1_PATH = "outputs/fig1_retrieval_metrics.png"
FIG2_PATH = "outputs/fig2_relevancy_distribution.png"


def derive_relevance_labels(ranked: Sequence[RankedCandidate]) -> List[int]:
    """
    Deterministically derive a binary relevance label per ranked
    candidate from grounded signals already computed during reranking.

    A candidate is treated as "relevant" when it shows strong, verified
    alignment with the job description: sufficient skill overlap OR a
    strong experience fit.

    Returns
    -------
    List[int]
        1 for relevant, 0 for not relevant, aligned by index with `ranked`.
    """
    labels: List[int] = []
    for candidate in ranked:
        is_relevant = (
            candidate.skill_overlap_score >= RELEVANCE_SKILL_OVERLAP_THRESHOLD
            or candidate.experience_fit_score >= RELEVANCE_EXPERIENCE_FIT_THRESHOLD
        )
        labels.append(1 if is_relevant else 0)
    return labels


def compute_mrr(relevance_labels: Sequence[int]) -> float:
    """
    Mean Reciprocal Rank for a single ranked list: the reciprocal of
    the rank position (1-indexed) of the first relevant item.

    Returns 0.0 if no relevant item is found.
    """
    for idx, label in enumerate(relevance_labels, start=1):
        if label == 1:
            return 1.0 / idx
    return 0.0


def _dcg(relevance_labels: Sequence[int], k: int) -> float:
    score = 0.0
    for idx, label in enumerate(relevance_labels[:k], start=1):
        score += label / math.log2(idx + 1)
    return score


def compute_ndcg(relevance_labels: Sequence[int], k: int = DEFAULT_NDCG_K) -> float:
    """
    Normalized Discounted Cumulative Gain at rank k.

    Returns 0.0 when there are no relevant items in the ideal ordering.
    """
    actual_dcg = _dcg(relevance_labels, k)
    ideal_labels = sorted(relevance_labels, reverse=True)
    ideal_dcg = _dcg(ideal_labels, k)
    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def compute_grounding_proxy(ranked: Sequence[RankedCandidate]) -> float:
    """
    Deterministic grounding/relevancy proxy: the fraction of candidates
    whose generated reasoning is internally consistent with their own
    verified record fields and computed signals.

    A reasoning string (format: "{title} with {years} yrs; {N} AI core
    skills; response rate {rate}.") is considered "grounded" when:
      - it mentions the candidate's recorded title, and
      - the AI-core-skill count it states matches the count computed
        from the candidate's own skills field, and
      - the response rate it states matches the candidate's own
        recorded recruiter_response_rate (within rounding tolerance).

    Returns
    -------
    float
        Fraction in [0, 1] of grounded reasoning strings.
    """
    if not ranked:
        return 0.0

    grounded_count = 0
    for candidate in ranked:
        reasoning = candidate.reasoning
        title = str(candidate.record.get("title", "")) or "Unspecified Role"
        title_mentioned = title in reasoning

        skill_count_mentioned = f"{candidate.ai_core_skill_count} AI core skills" in reasoning

        response_rate = candidate.recruiter_response_rate
        expected_rate = response_rate if isinstance(response_rate, (int, float)) else 0.0
        rate_mentioned = f"response rate {expected_rate:.2f}." in reasoning

        if title_mentioned and skill_count_mentioned and rate_mentioned:
            grounded_count += 1

    return grounded_count / len(ranked)


def plot_retrieval_metrics(
    mrr: float,
    ndcg: float,
    grounding_proxy: float,
    output_path: str = FIG1_PATH,
) -> None:
    """
    Render and save a bar chart comparing MRR, nDCG@k, and the
    grounding/relevancy proxy. Saved at high DPI with an explicit
    white background so it drops cleanly into slide decks.
    """
    metrics = {
        "MRR": mrr,
        f"nDCG@{DEFAULT_NDCG_K}": ndcg,
        "Grounding Proxy": grounding_proxy,
    }

    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor="white")
    ax.set_facecolor("white")
    bars = ax.bar(
        list(metrics.keys()),
        list(metrics.values()),
        color=["#4C72B0", "#55A868", "#C44E52"],
        width=0.55,
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("HireLens Retrieval & Ranking Quality Metrics", fontsize=14, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    for bar, value in zip(bars, metrics.values()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )
    fig.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    if not output_file.exists() or output_file.stat().st_size == 0:
        raise RuntimeError(f"Failed to write figure to '{output_file}'.")
    logger.info(
        "Saved retrieval metrics figure to '%s' (%d bytes).",
        output_file,
        output_file.stat().st_size,
    )


def plot_relevancy_distribution(
    ranked: Sequence[RankedCandidate],
    output_path: str = FIG2_PATH,
) -> None:
    """
    Render and save a histogram of the final normalized score
    distribution across all reranked candidates, used as a proxy for
    the relevancy distribution of the candidate pool. Saved at high
    DPI with an explicit white background so it drops cleanly into
    slide decks.
    """
    scores = [c.final_score for c in ranked]

    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor="white")
    ax.set_facecolor("white")
    ax.hist(scores, bins=20, color="#4C72B0", edgecolor="black", alpha=0.85)
    ax.set_xlabel("Final Normalized Score", fontsize=12)
    ax.set_ylabel("Number of Candidates", fontsize=12)
    ax.set_title("Distribution of Final Relevancy Scores", fontsize=14, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    if not output_file.exists() or output_file.stat().st_size == 0:
        raise RuntimeError(f"Failed to write figure to '{output_file}'.")
    logger.info(
        "Saved relevancy distribution figure to '%s' (%d bytes).",
        output_file,
        output_file.stat().st_size,
    )


def run_evaluation(ranked: List[RankedCandidate]) -> dict:
    """
    Full evaluation entry point: derive relevance, compute all metrics,
    and render both required figures.

    Returns
    -------
    dict
        Summary of computed metrics.
    """
    if not ranked:
        logger.warning("No ranked candidates supplied for evaluation.")
        relevance_labels: List[int] = []
    else:
        relevance_labels = derive_relevance_labels(ranked)

    mrr = compute_mrr(relevance_labels)
    ndcg = compute_ndcg(relevance_labels, k=DEFAULT_NDCG_K)
    grounding_proxy = compute_grounding_proxy(ranked)

    logger.info(
        "Evaluation results -> MRR: %.4f | nDCG@%d: %.4f | Grounding Proxy: %.4f",
        mrr,
        DEFAULT_NDCG_K,
        ndcg,
        grounding_proxy,
    )

    plot_retrieval_metrics(mrr, ndcg, grounding_proxy)
    plot_relevancy_distribution(ranked)

    for path in (FIG1_PATH, FIG2_PATH):
        if not Path(path).exists():
            raise RuntimeError(f"Expected output figure missing after generation: {path}")
    logger.info("Both evaluation figures confirmed on disk: '%s', '%s'.", FIG1_PATH, FIG2_PATH)

    return {
        "mrr": mrr,
        f"ndcg_at_{DEFAULT_NDCG_K}": ndcg,
        "grounding_proxy": grounding_proxy,
        "num_candidates_evaluated": len(ranked),
        "num_relevant": sum(relevance_labels),
        "fig1_path": FIG1_PATH,
        "fig2_path": FIG2_PATH,
    }
