"""
HireLens
========

A deterministic, production-style candidate retrieval and ranking
system for hiring built for the India Runs Data & AI Challenge.

Modules
-------
ingestion  : Loads and validates candidate records against a JSON schema.
retrieval  : Embeds candidates/job descriptions and performs semantic
             retrieval using Qdrant.
ranking    : Two-stage deterministic re-ranking pipeline producing a
             grounded, explainable top-100 candidate shortlist.
evaluation : Computes retrieval/ranking quality metrics (MRR, nDCG,
             grounding proxy) and renders diagnostic plots.
"""

__version__ = "1.0.0"

__all__ = [
    "ingestion",
    "retrieval",
    "ranking",
    "evaluation",
]
