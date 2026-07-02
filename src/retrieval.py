"""
retrieval.py
============

Stage 1 of the HireLens pipeline: semantic retrieval.

Responsibilities
-----------------
- Build a text representation for each candidate from verified
  source fields (profile, skills, career history, education).
- Embed candidates and job descriptions with sentence-transformers.
- Create/populate a Qdrant collection (local, on-disk, no external
  server required).
- Index candidates in batches so 100k+ candidate datasets can be
  embedded and upserted without unbounded memory growth.
- Retrieve a manageable candidate pool for a given job description
  to be handed off to the deterministic reranking stage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("hirelens.retrieval")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "hirelens_candidates"
DEFAULT_QDRANT_PATH = "./qdrant_storage"
DEFAULT_INDEX_BATCH_SIZE = 256

# Fields kept in the Qdrant payload itself (kept slim — the full
# normalized record, including the original nested `raw` payload, is
# kept in the in-process candidate lookup instead, to avoid bloating
# on-disk Qdrant storage at 100k+ scale).
_PAYLOAD_FIELDS = (
    "candidate_id",
    "name",
    "title",
    "headline",
    "location",
    "current_company",
    "experience_years",
    "skills",
)


@dataclass
class RetrievedCandidate:
    """A single candidate returned from Stage 1 semantic retrieval."""

    candidate_id: str
    semantic_score: float
    record: Dict[str, Any] = field(default_factory=dict)


def _chunked(iterable: Iterable[Any], size: int) -> Iterator[List[Any]]:
    """Yield successive chunks (lists) of `size` items from `iterable`."""
    chunk: List[Any] = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def build_candidate_text(record: Dict[str, Any]) -> str:
    """
    Build a single deterministic text representation of a candidate
    used for embedding. Only verified source fields are concatenated.
    """
    parts: List[str] = []

    title = record.get("title", "")
    headline = record.get("headline", "")
    if title:
        parts.append(f"Title: {title}")
    if headline and headline.lower() != title.lower():
        parts.append(f"Headline: {headline}")

    current_company = record.get("current_company", "")
    current_industry = record.get("current_industry", "")
    if current_company:
        company_bit = f"Current employer: {current_company}"
        if current_industry:
            company_bit += f" ({current_industry})"
        parts.append(company_bit)

    skills = record.get("skills", [])
    if skills:
        parts.append("Skills: " + ", ".join(skills))

    experience_years = record.get("experience_years", 0)
    parts.append(f"Experience: {experience_years} years")

    summary = record.get("summary", "")
    if summary:
        parts.append(f"Summary: {summary}")

    career_history = record.get("career_history", [])
    if career_history:
        history_bits = []
        for entry in career_history[:2]:  # most recent roles only
            entry_title = entry.get("title", "")
            entry_company = entry.get("company", "")
            description = entry.get("description", "")
            bit = f"{entry_title} at {entry_company}".strip()
            if description:
                bit += f": {description}"
            if bit.strip(": "):
                history_bits.append(bit)
        if history_bits:
            parts.append("Recent roles: " + " | ".join(history_bits))

    education = record.get("education", [])
    if education:
        edu_strings = []
        for edu in education:
            if isinstance(edu, dict):
                degree = edu.get("degree", "")
                field_of_study = edu.get("field_of_study", "")
                institution = edu.get("institution", "")
                bit = degree
                if field_of_study:
                    bit += f" in {field_of_study}"
                if institution:
                    bit += f" from {institution}"
                edu_strings.append(bit.strip())
            else:
                edu_strings.append(str(edu))
        if edu_strings:
            parts.append("Education: " + "; ".join(e for e in edu_strings if e))

    return ". ".join(p for p in parts if p and p.strip())


class CandidateRetriever:
    """
    Encapsulates embedding model + Qdrant collection lifecycle for
    candidate indexing and semantic retrieval.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        qdrant_path: Optional[str] = DEFAULT_QDRANT_PATH,
        qdrant_url: Optional[str] = None,
    ) -> None:
        """
        Parameters
        ----------
        model_name : str
            sentence-transformers model identifier.
        collection_name : str
            Qdrant collection name to create/use.
        qdrant_path : Optional[str]
            Local on-disk path for an embedded Qdrant instance. Used
            when qdrant_url is not supplied. This keeps the project
            fully runnable without a separate Qdrant server.
        qdrant_url : Optional[str]
            If supplied, connect to a remote/standalone Qdrant server
            instead of using an embedded local instance.
        """
        logger.info("Loading sentence-transformers model '%s'...", model_name)
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.collection_name = collection_name

        if qdrant_url:
            logger.info("Connecting to remote Qdrant at '%s'", qdrant_url)
            self.client = QdrantClient(url=qdrant_url)
        else:
            logger.info("Using embedded local Qdrant store at '%s'", qdrant_path)
            self.client = QdrantClient(path=qdrant_path)

        self._candidate_lookup: Dict[str, Dict[str, Any]] = {}
        self._next_point_id = 0

    def ensure_collection(self) -> None:
        """Create the Qdrant collection if it does not already exist."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            logger.info("Collection '%s' already exists.", self.collection_name)
            return

        logger.info(
            "Creating Qdrant collection '%s' (dim=%d).",
            self.collection_name,
            self.embedding_dim,
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=qmodels.VectorParams(
                size=self.embedding_dim,
                distance=qmodels.Distance.COSINE,
            ),
        )

    def collection_point_count(self) -> int:
        """
        Return the number of points currently stored in the Qdrant
        collection, or 0 if the collection does not exist. Used to
        detect whether a prior run already indexed this data, so a
        fresh run can skip re-embedding/re-upserting everything.
        """
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            return 0
        info = self.client.get_collection(self.collection_name)
        return int(info.points_count or 0)

    def populate_lookup(self, candidates: Iterable[Dict[str, Any]]) -> int:
        """
        Populate the in-memory candidate_id -> full record lookup table
        WITHOUT embedding or upserting anything into Qdrant. Used when
        an existing Qdrant index is being reused across runs/processes:
        the vectors are already there on disk, but a fresh Python
        process has an empty in-memory lookup, and retrieve() needs the
        full normalized record (skills, career history, redrob signals,
        etc.) for accurate downstream scoring/reasoning — not just the
        slim fields stored in the Qdrant payload itself.

        Parameters
        ----------
        candidates : Iterable[Dict[str, Any]]
            Validated, normalized candidate records (list or generator).

        Returns
        -------
        int
            Number of candidates added to the lookup.
        """
        count = 0
        for candidate in candidates:
            candidate_id = str(candidate.get("candidate_id", f"record_{count}"))
            self._candidate_lookup[candidate_id] = candidate
            count += 1
        return count

    def _index_batch(self, batch: List[Dict[str, Any]]) -> int:
        """Embed and upsert a single batch of candidate records."""
        if not batch:
            return 0

        texts = [build_candidate_text(c) for c in batch]
        vectors = self.model.encode(
            texts, show_progress_bar=False, normalize_embeddings=True
        )

        points: List[qmodels.PointStruct] = []
        for candidate, vector in zip(batch, vectors):
            candidate_id = str(
                candidate.get("candidate_id", f"record_{self._next_point_id}")
            )
            self._candidate_lookup[candidate_id] = candidate

            payload = {
                field_name: candidate.get(field_name)
                for field_name in _PAYLOAD_FIELDS
                if field_name in candidate
            }
            payload["candidate_id"] = candidate_id

            points.append(
                qmodels.PointStruct(
                    id=self._next_point_id,
                    vector=vector.tolist(),
                    payload=payload,
                )
            )
            self._next_point_id += 1

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def index_candidates(
        self,
        candidates: Iterable[Dict[str, Any]],
        batch_size: int = DEFAULT_INDEX_BATCH_SIZE,
    ) -> int:
        """
        Embed and upsert candidate records into the Qdrant collection
        in batches, so this works equally well for a small sample
        list or a generator streaming 100k+ records.

        Parameters
        ----------
        candidates : Iterable[Dict[str, Any]]
            Validated, normalized candidate records (list or generator).
        batch_size : int
            Number of candidates embedded/upserted per batch.

        Returns
        -------
        int
            Total number of candidates indexed.
        """
        self.ensure_collection()

        total_indexed = 0
        for batch_num, batch in enumerate(_chunked(candidates, batch_size), start=1):
            count = self._index_batch(batch)
            total_indexed += count
            logger.info(
                "Indexed batch %d (%d candidate(s)); running total: %d",
                batch_num,
                count,
                total_indexed,
            )

        if total_indexed == 0:
            logger.warning("No candidates supplied for indexing.")
        else:
            logger.info("Finished indexing %d candidate(s) into Qdrant.", total_indexed)

        return total_indexed

    def retrieve(
        self,
        job_description: str,
        top_k: int = 200,
    ) -> List[RetrievedCandidate]:
        """
        Retrieve the most semantically similar candidates for a job
        description.

        Parameters
        ----------
        job_description : str
            Raw job description text.
        top_k : int
            Maximum number of candidates to retrieve. This is the
            "manageable pool" handed off to Stage 2 reranking.

        Returns
        -------
        List[RetrievedCandidate]
            Candidates sorted by descending semantic similarity score.
        """
        if not job_description or not job_description.strip():
            logger.warning("Empty job description supplied to retrieve().")
            return []

        logger.info("Embedding job description for retrieval...")
        query_vector = self.model.encode(
            job_description, normalize_embeddings=True
        ).tolist()

        logger.info(
            "Querying Qdrant collection '%s' (top_k=%d)...",
            self.collection_name,
            top_k,
        )

        # qdrant-client >= 1.10 removed the legacy search() method in favor
        # of query_points(). Support both so this works across client
        # versions without requiring an exact pin.
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
            )
            hits = response.points
        else:
            hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
            )

        results: List[RetrievedCandidate] = []
        for hit in hits:
            payload = hit.payload or {}
            candidate_id = str(payload.get("candidate_id", hit.id))
            record = self._candidate_lookup.get(candidate_id, payload)
            results.append(
                RetrievedCandidate(
                    candidate_id=candidate_id,
                    semantic_score=float(hit.score),
                    record=record,
                )
            )

        logger.info("Retrieved %d candidate(s) from Qdrant.", len(results))
        return results

    def reset_collection(self) -> None:
        """Delete and recreate the collection (useful for clean re-runs)."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            logger.info("Deleting existing collection '%s'.", self.collection_name)
            self.client.delete_collection(self.collection_name)
        self._candidate_lookup.clear()
        self._next_point_id = 0
        self.ensure_collection()
