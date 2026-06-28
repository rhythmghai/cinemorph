"""
Phase 4 — Retrieval Engine
===========================
Handles query-time retrieval from ChromaDB with:
  1. Multimodal query fusion (text + image → single CLIP vector)
  2. Parallel search across image and text collections
  3. Score merging and deduplication
  4. MMR (Maximal Marginal Relevance) re-ranking for diversity

Why MMR?
--------
Pure nearest-neighbour retrieval clusters around the same visual concept.
For storyboard generation we want diverse cinematic references.
MMR balances relevance against intra-result diversity:

  MMR(d) = λ · sim(q, d) − (1−λ) · max_{r ∈ S} sim(d, r)

where S is the set of already-selected results. λ=1 → pure relevance,
λ=0 → pure diversity. Default λ=0.7 (slightly relevance-biased).

Returns
-------
RetrievalResult objects with:
  - image_path, record_id, score (float 0-1)
  - captions, style, source
  - rank (final position after MMR)
"""

from __future__ import annotations

import heapq
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import chromadb
import numpy as np
from loguru import logger

from config import cfg
from clip_rag.embeddings.clip_encoder import CLIPEncoder, ImageInput
from clip_rag.indexing.indexer import get_chroma_client, get_or_create_collection


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    record_id: str
    image_path: str
    score: float                       # cosine similarity to query (0–1)
    captions: list[str] = field(default_factory=list)
    style: Optional[str] = None
    source: str = "unknown"
    rank: int = 0                      # assigned after MMR re-ranking

    @property
    def embedding(self) -> Optional[np.ndarray]:
        """Lazy-loaded embedding for MMR computation."""
        return self._embedding if hasattr(self, "_embedding") else None

    def attach_embedding(self, emb: np.ndarray) -> "RetrievalResult":
        self._embedding = emb
        return self

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "record_id": self.record_id,
            "image_path": self.image_path,
            "score": round(self.score, 4),
            "captions": self.captions,
            "style": self.style,
            "source": self.source,
        }


# ── MMR re-ranker ─────────────────────────────────────────────────────────────

class MMRRanker:
    """
    Maximal Marginal Relevance re-ranking.

    Operates on RetrievalResult objects that have embeddings attached.
    Returns top-k results selected greedily to maximise diversity.
    """

    def __init__(self, lambda_: float = cfg.retrieval.mmr_lambda):
        self.lambda_ = lambda_

    def rerank(
        self,
        query_emb: np.ndarray,
        candidates: list[RetrievalResult],
        top_k: int = cfg.chroma.rerank_top_k,
    ) -> list[RetrievalResult]:
        """
        Greedy MMR selection.

        Parameters
        ----------
        query_emb  : [D] normalised query embedding
        candidates : list of RetrievalResult with .embedding attached
        top_k      : number of results to return

        Returns
        -------
        List of top_k RetrievalResult with .rank set.
        """
        if not candidates:
            return []

        # Stack embeddings [N, D]
        embs = np.stack([r._embedding for r in candidates])    # [N, D]
        rel_scores = embs @ query_emb                          # [N] relevance

        selected_indices: list[int] = []
        remaining = list(range(len(candidates)))

        for rank in range(min(top_k, len(candidates))):
            best_idx = None
            best_score = float("-inf")

            for i in remaining:
                relevance = rel_scores[i]

                if not selected_indices:
                    redundancy = 0.0
                else:
                    # Max similarity to any already-selected result
                    sel_embs = embs[selected_indices]          # [S, D]
                    sims = sel_embs @ embs[i]                  # [S]
                    redundancy = float(np.max(sims))

                mmr_score = (
                    self.lambda_ * relevance
                    - (1 - self.lambda_) * redundancy
                )

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            if best_idx is None:
                break

            selected_indices.append(best_idx)
            remaining.remove(best_idx)

        results = []
        for rank, idx in enumerate(selected_indices):
            r = candidates[idx]
            r.rank = rank + 1
            results.append(r)

        return results


# ── Main retriever ────────────────────────────────────────────────────────────

class CineMorphRetriever:
    """
    Multimodal retriever for the CineMorph CLIP RAG pipeline.

    Supports three query modes:
      - text-only   : query("a dark rainy street in noir style")
      - image-only  : query(image="reference_frame.jpg")
      - mixed       : query("noir street", image="reference.jpg")

    Internally:
      1. Fuses text + image into a single CLIP vector (weighted sum)
      2. Searches image_collection + text_collection in parallel threads
      3. Merges and deduplicates results by record_id
      4. Re-ranks with MMR for visual diversity
      5. Returns top-k RetrievalResult objects

    Usage
    -----
    >>> retriever = CineMorphRetriever()
    >>> results = retriever.query("a lone samurai at dusk")
    >>> for r in results:
    ...     print(r.rank, r.score, r.image_path)
    """

    def __init__(self):
        self.encoder = CLIPEncoder()
        self.mmr = MMRRanker()
        self.client = get_chroma_client()
        self.img_col = get_or_create_collection(self.client, cfg.chroma.collection_image)
        self.txt_col = get_or_create_collection(self.client, cfg.chroma.collection_text)
        logger.info(
            f"CineMorphRetriever ready | "
            f"img_index={self.img_col.count()} txt_index={self.txt_col.count()}"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def query(
        self,
        text: str | None = None,
        image: ImageInput | None = None,
        top_k: int = cfg.chroma.rerank_top_k,
        style_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve cinematic references matching the query.

        Parameters
        ----------
        text          : text description of the scene
        image         : reference image (path, PIL, or None)
        top_k         : number of results after MMR re-ranking
        style_filter  : restrict to a WikiArt style (e.g. "noir", "anime")
        source_filter : restrict to "coco", "movienet", or "wikiart"

        Returns
        -------
        List of RetrievalResult sorted by MMR rank.
        """
        if text is None and image is None:
            raise ValueError("At least one of text or image must be provided")

        # 1. Build query embedding
        query_emb = self.encoder.encode_mixed(text=text, image=image)   # [D]

        # 2. Build ChromaDB where-filter
        where = self._build_where_filter(style_filter, source_filter)

        # 3. Fetch candidates from both collections in parallel
        candidates = self._parallel_search(
            query_emb, where, n_candidates=cfg.retrieval.mmr_candidates
        )

        if not candidates:
            logger.warning("No candidates found for query")
            return []

        # 4. MMR re-ranking
        results = self.mmr.rerank(query_emb, candidates, top_k=top_k)

        logger.info(
            f"Query returned {len(results)} results | "
            f"text='{text[:40] if text else None}' style={style_filter}"
        )
        return results

    def query_by_image_id(
        self, record_id: str, top_k: int = cfg.chroma.rerank_top_k
    ) -> list[RetrievalResult]:
        """Find visually similar images to a record already in the index."""
        result = self.img_col.get(ids=[record_id], include=["embeddings"])
        if not result["embeddings"]:
            raise KeyError(f"Record '{record_id}' not found in image collection")
        emb = np.array(result["embeddings"][0], dtype=np.float32)
        candidates = self._search_collection(
            self.img_col, emb, n=cfg.retrieval.mmr_candidates, where=None
        )
        return self.mmr.rerank(emb, candidates, top_k=top_k)

    # ── Internal search ───────────────────────────────────────────────────────

    def _parallel_search(
        self,
        query_emb: np.ndarray,
        where: dict | None,
        n_candidates: int,
    ) -> list[RetrievalResult]:
        """
        Search image and text collections in parallel threads,
        merge results, deduplicate by record_id (keep highest score).
        """
        with ThreadPoolExecutor(max_workers=2) as executor:
            fut_img = executor.submit(
                self._search_collection, self.img_col, query_emb, n_candidates, where
            )
            fut_txt = executor.submit(
                self._search_text_collection, query_emb, n_candidates, where
            )

            img_results = fut_img.result()
            txt_results = fut_txt.result()

        # Merge by record_id: keep highest-scoring version
        merged: dict[str, RetrievalResult] = {}
        for r in img_results + txt_results:
            if r.record_id not in merged or r.score > merged[r.record_id].score:
                merged[r.record_id] = r

        return list(merged.values())

    def _search_collection(
        self,
        collection: chromadb.Collection,
        query_emb: np.ndarray,
        n: int,
        where: dict | None,
    ) -> list[RetrievalResult]:
        """Run a Chroma query and convert results to RetrievalResult objects."""
        kwargs: dict = dict(
            query_embeddings=[query_emb.tolist()],
            n_results=min(n, max(collection.count(), 1)),
            include=["metadatas", "documents", "distances", "embeddings"],
        )
        if where:
            kwargs["where"] = where

        try:
            res = collection.query(**kwargs)
        except Exception as e:
            logger.warning(f"Chroma query failed: {e}")
            return []

        results = []
        ids = res["ids"][0]
        metas = res["metadatas"][0]
        docs = res["documents"][0]
        dists = res["distances"][0]
        embs = res["embeddings"][0]

        for rec_id, meta, doc, dist, emb in zip(ids, metas, docs, dists, embs):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score [0, 1]
            score = 1.0 - (dist / 2.0)

            # For image collection, image_path is in metadata
            # For text collection, we'll patch it in _search_text_collection
            r = RetrievalResult(
                record_id=rec_id,
                image_path=meta.get("image_path", ""),
                score=score,
                captions=[doc] if doc else [],
                style=meta.get("style"),
                source=meta.get("source", "unknown"),
            )
            r.attach_embedding(np.array(emb, dtype=np.float32))
            results.append(r)

        return results

    def _search_text_collection(
        self,
        query_emb: np.ndarray,
        n: int,
        where: dict | None,
    ) -> list[RetrievalResult]:
        """
        Search text collection and resolve image_path from image collection.
        Text collection IDs are `{record_id}_cap{n}` — we strip the suffix.
        """
        results = self._search_collection(self.txt_col, query_emb, n, where)

        # Patch record_id and image_path by looking up in image collection
        image_ids = [r.record_id.rsplit("_cap", 1)[0] for r in results]
        if not image_ids:
            return []

        try:
            img_data = self.img_col.get(
                ids=list(set(image_ids)),
                include=["metadatas", "embeddings"],
            )
            id_to_meta = dict(zip(img_data["ids"], img_data["metadatas"]))
            id_to_emb = dict(zip(img_data["ids"], img_data["embeddings"]))
        except Exception:
            id_to_meta = {}
            id_to_emb = {}

        patched = []
        for r in results:
            real_id = r.record_id.rsplit("_cap", 1)[0]
            meta = id_to_meta.get(real_id, {})
            r.record_id = real_id
            r.image_path = meta.get("image_path", "")
            r.source = meta.get("source", r.source)
            r.style = meta.get("style", r.style)
            if real_id in id_to_emb:
                r.attach_embedding(np.array(id_to_emb[real_id], dtype=np.float32))
            patched.append(r)

        return patched

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_where_filter(
        style: str | None, source: str | None
    ) -> dict | None:
        """Build a ChromaDB metadata where-filter dict."""
        conditions = []
        if style:
            conditions.append({"style": {"$eq": style}})
        if source:
            conditions.append({"source": {"$eq": source}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}
