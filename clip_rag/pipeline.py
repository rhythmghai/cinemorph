"""
CLIP RAG Pipeline — Public Facade
===================================
Single import point for everything downstream (agents, UI, tests).

    from clip_rag.pipeline import CineMorphRAG

    rag = CineMorphRAG()
    rag.build_index(limit=500)          # first run or re-index
    results = rag.retrieve("a lone samurai at dusk", top_k=5)
    for r in results:
        print(r.rank, r.score, r.image_path)

The pipeline is lazy: the index is not loaded until first retrieve() call,
so importing this module is cheap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from loguru import logger

from clip_rag.indexing.dataset_loader import MetadataBuilder
from clip_rag.indexing.indexer import CineMorphIndexer
from clip_rag.retrieval.retriever import CineMorphRetriever, RetrievalResult
from clip_rag.embeddings.clip_encoder import ImageInput
from config import cfg


class CineMorphRAG:
    """
    Unified CLIP RAG interface.

    Lifecycle
    ---------
    1. Instantiate once (loads CLIP model, connects to ChromaDB).
    2. Call build_metadata() + build_index() on first run.
    3. Call retrieve() or retrieve_mixed() at query time.

    The indexer and retriever share the same ChromaDB client so there's
    no double-loading of the persistent index.
    """

    def __init__(self):
        self._indexer: Optional[CineMorphIndexer] = None
        self._retriever: Optional[CineMorphRetriever] = None

    # ── Lazy accessors ────────────────────────────────────────────────────────

    @property
    def indexer(self) -> CineMorphIndexer:
        if self._indexer is None:
            self._indexer = CineMorphIndexer()
        return self._indexer

    @property
    def retriever(self) -> CineMorphRetriever:
        if self._retriever is None:
            self._retriever = CineMorphRetriever()
        return self._retriever

    # ── Setup ─────────────────────────────────────────────────────────────────

    def build_metadata(self, overwrite: bool = False) -> int:
        """
        Build metadata.jsonl from COCO / MovieNet / WikiArt.
        Returns number of records written.
        """
        builder = MetadataBuilder(overwrite=overwrite)
        return builder.build()

    def build_index(
        self, limit: int | None = None, overwrite: bool = False
    ) -> dict:
        """
        Encode images + captions with CLIP and store in ChromaDB.
        Safe to re-run (upsert semantics). Returns indexing stats dict.
        """
        logger.info(f"Building index (limit={limit}, overwrite={overwrite})")
        return self.indexer.build_index(limit=limit, overwrite=overwrite)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        text: str | None = None,
        image: ImageInput | None = None,
        top_k: int = cfg.chroma.rerank_top_k,
        style_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve the top-k most relevant (and diverse) cinematic references.

        Examples
        --------
        >>> results = rag.retrieve("a noir detective in the rain")
        >>> results = rag.retrieve(image="my_reference.jpg")
        >>> results = rag.retrieve("samurai at sunset", style_filter="ukiyo_e")
        """
        return self.retriever.query(
            text=text,
            image=image,
            top_k=top_k,
            style_filter=style_filter,
            source_filter=source_filter,
        )

    def retrieve_for_scene(self, scene_description: str) -> list[dict]:
        """
        High-level helper used by the Scene Decomposer agent.
        Returns plain dicts (JSON-serialisable) for LangGraph state.
        """
        results = self.retrieve(text=scene_description)
        return [r.to_dict() for r in results]

    # ── Inspection ────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        """Return index stats."""
        return self.indexer.stats()

    def is_indexed(self) -> bool:
        """True if the image collection has at least one record."""
        return self.indexer.img_collection.count() > 0
