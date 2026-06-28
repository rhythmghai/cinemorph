"""
Phase 3 — Indexing Pipeline
============================
Reads metadata.jsonl → encodes images + captions with CLIP →
stores embeddings + metadata in ChromaDB.

Architecture
------------
                    metadata.jsonl
                         │
              ┌──────────▼──────────┐
              │  MetadataBuilder    │  stream records
              └──────────┬──────────┘
                         │  chunks of 256 records
              ┌──────────▼──────────────────────────┐
              │  ThreadPoolExecutor (4 workers)      │
              │  ┌──────────┐  ┌──────────┐         │
              │  │ I/O load │  │ I/O load │  ...    │  parallel image loading
              │  └────┬─────┘  └────┬─────┘         │
              └───────┼─────────────┼────────────────┘
                      │             │
              ┌───────▼─────────────▼────────────────┐
              │    CLIPEncoder.encode_images()        │  GPU/MPS batch
              │    CLIPEncoder.encode_texts()         │
              └───────────────────┬───────────────────┘
                                  │  [N, 768] float32
              ┌───────────────────▼───────────────────┐
              │         ChromaDB upsert               │  persistent index
              │  collection: cinemorph_images         │
              │  collection: cinemorph_text           │
              └───────────────────────────────────────┘

Key design choices:
  - Images and text are indexed into SEPARATE ChromaDB collections.
    This lets us do image→image, text→image, or fused queries independently
    and merge results at the retrieval layer.
  - We upsert (not insert) so re-running is safe and idempotent.
  - Embeddings are also cached to a .npy file so you can re-index into a
    fresh Chroma instance without re-running the GPU encoding pass.
  - Chunk-level progress logging every cfg.indexing.log_every records.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator

import chromadb
import numpy as np
from loguru import logger
from tqdm import tqdm

from config import cfg
from clip_rag.embeddings.clip_encoder import CLIPEncoder
from clip_rag.indexing.dataset_loader import ImageRecord, MetadataBuilder


# ── ChromaDB client factory ───────────────────────────────────────────────────

def get_chroma_client() -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client, creating the directory if needed."""
    persist_dir = cfg.chroma.persist_dir
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def get_or_create_collection(
    client: chromadb.ClientAPI,
    name: str,
    metadata: dict | None = None,
) -> chromadb.Collection:
    """Get or create a ChromaDB collection with cosine distance."""
    return client.get_or_create_collection(
        name=name,
        metadata={
            "hnsw:space": cfg.chroma.distance_metric,
            **(metadata or {}),
        },
    )


# ── Indexing pipeline ─────────────────────────────────────────────────────────

class CineMorphIndexer:
    """
    Full indexing pipeline: metadata → CLIP embeddings → ChromaDB.

    Usage
    -----
    >>> indexer = CineMorphIndexer()
    >>> indexer.build_index()              # index everything
    >>> indexer.build_index(limit=1000)    # dev run with subset

    The indexer is also callable as a Kaggle notebook step — set
    limit=None to index the full dataset on the GPU runtime.
    """

    def __init__(self):
        self.encoder = CLIPEncoder()
        self.client = get_chroma_client()
        self.img_collection = get_or_create_collection(
            self.client, cfg.chroma.collection_image,
            metadata={"description": "CLIP image embeddings for CineMorph"}
        )
        self.txt_collection = get_or_create_collection(
            self.client, cfg.chroma.collection_text,
            metadata={"description": "CLIP text (caption) embeddings for CineMorph"}
        )
        logger.info(
            f"ChromaDB collections ready | "
            f"images={self.img_collection.count()} "
            f"texts={self.txt_collection.count()}"
        )

    # ── Main entry point ──────────────────────────────────────────────────────

    def build_index(
        self,
        limit: int | None = None,
        overwrite: bool = cfg.indexing.overwrite,
    ) -> dict:
        """
        Build or update the ChromaDB index.

        Parameters
        ----------
        limit   : index only the first N records (None = all)
        overwrite : if True, drop and recreate collections before indexing

        Returns
        -------
        dict with keys: total_indexed, images_indexed, texts_indexed, elapsed_s
        """
        if overwrite:
            logger.warning("overwrite=True — dropping existing collections")
            self.client.delete_collection(cfg.chroma.collection_image)
            self.client.delete_collection(cfg.chroma.collection_text)
            self.img_collection = get_or_create_collection(
                self.client, cfg.chroma.collection_image
            )
            self.txt_collection = get_or_create_collection(
                self.client, cfg.chroma.collection_text
            )

        t0 = time.perf_counter()
        builder = MetadataBuilder()
        records = self._stream_records(builder, limit)

        total_img = 0
        total_txt = 0

        for chunk in self._chunk_records(records, cfg.indexing.chunk_size):
            img_indexed, txt_indexed = self._index_chunk(chunk)
            total_img += img_indexed
            total_txt += txt_indexed

            if (total_img + total_txt) % cfg.indexing.log_every < cfg.indexing.chunk_size:
                logger.info(
                    f"Progress: {total_img} images, {total_txt} text records indexed"
                )

        elapsed = time.perf_counter() - t0
        stats = {
            "total_indexed": total_img + total_txt,
            "images_indexed": total_img,
            "texts_indexed": total_txt,
            "elapsed_s": round(elapsed, 2),
        }
        logger.success(
            f"Indexing complete in {elapsed:.1f}s | "
            f"{total_img} image embeds, {total_txt} text embeds"
        )
        return stats

    # ── Chunk processing ──────────────────────────────────────────────────────

    def _index_chunk(self, chunk: list[ImageRecord]) -> tuple[int, int]:
        """
        Process one chunk of ImageRecords:
          1. Encode images (GPU/MPS batch)
          2. Encode captions (GPU/MPS batch)
          3. Upsert both into ChromaDB

        Returns (n_images_indexed, n_texts_indexed).
        """
        valid = [r for r in chunk if Path(r.image_path).exists()]
        if not valid:
            return 0, 0

        # ── Image embeddings ─────────────────────────────────────────────────
        img_paths = [r.image_path for r in valid]
        img_embeds = self.encoder.encode_images(img_paths)   # [N, 768]

        img_ids = [r.id for r in valid]
        img_meta = [self._image_metadata(r) for r in valid]
        img_docs = [r.captions[0] if r.captions else "" for r in valid]

        self.img_collection.upsert(
            ids=img_ids,
            embeddings=img_embeds.tolist(),
            metadatas=img_meta,
            documents=img_docs,       # primary caption stored for inspection
        )

        # ── Caption embeddings ───────────────────────────────────────────────
        # Each image can have multiple captions (COCO has up to 5).
        # We create one text record per caption with a compound ID.
        all_txt_ids: list[str] = []
        all_txt_embeds: list[list[float]] = []
        all_txt_meta: list[dict] = []
        all_txt_docs: list[str] = []

        flat_texts: list[str] = []
        flat_refs: list[tuple[str, int, str]] = []   # (record_id, cap_idx, caption)

        for r in valid:
            for cap_idx, caption in enumerate(r.captions):
                flat_texts.append(caption)
                flat_refs.append((r.id, cap_idx, caption))

        if flat_texts:
            txt_embeds = self.encoder.encode_texts(flat_texts)   # [M, 768]
            for embed, (rec_id, cap_idx, caption) in zip(txt_embeds, flat_refs):
                all_txt_ids.append(f"{rec_id}_cap{cap_idx}")
                all_txt_embeds.append(embed.tolist())
                all_txt_meta.append({"image_id": rec_id, "caption_index": cap_idx})
                all_txt_docs.append(caption)

            self.txt_collection.upsert(
                ids=all_txt_ids,
                embeddings=all_txt_embeds,
                metadatas=all_txt_meta,
                documents=all_txt_docs,
            )

        return len(valid), len(all_txt_ids)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _image_metadata(r: ImageRecord) -> dict:
        """Build the ChromaDB metadata dict for an image record."""
        meta = {
            "source": r.source,
            "image_path": r.image_path,
            "split": r.split,
            "n_captions": len(r.captions),
        }
        if r.style:
            meta["style"] = r.style
        return meta

    @staticmethod
    def _stream_records(
        builder: MetadataBuilder, limit: int | None
    ) -> Iterator[ImageRecord]:
        for i, record in enumerate(builder.iter_metadata()):
            if limit is not None and i >= limit:
                break
            yield record

    @staticmethod
    def _chunk_records(
        records: Iterator[ImageRecord], size: int
    ) -> Iterator[list[ImageRecord]]:
        chunk: list[ImageRecord] = []
        for record in records:
            chunk.append(record)
            if len(chunk) >= size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    # ── Inspection utilities ──────────────────────────────────────────────────

    def stats(self) -> dict:
        """Return current collection sizes."""
        return {
            "image_collection": self.img_collection.count(),
            "text_collection": self.txt_collection.count(),
            "chroma_dir": str(cfg.chroma.persist_dir),
        }

    def peek(self, n: int = 3) -> dict:
        """Return first n records from each collection (for debugging)."""
        return {
            "images": self.img_collection.peek(limit=n),
            "texts": self.txt_collection.peek(limit=n),
        }
