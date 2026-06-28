"""
Tests — CLIP RAG Pipeline
==========================
Run with:  pytest tests/test_clip_rag.py -v

Tests are split into:
  - Unit tests  : pure Python, no GPU, no ChromaDB (fully mocked)
  - Integration : requires ChromaDB on disk + CLIP model loaded
                  (skipped in CI if CINEMORPH_SKIP_INTEGRATION=1)

Design: we mock CLIPEncoder to return deterministic random embeddings
so tests don't require a GPU and run fast in CI.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_random_embed(n: int = 1, dim: int = 768) -> np.ndarray:
    """Return L2-normalised random embeddings."""
    emb = np.random.randn(n, dim).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb


@pytest.fixture
def tmp_image(tmp_path: Path) -> Path:
    """Create a tiny synthetic RGB JPEG for I/O tests."""
    img_path = tmp_path / "test_frame.jpg"
    Image.new("RGB", (224, 224), color=(120, 60, 200)).save(img_path)
    return img_path


@pytest.fixture
def tmp_metadata_jsonl(tmp_path: Path, tmp_image: Path) -> Path:
    """Create a minimal metadata.jsonl with 3 records."""
    meta_path = tmp_path / "metadata.jsonl"
    records = [
        {
            "id": f"coco_{i:012d}",
            "source": "coco",
            "image_path": str(tmp_image),
            "captions": [f"a test caption number {i}", f"another caption {i}"],
            "style": None,
            "split": "val",
        }
        for i in range(3)
    ]
    with open(meta_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return meta_path


# ── Unit: CLIPEncoder ─────────────────────────────────────────────────────────

class TestCLIPEncoder:
    """Tests that don't require a real CLIP model."""

    def test_cosine_similarity_identical(self):
        from clip_rag.embeddings.clip_encoder import CLIPEncoder
        a = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        sim = CLIPEncoder.cosine_similarity(a, a)
        assert float(sim) == pytest.approx(1.0, abs=1e-5)

    def test_cosine_similarity_orthogonal(self):
        from clip_rag.embeddings.clip_encoder import CLIPEncoder
        a = np.array([[1.0, 0.0]], dtype=np.float32)
        b = np.array([[0.0, 1.0]], dtype=np.float32)
        sim = CLIPEncoder.cosine_similarity(a, b)
        assert float(sim) == pytest.approx(0.0, abs=1e-5)

    def test_encode_mixed_text_only(self):
        """encode_mixed with text only should return a normalised vector."""
        from clip_rag.embeddings.clip_encoder import CLIPEncoder
        encoder = MagicMock(spec=CLIPEncoder)
        txt_emb = make_random_embed(1)[0]
        encoder.encode_texts.return_value = txt_emb[np.newaxis]
        encoder.encode_images.return_value = make_random_embed(1)

        # Call the real method on the mock instance
        result = CLIPEncoder.encode_mixed(
            encoder, text="a rainy street"
        )
        norm = np.linalg.norm(result)
        assert norm == pytest.approx(1.0, abs=1e-5)

    def test_batchify(self):
        from clip_rag.embeddings.clip_encoder import CLIPEncoder
        enc = object.__new__(CLIPEncoder)   # skip __init__
        enc.batch_size = 3
        items = list(range(10))
        batches = enc._batchify(items, size=3)
        assert len(batches) == 4
        assert batches[-1] == [9]


# ── Unit: MMR Ranker ──────────────────────────────────────────────────────────

class TestMMRRanker:
    def _make_candidates(self, n: int, dim: int = 768):
        from clip_rag.retrieval.retriever import RetrievalResult
        embs = make_random_embed(n, dim)
        results = []
        for i in range(n):
            r = RetrievalResult(
                record_id=f"img_{i:04d}",
                image_path=f"/fake/path/{i}.jpg",
                score=float(embs[i] @ embs[0]),   # similarity to first
            )
            r.attach_embedding(embs[i])
            results.append(r)
        return results, embs[0]  # candidates, query_emb

    def test_mmr_returns_top_k(self):
        from clip_rag.retrieval.retriever import MMRRanker
        ranker = MMRRanker(lambda_=0.7)
        candidates, query_emb = self._make_candidates(20)
        results = ranker.rerank(query_emb, candidates, top_k=5)
        assert len(results) == 5

    def test_mmr_ranks_are_sequential(self):
        from clip_rag.retrieval.retriever import MMRRanker
        ranker = MMRRanker(lambda_=0.7)
        candidates, query_emb = self._make_candidates(10)
        results = ranker.rerank(query_emb, candidates, top_k=5)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(results) + 1))

    def test_mmr_empty_input(self):
        from clip_rag.retrieval.retriever import MMRRanker
        ranker = MMRRanker()
        query = make_random_embed(1)[0]
        assert ranker.rerank(query, [], top_k=5) == []

    def test_mmr_pure_relevance(self):
        """lambda=1.0 should return the top-k by raw score (no diversity)."""
        from clip_rag.retrieval.retriever import MMRRanker, RetrievalResult
        ranker = MMRRanker(lambda_=1.0)
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        # Construct embeddings with known similarities
        embs = np.array([
            [1.0, 0.0, 0.0],   # sim=1.0
            [0.9, 0.1, 0.0],   # sim=0.9 (normalised below)
            [0.5, 0.5, 0.0],   # sim~0.71
        ], dtype=np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)

        candidates = []
        for i, e in enumerate(embs):
            r = RetrievalResult(f"id_{i}", f"/img/{i}.jpg", float(e @ query))
            r.attach_embedding(e)
            candidates.append(r)

        results = ranker.rerank(query, candidates, top_k=3)
        # With lambda=1 the best similarity should be first
        assert results[0].record_id == "id_0"


# ── Unit: DatasetLoader ───────────────────────────────────────────────────────

class TestImageRecord:
    def test_roundtrip_serialisation(self):
        from clip_rag.indexing.dataset_loader import ImageRecord
        r = ImageRecord(
            id="coco_000000001234",
            source="coco",
            image_path="/data/img.jpg",
            captions=["a cat", "feline animal"],
            style=None,
            split="val",
        )
        d = r.to_dict()
        r2 = ImageRecord.from_dict(d)
        assert r2.id == r.id
        assert r2.captions == r.captions

    def test_metadata_builder_streams(self, tmp_metadata_jsonl: Path):
        """MetadataBuilder.iter_metadata streams records from JSONL."""
        from clip_rag.indexing.dataset_loader import MetadataBuilder
        builder = MetadataBuilder(output_path=tmp_metadata_jsonl)
        records = list(builder.iter_metadata())
        assert len(records) == 3
        assert all(r.source == "coco" for r in records)


# ── Integration: full pipeline (skippable) ────────────────────────────────────

SKIP_INTEGRATION = os.environ.get("CINEMORPH_SKIP_INTEGRATION", "1") == "1"


@pytest.mark.skipif(SKIP_INTEGRATION, reason="Integration tests skipped (set CINEMORPH_SKIP_INTEGRATION=0 to run)")
class TestIntegrationIndexAndRetrieve:
    """
    Full end-to-end: index 3 synthetic images → retrieve by text query.
    Requires CLIP model download (~1.7GB for ViT-L/14) and GPU/MPS.
    Run locally:  CINEMORPH_SKIP_INTEGRATION=0 pytest tests/test_clip_rag.py -v -k integration
    """

    def test_index_and_retrieve(self, tmp_path: Path, tmp_image: Path, tmp_metadata_jsonl: Path):
        import chromadb
        from config import cfg
        from clip_rag.pipeline import CineMorphRAG

        # Redirect paths to tmp
        cfg.chroma.persist_dir = tmp_path / "chroma"
        cfg.dataset.metadata_path = tmp_metadata_jsonl

        rag = CineMorphRAG()
        stats = rag.build_index(limit=3)

        assert stats["images_indexed"] == 3
        assert stats["texts_indexed"] >= 3   # ≥1 caption per image

        results = rag.retrieve("a test image", top_k=2)
        assert len(results) <= 2
        assert all(0.0 <= r.score <= 1.0 for r in results)
        assert results[0].rank == 1
