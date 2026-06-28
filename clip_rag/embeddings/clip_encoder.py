"""
Phase 1 — CLIP Encoder
=======================
Wraps OpenCLIP (ViT-L/14) and exposes:
  - encode_images(paths | PIL images)  → np.ndarray [N, 768]
  - encode_texts(strings)              → np.ndarray [N, 768]
  - encode_mixed(text, image)          → fused embedding [768]

Design decisions:
  - OpenCLIP over HuggingFace CLIP: supports ViT-L/14 and ViT-H/14 with
    stronger open-weights checkpoints (DataComp-XL, LAION-2B).
  - MPS backend for M2 MacBook Air; falls back to CPU if MPS unavailable.
  - All embeddings L2-normalised at output → cosine similarity = dot product.
  - Batched processing with configurable batch_size to stay within VRAM.
  - ThreadPoolExecutor for parallel image loading (I/O-bound, not GPU-bound).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Union

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from tqdm import tqdm

from config import cfg


# ── Type aliases ──────────────────────────────────────────────────────────────
ImageInput = Union[str, Path, Image.Image]


class CLIPEncoder:
    """
    Stateless CLIP encoder. Instantiate once per process; it's thread-safe
    for inference (no gradient updates).

    Usage
    -----
    >>> encoder = CLIPEncoder()
    >>> img_embs = encoder.encode_images(["poster.jpg", "frame.png"])
    >>> txt_embs = encoder.encode_texts(["a noir detective scene"])
    >>> fused    = encoder.encode_mixed("dark rainy street", "frame.png")
    """

    def __init__(self):
        self.device = self._resolve_device()
        self._load_model()
        self.batch_size = (
            cfg.clip.batch_size
            if self.device.type == "cuda"
            else cfg.clip.local_batch_size
        )
        logger.info(
            f"CLIPEncoder ready | model={cfg.clip.model_name} "
            f"pretrained={cfg.clip.pretrained} device={self.device} "
            f"batch_size={self.batch_size}"
        )

    # ── Setup ──────────────────────────────────────────────────────────────────

    def _resolve_device(self) -> torch.device:
        """Pick the best available device, respecting config."""
        requested = cfg.clip.device
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if requested == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning(f"Requested device '{requested}' unavailable, falling back to CPU")
        return torch.device("cpu")

    def _load_model(self) -> None:
        """Load OpenCLIP model and preprocessing transforms."""
        logger.info(f"Loading OpenCLIP {cfg.clip.model_name}/{cfg.clip.pretrained} ...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            cfg.clip.model_name,
            pretrained=cfg.clip.pretrained,
        )
        self.tokenizer = open_clip.get_tokenizer(cfg.clip.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Half-precision on CUDA for speed; fp32 on MPS (MPS fp16 is flaky)
        if self.device.type == "cuda" and cfg.clip.precision != "fp32":
            self.model = self.model.half()

    # ── Image encoding ────────────────────────────────────────────────────────

    def _load_image(self, src: ImageInput) -> Image.Image:
        """Load a PIL image from path or return as-is."""
        if isinstance(src, Image.Image):
            return src.convert("RGB")
        return Image.open(src).convert("RGB")

    def _load_images_parallel(
        self, sources: list[ImageInput], num_workers: int = 4
    ) -> list[Image.Image]:
        """Load multiple images in parallel using a thread pool (I/O bound)."""
        results: list[Image.Image | None] = [None] * len(sources)
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(self._load_image, src): i
                for i, src in enumerate(sources)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.warning(f"Failed to load image at index {idx}: {e}")
                    # Replace with a black placeholder so batch shape stays valid
                    results[idx] = Image.new("RGB", (cfg.clip.image_size, cfg.clip.image_size))
        return results  # type: ignore[return-value]

    @torch.inference_mode()
    def encode_images(
        self,
        sources: list[ImageInput],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode a list of images into L2-normalised CLIP embeddings.

        Parameters
        ----------
        sources : list of str | Path | PIL.Image
        show_progress : bool — show tqdm bar (useful during bulk indexing)

        Returns
        -------
        np.ndarray of shape [N, embed_dim], dtype float32
        """
        if not sources:
            return np.empty((0, cfg.clip.embed_dim), dtype=np.float32)

        all_embeddings: list[np.ndarray] = []
        batches = self._batchify(sources)
        iterator = tqdm(batches, desc="Encoding images", unit="batch") if show_progress else batches

        for batch_srcs in iterator:
            # Parallel I/O load + serial GPU preprocess
            pil_images = self._load_images_parallel(batch_srcs)
            tensors = torch.stack([self.preprocess(img) for img in pil_images])
            tensors = tensors.to(self.device)

            # Cast input to match model weight dtype (fp16 on CUDA, fp32 on MPS/CPU)
            tensors = tensors.to(next(self.model.parameters()).dtype)

            feats = self.model.encode_image(tensors)              # [B, 768]
            feats = F.normalize(feats, dim=-1)                    # L2 normalise
            all_embeddings.append(feats.cpu().float().numpy())

        return np.concatenate(all_embeddings, axis=0)             # [N, 768]

    # ── Text encoding ─────────────────────────────────────────────────────────

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: list[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode a list of text strings into L2-normalised CLIP embeddings.

        Returns
        -------
        np.ndarray of shape [N, embed_dim], dtype float32
        """
        if not texts:
            return np.empty((0, cfg.clip.embed_dim), dtype=np.float32)

        all_embeddings: list[np.ndarray] = []
        batches = self._batchify(texts)
        iterator = tqdm(batches, desc="Encoding texts", unit="batch") if show_progress else batches

        for batch_texts in iterator:
            tokens = self.tokenizer(batch_texts).to(self.device)  # [B, 77] — long ints, no cast needed
            feats = self.model.encode_text(tokens)                # [B, 768]
            feats = F.normalize(feats, dim=-1)
            all_embeddings.append(feats.cpu().float().numpy())

        return np.concatenate(all_embeddings, axis=0)

    # ── Multimodal fusion ─────────────────────────────────────────────────────

    def encode_mixed(
        self,
        text: str | None = None,
        image: ImageInput | None = None,
        text_weight: float | None = None,
        image_weight: float | None = None,
    ) -> np.ndarray:
        """
        Fuse text and image embeddings into a single query vector.

        Weights default to cfg.retrieval.text_weight / image_weight.
        The fused vector is L2-normalised so it remains on the unit sphere.

        Returns
        -------
        np.ndarray of shape [embed_dim], dtype float32
        """
        tw = text_weight if text_weight is not None else cfg.retrieval.text_weight
        iw = image_weight if image_weight is not None else cfg.retrieval.image_weight

        parts: list[tuple[np.ndarray, float]] = []

        if text:
            txt_emb = self.encode_texts([text])[0]   # [768]
            parts.append((txt_emb, tw))

        if image is not None:
            img_emb = self.encode_images([image])[0]  # [768]
            parts.append((img_emb, iw))

        if not parts:
            raise ValueError("encode_mixed requires at least one of text or image")

        # Weighted sum then renormalise
        fused = sum(w * emb for emb, w in parts)     # type: ignore[assignment]
        norm = np.linalg.norm(fused)
        if norm > 1e-8:
            fused = fused / norm
        return fused.astype(np.float32)

    # ── Similarity utilities ──────────────────────────────────────────────────

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between embedding matrices.
        Since embeddings are already L2-normalised, this is just a dot product.

        a : [M, D] or [D]
        b : [N, D] or [D]
        Returns: [M, N] or scalar
        """
        if a.ndim == 1:
            a = a[np.newaxis]
        if b.ndim == 1:
            b = b[np.newaxis]
        return (a @ b.T).squeeze()

    # ── Internals ─────────────────────────────────────────────────────────────

    def _batchify(self, items: list, size: int | None = None) -> list[list]:
        """Split a list into chunks of `size` (defaults to self.batch_size)."""
        bs = size or self.batch_size
        return [items[i : i + bs] for i in range(0, len(items), bs)]