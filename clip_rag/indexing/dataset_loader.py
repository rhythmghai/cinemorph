"""
Phase 2 — Dataset Loader
=========================
Loads MS-COCO (val2017 for dev, train2017 for full scale) and optionally
MovieNet stills. Outputs a flat metadata JSONL where each line is:

  {
    "id":       "coco_000000123456",
    "source":   "coco",
    "image_path": "/abs/path/to/image.jpg",
    "captions": ["a cat on a mat", ...],      ← up to 5 for COCO
    "style":    null,                          ← WikiArt only
    "split":    "val"
  }

Why JSONL?
  - Streamable: we never load the whole dataset into RAM.
  - Appendable: MovieNet / WikiArt records get appended without re-writing COCO.
  - Indexed: the indexing pipeline reads it line-by-line with enumerate()
    to assign deterministic row IDs to ChromaDB.

Design decisions:
  - pycocotools for annotation parsing (handles the COCO JSON format correctly).
  - A minimal fallback using stdlib json for environments without pycocotools.
  - Dataset yields (metadata_dict, image_path) tuples for the indexing pipeline.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Generator, Optional

from loguru import logger
from tqdm import tqdm

from config import cfg


# ── Data record ───────────────────────────────────────────────────────────────

@dataclass
class ImageRecord:
    id: str
    source: str                      # "coco" | "movienet" | "wikiart"
    image_path: str                  # absolute path string
    captions: list[str]
    style: Optional[str] = None      # WikiArt style label
    split: str = "val"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ImageRecord":
        return cls(**d)


# ── MS-COCO loader ────────────────────────────────────────────────────────────

class COCOLoader:
    """
    Loads MS-COCO images + captions from the standard directory layout:

      raw/coco/
        images/val2017/         ← images
        annotations/
          captions_val2017.json ← annotation file
    """

    def __init__(
        self,
        images_dir: Path = cfg.dataset.coco_images_dir,
        annotations_path: Path = cfg.dataset.coco_annotations,
        max_images: int = cfg.dataset.coco_max_images,
        split: str = "val",
    ):
        self.images_dir = images_dir
        self.annotations_path = annotations_path
        self.max_images = max_images
        self.split = split
        self._ann: dict | None = None

    def _load_annotations(self) -> dict:
        if self._ann is None:
            if not self.annotations_path.exists():
                raise FileNotFoundError(
                    f"COCO annotations not found at {self.annotations_path}.\n"
                    f"Download: http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
                )
            logger.info(f"Loading COCO annotations from {self.annotations_path}")
            with open(self.annotations_path) as f:
                self._ann = json.load(f)
        return self._ann

    def _build_caption_map(self) -> dict[int, list[str]]:
        """Map image_id → list of captions."""
        ann = self._load_annotations()
        cap_map: dict[int, list[str]] = {}
        for entry in ann["annotations"]:
            cap_map.setdefault(entry["image_id"], []).append(entry["caption"])
        return cap_map

    def iter_records(self) -> Generator[ImageRecord, None, None]:
        """Yield ImageRecord for each COCO image (up to max_images)."""
        ann = self._load_annotations()
        cap_map = self._build_caption_map()

        images = ann["images"][: self.max_images]
        logger.info(f"Iterating {len(images)} COCO images (split={self.split})")

        for img_meta in images:
            image_id = img_meta["id"]
            file_name = img_meta["file_name"]
            image_path = self.images_dir / file_name

            if not image_path.exists():
                logger.debug(f"Image not found, skipping: {image_path}")
                continue

            captions = cap_map.get(image_id, [])
            yield ImageRecord(
                id=f"coco_{image_id:012d}",
                source="coco",
                image_path=str(image_path.resolve()),
                captions=captions,
                split=self.split,
            )


# ── MovieNet loader ───────────────────────────────────────────────────────────

class MovieNetLoader:
    """
    Loads MovieNet stills (keyframe images).
    Expected layout:
      raw/movienet/
        {movie_id}/
          keyframe/
            *.jpg

    MovieNet doesn't ship rich text captions, so we synthesise a minimal
    caption from the movie title (parsed from the directory name) for CLIP.
    """

    def __init__(self, movienet_dir: Path = cfg.dataset.movienet_dir):
        self.movienet_dir = movienet_dir

    def iter_records(self) -> Generator[ImageRecord, None, None]:
        if not self.movienet_dir.exists():
            logger.warning(f"MovieNet directory not found: {self.movienet_dir}. Skipping.")
            return

        for movie_dir in sorted(self.movienet_dir.iterdir()):
            if not movie_dir.is_dir():
                continue
            title = movie_dir.name.replace("_", " ")
            keyframe_dir = movie_dir / "keyframe"
            if not keyframe_dir.exists():
                continue

            for img_path in sorted(keyframe_dir.glob("*.jpg")):
                yield ImageRecord(
                    id=f"movienet_{movie_dir.name}_{img_path.stem}",
                    source="movienet",
                    image_path=str(img_path.resolve()),
                    captions=[f"A cinematic still from the film {title}"],
                    split="all",
                )


# ── WikiArt loader ────────────────────────────────────────────────────────────

class WikiArtLoader:
    """
    Loads WikiArt images for style-aware retrieval.
    Expected layout:
      raw/wikiart/{style_name}/*.jpg

    The style label is stored in the record and passed to ChromaDB metadata
    so the Style Agent can filter by style at query time.
    """

    def __init__(
        self,
        wikiart_dir: Path = cfg.dataset.wikiart_dir,
        styles: list[str] = cfg.dataset.wikiart_styles,
    ):
        self.wikiart_dir = wikiart_dir
        self.styles = styles

    def iter_records(self) -> Generator[ImageRecord, None, None]:
        if not self.wikiart_dir.exists():
            logger.warning(f"WikiArt directory not found: {self.wikiart_dir}. Skipping.")
            return

        for style in self.styles:
            style_dir = self.wikiart_dir / style
            if not style_dir.exists():
                logger.debug(f"Style directory missing: {style_dir}")
                continue

            for img_path in sorted(style_dir.glob("*.jpg")):
                yield ImageRecord(
                    id=f"wikiart_{style}_{img_path.stem}",
                    source="wikiart",
                    image_path=str(img_path.resolve()),
                    captions=[f"A painting in the {style.replace('_', ' ')} style"],
                    style=style,
                    split="all",
                )


# ── Metadata JSONL builder ────────────────────────────────────────────────────

class MetadataBuilder:
    """
    Streams all loaders into a single metadata.jsonl file.

    Call .build() once. Subsequent runs skip if the file exists and
    overwrite=False (controlled by cfg.indexing.overwrite).

    The resulting file is consumed by the indexing pipeline line-by-line.
    """

    def __init__(
        self,
        output_path: Path = cfg.dataset.metadata_path,
        overwrite: bool = cfg.indexing.overwrite,
    ):
        self.output_path = output_path
        self.overwrite = overwrite

    def build(
        self,
        include_coco: bool = True,
        include_movienet: bool = cfg.dataset.use_movienet,
        include_wikiart: bool = True,
    ) -> int:
        """
        Write metadata.jsonl. Returns total records written.
        """
        if self.output_path.exists() and not self.overwrite:
            count = sum(1 for _ in open(self.output_path))
            logger.info(
                f"Metadata already exists ({count} records). "
                f"Set overwrite=True to rebuild."
            )
            return count

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        total = 0

        with open(self.output_path, "w") as f:
            loaders = []
            if include_coco:
                loaders.append(("COCO", COCOLoader().iter_records()))
            if include_movienet:
                loaders.append(("MovieNet", MovieNetLoader().iter_records()))
            if include_wikiart:
                loaders.append(("WikiArt", WikiArtLoader().iter_records()))

            for name, loader in loaders:
                logger.info(f"Processing {name} ...")
                for record in tqdm(loader, desc=name, unit="img"):
                    f.write(json.dumps(record.to_dict()) + "\n")
                    total += 1

        logger.success(f"Metadata written: {total} records → {self.output_path}")
        return total

    def iter_metadata(self) -> Generator[ImageRecord, None, None]:
        """Stream metadata.jsonl for the indexing pipeline."""
        if not self.output_path.exists():
            raise FileNotFoundError(
                f"Run MetadataBuilder.build() first to create {self.output_path}"
            )
        with open(self.output_path) as f:
            for line in f:
                yield ImageRecord.from_dict(json.loads(line.strip()))
