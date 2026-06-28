"""
CineMorph — Central Configuration
All paths, model names, and hyperparameters live here.
Import this everywhere; never hardcode strings in module files.
"""

from pathlib import Path
from pydantic import BaseModel, Field
from typing import Literal


# ── Project root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"


class CLIPConfig(BaseModel):
    """CLIP encoder settings."""
    model_name: str = "ViT-L-14"               # OpenCLIP model
    pretrained: str = "openai"                  # pretrained weights tag
    embed_dim: int = 768                        # ViT-L/14 output dimension
    image_size: int = 224
    batch_size: int = 64                        # embedding batch (GPU)
    local_batch_size: int = 16                  # embedding batch (M2 MPS)
    device: Literal["cuda", "mps", "cpu"] = "mps"
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"  # MPS = fp32


class ChromaConfig(BaseModel):
    """ChromaDB vector store settings."""
    persist_dir: Path = INDEX_DIR / "chroma"
    collection_image: str = "cinemorph_images"   # stores image CLIP embeds
    collection_text: str = "cinemorph_text"      # stores caption CLIP embeds
    distance_metric: Literal["cosine", "l2", "ip"] = "cosine"
    # retrieval
    top_k: int = 10
    rerank_top_k: int = 5                         # after MMR re-ranking


class DatasetConfig(BaseModel):
    """Dataset paths and split settings."""
    # MS-COCO
    coco_images_dir: Path = RAW_DIR / "coco" / "images" / "val2017"
    coco_annotations: Path = RAW_DIR / "coco" / "annotations" / "captions_val2017.json"
    coco_max_images: int = 10_000               # subset for local dev

    # MovieNet (optional; set path if you have it)
    movienet_dir: Path = RAW_DIR / "movienet"
    use_movienet: bool = False

    # WikiArt (for CycleGAN style transfer labels stored alongside embeddings)
    wikiart_dir: Path = RAW_DIR / "wikiart"
    wikiart_styles: list[str] = Field(
        default=["impressionism", "expressionism", "ukiyo_e", "romanticism"]
    )

    # Processed
    metadata_path: Path = PROCESSED_DIR / "metadata.jsonl"
    embeddings_cache: Path = PROCESSED_DIR / "embeddings_cache.npy"


class IndexingConfig(BaseModel):
    """Indexing pipeline settings."""
    num_workers: int = 4                         # ThreadPoolExecutor workers
    chunk_size: int = 256                        # images per indexing chunk
    overwrite: bool = False                      # skip if index already exists
    log_every: int = 500                         # log progress every N images


class RetrievalConfig(BaseModel):
    """Query-time retrieval settings."""
    # Multimodal fusion weights (text query vs image query)
    text_weight: float = 0.6
    image_weight: float = 0.4
    # MMR (Maximal Marginal Relevance) diversity
    mmr_lambda: float = 0.7                      # 1.0 = pure relevance, 0.0 = pure diversity
    mmr_candidates: int = 30                     # fetch this many, then MMR to rerank_top_k


class CineMorphConfig(BaseModel):
    """Top-level config bundling all sub-configs."""
    clip: CLIPConfig = Field(default_factory=CLIPConfig)
    chroma: ChromaConfig = Field(default_factory=ChromaConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)


# Singleton — import this everywhere
cfg = CineMorphConfig()
