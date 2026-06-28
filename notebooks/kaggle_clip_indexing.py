"""
Kaggle GPU Notebook — CLIP Indexing
=====================================
Run this on Kaggle (T4 or P100) to build the full ChromaDB index.
The index is saved to /kaggle/working/chroma/ and zipped for download.

Steps:
  1. Upload the cinemorph/ project folder to Kaggle as a dataset
  2. Add COCO 2017 dataset (kaggle datasets download -d):
       "awsaf49/coco-2017-dataset"
  3. Run all cells
  4. Download output/chroma.zip and place under cinemorph/data/index/

Cell markers (# %%) are recognised by Kaggle's notebook runner.
"""

# %% [markdown]
# ## 1. Environment setup

# %%
import subprocess, sys

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *args])

pip("open-clip-torch", "chromadb", "pycocotools", "loguru", "tqdm", "pydantic")

# %%
import sys
sys.path.insert(0, "/kaggle/input/cinemorph")   # your uploaded project

import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# %% [markdown]
# ## 2. Configure paths for Kaggle environment

# %%
from pathlib import Path
from config import cfg

# Override paths for Kaggle
cfg.clip.device = "cuda"
cfg.clip.precision = "fp16"              # T4/P100 can handle fp16
cfg.clip.batch_size = 128               # T4 has 16GB VRAM
cfg.indexing.chunk_size = 512
cfg.indexing.num_workers = 4

COCO_ROOT = Path("/kaggle/input/coco-2017-dataset")
cfg.dataset.coco_images_dir = COCO_ROOT / "train2017"
cfg.dataset.coco_annotations = COCO_ROOT / "annotations" / "captions_train2017.json"
cfg.dataset.coco_max_images = 100_000  # full train split

cfg.dataset.metadata_path = Path("/kaggle/working/metadata.jsonl")
cfg.chroma.persist_dir = Path("/kaggle/working/chroma")

print("Paths configured:")
print(f"  COCO images : {cfg.dataset.coco_images_dir}")
print(f"  Metadata    : {cfg.dataset.metadata_path}")
print(f"  ChromaDB    : {cfg.chroma.persist_dir}")

# %% [markdown]
# ## 3. Build metadata JSONL

# %%
from clip_rag.indexing.dataset_loader import MetadataBuilder

builder = MetadataBuilder(overwrite=True)
n = builder.build(
    include_coco=True,
    include_movienet=False,
    include_wikiart=False,
)
print(f"Metadata records: {n}")

# %% [markdown]
# ## 4. Index with CLIP on GPU

# %%
from clip_rag.indexing.indexer import CineMorphIndexer

indexer = CineMorphIndexer()
stats = indexer.build_index(limit=None, overwrite=True)
print(stats)

# %% [markdown]
# ## 5. Verify and save

# %%
print("Collection stats:", indexer.stats())
peek = indexer.peek(n=2)
print("Sample image record:", peek["images"]["documents"][:2])
print("Sample text record:", peek["texts"]["documents"][:2])

# %%
# Zip the ChromaDB directory for download
import shutil
shutil.make_archive("/kaggle/working/chroma", "zip", "/kaggle/working/chroma")
print("Saved: /kaggle/working/chroma.zip")
print("Download this file and extract to cinemorph/data/index/chroma/")
