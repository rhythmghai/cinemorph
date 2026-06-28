# 🎬 CineMorph

**Multimodal Story-to-Storyboard Generation System**

> Type a story. Watch it become a cinematic storyboard in 30 seconds.

CineMorph is an end-to-end AI pipeline that combines **CLIP-based RAG retrieval**, **LangGraph multi-agent orchestration**, **DDIM diffusion generation**, and **LoRA fine-tuning** into a single system that converts natural language story descriptions into storyboard panels with full visual continuity checking.

---

## Demo

| Input Story | Generated Storyboard |
|---|---|
| *"The last starship drops out of warp above a dying planet. Captain Reyes stares at the burning surface. Her crew looks to her — ten thousand people still on the ground. She gives the order to descend."* | 4-panel storyboard: AERIAL → CLOSE_UP → MEDIUM → CLOSE_UP, avg continuity 0.705 ✅ |

![CineMorph UI](data/outputs/noir_test/storyboard_grid.png)

---

## Architecture

```
Story (text)
     │
     ▼
┌─────────────────────────────────────────────────────┐
│              LangGraph Orchestrator                  │
│                                                     │
│  ┌──────────────┐    ┌──────────────┐              │
│  │   Scene      │    │  CLIP RAG    │              │
│  │  Decomposer  │───▶│  Retriever   │              │
│  │   Agent      │    │   Agent      │              │
│  └──────────────┘    └──────┬───────┘              │
│         │                   │ 100K cinematic refs   │
│         ▼                   ▼                       │
│  ┌──────────────┐    ┌──────────────┐              │
│  │    Style     │    │   Human      │              │
│  │    Agent     │───▶│  Checkpoint  │              │
│  └──────────────┘    └──────┬───────┘              │
│                             │ approved              │
│                             ▼                       │
│                    ┌──────────────┐                 │
│                    │  Generation  │                 │
│                    │    Node      │                 │
│                    └──────┬───────┘                 │
│                           │ DDIM + LoRA             │
│                           ▼                         │
│                  ┌──────────────────┐               │
│                  │   Continuity     │               │
│                  │  Checker Agent   │               │
│                  └──────────────────┘               │
└─────────────────────────────────────────────────────┘
     │
     ▼
Storyboard Grid + Continuity Report
```

---

## Tech Stack

**Retrieval**
- `OpenCLIP ViT-L/14` — image and text embedding (768-dim)
- `ChromaDB` — persistent vector store (100K COCO images indexed)
- `MMR re-ranking` — Maximal Marginal Relevance for diverse cinematic references
- Parallel image loading via `ThreadPoolExecutor`

**Agents**
- `LangGraph` — stateful `StateGraph` with typed state, conditional edges, human-in-the-loop interrupt
- `Scene Decomposer` — NLP-based story → panel decomposition with shot type inference
- `CLIP RAG Retriever` — parallel retrieval per panel (4 threads)
- `Style Agent` — visual style profiling from references + keyword analysis
- `Continuity Checker` — CLIP cosine similarity across adjacent panels

**Generation**
- `Stable Diffusion v1.5` — base text-to-image model
- `DDIM scheduler` — deterministic sampling, 25 steps (~6s/panel on T4)
- `LoRA fine-tuning` — custom training loop on LAION-Aesthetics (rank-8, target: `to_q/k/v/out`)
- `ControlNet` — edge/depth/pose conditioning for compositional consistency

**Infrastructure**
- `Gradio` — dark cinematic UI with human-in-the-loop panel editor
- `Flask + ngrok` — Kaggle GPU API server, Mac handles agents + UI
- `M2 MacBook Air` — retrieval, agents, UI
- `Kaggle T4 GPU` — diffusion generation, LoRA training

---

## Project Structure

```
cinemorph/
├── clip_rag/
│   ├── embeddings/
│   │   └── clip_encoder.py        # OpenCLIP wrapper, MPS/CUDA/CPU
│   ├── indexing/
│   │   ├── dataset_loader.py      # COCO + MovieNet + WikiArt loaders
│   │   └── indexer.py             # Parallel ChromaDB indexing pipeline
│   ├── retrieval/
│   │   └── retriever.py           # Multimodal query fusion + MMR ranker
│   └── pipeline.py                # Public RAG facade
│
├── diffusion/
│   ├── scene_decomposer.py        # Rule-based + LLM story → panels
│   ├── storyboard_generator.py    # DDIM pipeline, ThreadPoolExecutor
│   ├── controlnet_conditioner.py  # Canny/depth/pose conditioning
│   └── pipeline.py                # Diffusion facade
│
├── agents/
│   ├── state.py                   # Typed CineMorphState dataclass
│   ├── scene_decomposer_agent.py  # Agent 1
│   ├── clip_retriever_agent.py    # Agent 2 (parallel)
│   ├── style_agent.py             # Agent 3
│   ├── continuity_checker_agent.py# Agent 4 (parallel)
│   └── orchestrator.py            # LangGraph StateGraph
│
├── ui/
│   ├── app.py                     # Gradio UI
│   └── generation_client.py       # API/local generation switcher
│
├── notebooks/
│   ├── kaggle_clip_indexing.py    # Build 100K ChromaDB index on GPU
│   ├── kaggle_generation_and_lora.py # Generate + fine-tune LoRA
│   └── kaggle_api_server.py       # Flask GPU API server
│
├── tests/
│   ├── test_clip_rag.py           # 10 unit tests
│   ├── test_diffusion.py          # 17 unit tests
│   └── test_agents.py             # 23 unit tests
│
└── config.py                      # Centralised config (Pydantic)
```

---

## Setup

### Prerequisites

- Python 3.11+
- Mac M2 (for local dev) or any machine with 8GB+ RAM
- Kaggle account (for GPU generation)

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/cinemorph.git
cd cinemorph

python3 -m venv venv
source venv/bin/activate

pip install open-clip-torch chromadb loguru tqdm pydantic pillow \
            diffusers accelerate transformers langgraph langchain \
            gradio opencv-python-headless pytest
```

### 2. Download COCO dataset (for RAG index)

```bash
mkdir -p data/raw/coco/images data/raw/coco/annotations

# Images (val2017 — 1GB, 5000 images for dev)
curl -O http://images.cocodataset.org/zips/val2017.zip
unzip val2017.zip -d data/raw/coco/images/
rm val2017.zip

# Annotations
curl -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip annotations_trainval2017.zip -d data/raw/coco/
rm annotations_trainval2017.zip
```

### 3. Build the RAG index

```bash
# Build metadata + index 500 images (dev run, ~5 min on M2)
python3 -c "
from clip_rag.pipeline import CineMorphRAG
rag = CineMorphRAG()
rag.build_metadata()
rag.build_index(limit=500)
print(rag.stats())
"
```

For the full 100K index, use the Kaggle notebook (see below).

### 4. Run tests

```bash
pytest tests/ -v -m "not integration"
# Expected: 50 passed
```

### 5. Launch the UI

**Option A — With Kaggle GPU (recommended):**

```bash
# 1. Run kaggle_api_server.py on Kaggle (GPU T4 + ngrok)
# 2. Copy the ngrok URL
export CINEMORPH_API_URL=https://xxxx.ngrok-free.app
python ui/app.py
# Open http://localhost:7860
```

**Option B — Local only (slow on CPU/MPS):**

```bash
python ui/app.py
# Open http://localhost:7860
# Generation runs on MPS — expect ~5-10 min per panel
```

---

## Kaggle Notebooks

All heavy compute runs on Kaggle free GPU (T4, 16GB VRAM):

| Notebook | What it does | Runtime |
|---|---|---|
| `kaggle_clip_indexing.py` | Indexes 100K COCO images with CLIP into ChromaDB | ~45 min |
| `kaggle_generation_and_lora.py` | Generates test storyboards + trains LoRA | ~90 min |
| `kaggle_api_server.py` | Runs Flask GPU API server for the UI | persistent |

---

## LoRA Fine-tuning

CineMorph includes a **custom LoRA training loop** (no reliance on HuggingFace example scripts):

```
COCO images (800 cinematic subset)
     ↓
CinematicDataset (custom PyTorch Dataset)
     ↓
Freeze VAE + Text Encoder + Base UNet
     ↓
Inject LoRA adapters (rank=8, target: to_q, to_k, to_v, to_out.0)
     ↓
Training loop: encode → add noise → predict noise → MSE loss
     ↓
Mixed precision (fp16) + cosine LR schedule
     ↓
adapter_model.safetensors (~50MB)
```

Training from scratch takes ~40 min on T4. The resulting weights are loaded at inference time via `pipe.load_lora_weights()`.

---

## Key Design Decisions

**Why MMR over pure nearest-neighbour retrieval?**
Pure NN clustering returns visually redundant references. MMR (λ=0.7) balances relevance against diversity, giving the Style Agent varied cinematic references to work with.

**Why separate Mac/Kaggle split?**
SD 1.5 requires ~4GB VRAM and 25 DDIM steps per image. On M2 Air (shared memory), this hangs the machine. The Mac handles all agent logic (<1s) while Kaggle generates in ~25s via a simple HTTP API — net UX is fast with no hardware constraints on the development machine.

**Why a custom LoRA loop over the HuggingFace training script?**
Kaggle's pre-installed package versions conflict with the official script's imports. The custom loop has zero external script dependencies, full control over the training parameters, and identical output quality.

**Why LangGraph over a plain function chain?**
The `StateGraph` gives us typed state, conditional routing, and a built-in human-in-the-loop interrupt mechanism. The sequential fallback means the pipeline runs even without LangGraph installed.

---

## Results

| Metric | Value |
|---|---|
| COCO images indexed | 100,000 |
| ChromaDB text embeddings | 500,269 |
| Average panel generation time (T4) | ~6s per panel |
| LoRA training time (T4) | ~40 min |
| Continuity score (avg, noir story) | 0.705 |
| Flagged panel pairs | 0 / 3 |
| Unit tests passing | 50 / 50 |

---

## License

MIT

---
