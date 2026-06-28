"""
Phase 2 — Storyboard Generator
================================
Wraps HuggingFace diffusers to generate storyboard panels using DDIM sampling.

Architecture
------------
  StoryboardGenerator
    ├── _load_pipeline()      load SD 1.5 + DDIM scheduler
    ├── generate_panel()      single panel (blocking)
    ├── generate_panels()     N panels in parallel via ThreadPoolExecutor
    └── _apply_lora()         attach LoRA weights if available

Key design decisions:
  - DDIM scheduler (not DDPM): ~4x faster at same quality for 20-30 steps
  - CPU offload on M2 via enable_model_cpu_offload() — stays within 8GB RAM
  - On Kaggle GPU: full CUDA pipeline, attention slicing for memory efficiency
  - ThreadPoolExecutor parallelism: each thread runs its own .generate() call.
    On CUDA this is serialised by the GPU anyway; on CPU/MPS it overlaps
    the Python overhead and I/O between panels. True GPU parallelism requires
    multiple processes (added in Week 3 if needed).
  - Output: PIL Images saved to data/outputs/{session_id}/panel_{i}.png
  - Seed per panel = base_seed + panel_index for reproducibility

Model: runwayml/stable-diffusion-v1-5 (default, ~4GB)
       or stabilityai/stable-diffusion-2-1 (better quality, ~5.2GB)
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import torch
from loguru import logger
from PIL import Image

from config import cfg
from diffusion.scene_decomposer import StoryboardPanel


# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("data/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Generator config ──────────────────────────────────────────────────────────
class GenerationConfig:
    model_id: str = "runwayml/stable-diffusion-v1-5"
    num_inference_steps: int = 25          # DDIM steps (20-30 is sweet spot)
    guidance_scale: float = 7.5            # classifier-free guidance strength
    width: int = 512
    height: int = 512
    base_seed: int = 42
    num_workers: int = 3                   # parallel panel generation threads
    lora_weights_path: Optional[str] = None  # set after Kaggle fine-tuning


GEN_CFG = GenerationConfig()


# ── Pipeline loader ───────────────────────────────────────────────────────────

def _resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_sd_pipeline(model_id: str = GEN_CFG.model_id):
    """
    Load Stable Diffusion pipeline with DDIM scheduler.
    Applies memory optimisations based on available device.
    """
    from diffusers import StableDiffusionPipeline, DDIMScheduler

    device = _resolve_device()
    logger.info(f"Loading SD pipeline: {model_id} on {device}")

    # DDIM scheduler: deterministic, faster than DDPM, good quality at 20-25 steps
    scheduler = DDIMScheduler.from_pretrained(
        model_id,
        subfolder="scheduler",
        clip_sample=False,
        set_alpha_to_one=False,
    )

    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        scheduler=scheduler,
        torch_dtype=dtype,
        safety_checker=None,          # disable for storyboard use
        requires_safety_checker=False,
    )

    if device == "cuda":
        pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()          # saves ~30% VRAM
        pipe.enable_vae_slicing()
        logger.info("CUDA optimisations: attention slicing + VAE slicing enabled")

    elif device == "mps":
        pipe = pipe.to("mps")
        # MPS workaround: unet needs float32, others can stay as-is
        pipe.unet = pipe.unet.to(torch.float32)
        logger.info("MPS mode: unet cast to float32")

    else:
        pipe = pipe.to("cpu")
        pipe.enable_attention_slicing()
        logger.info("CPU mode: attention slicing enabled")

    pipe.set_progress_bar_config(disable=True)   # cleaner logs
    logger.info("SD pipeline ready ✓")
    return pipe, device


# ── Main generator ────────────────────────────────────────────────────────────

class StoryboardGenerator:
    """
    Generates storyboard panel images from StoryboardPanel objects.

    Usage
    -----
    >>> gen = StoryboardGenerator()
    >>> panels = decomposer.decompose("A detective walks into a rainy alley...")
    >>> images = gen.generate_panels(panels, session_id="demo")
    >>> # images: list of (StoryboardPanel, PIL.Image, save_path)
    """

    def __init__(
        self,
        model_id: str = GEN_CFG.model_id,
        lora_path: Optional[str] = GEN_CFG.lora_weights_path,
    ):
        self.pipe, self.device = load_sd_pipeline(model_id)
        if lora_path:
            self._apply_lora(lora_path)
        self._lock = __import__("threading").Lock()  # serialise GPU calls

    # ── Single panel ──────────────────────────────────────────────────────────

    def generate_panel(
        self,
        panel: StoryboardPanel,
        num_steps: int = GEN_CFG.num_inference_steps,
        guidance_scale: float = GEN_CFG.guidance_scale,
        width: int = GEN_CFG.width,
        height: int = GEN_CFG.height,
        seed: Optional[int] = None,
    ) -> Image.Image:
        """
        Generate one storyboard panel image.

        The GPU call is wrapped in a lock so ThreadPoolExecutor threads
        don't race on the CUDA device. The lock is re-entrant-safe.
        """
        if seed is None:
            seed = GEN_CFG.base_seed + panel.panel_index

        generator = torch.Generator(device=self.device).manual_seed(seed)

        t0 = time.perf_counter()
        with self._lock:
            result = self.pipe(
                prompt=panel.prompt,
                negative_prompt=panel.negative_prompt,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator,
            )
        elapsed = time.perf_counter() - t0

        image = result.images[0]
        logger.info(
            f"Panel {panel.panel_index} generated in {elapsed:.1f}s | "
            f"shot={panel.shot_type.value} seed={seed}"
        )
        return image

    # ── Parallel panel generation ─────────────────────────────────────────────

    def generate_panels(
        self,
        panels: list[StoryboardPanel],
        session_id: Optional[str] = None,
        num_workers: int = GEN_CFG.num_workers,
        save: bool = True,
        **kwargs,
    ) -> list[tuple[StoryboardPanel, Image.Image, Optional[Path]]]:
        """
        Generate all panels with ThreadPoolExecutor.

        On CUDA: GPU calls are serialised by the lock (GPU is single-threaded),
                 but Python overhead and image saving run concurrently.
        On MPS/CPU: threads overlap I/O and preprocessing genuinely.

        Returns list of (panel, image, save_path) in panel_index order.
        """
        session_id = session_id or str(uuid.uuid4())[:8]
        session_dir = OUTPUT_DIR / session_id
        if save:
            session_dir.mkdir(parents=True, exist_ok=True)

        results: dict[int, tuple[StoryboardPanel, Image.Image, Optional[Path]]] = {}

        def _generate_one(panel: StoryboardPanel):
            image = self.generate_panel(panel, **kwargs)
            save_path = None
            if save:
                save_path = session_dir / f"panel_{panel.panel_index:02d}.png"
                image.save(save_path)
                logger.info(f"Saved: {save_path}")
            return panel, image, save_path

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_generate_one, p): p.panel_index for p in panels}
            for future in as_completed(futures):
                panel_idx = futures[future]
                try:
                    panel, image, path = future.result()
                    results[panel_idx] = (panel, image, path)
                except Exception as e:
                    logger.error(f"Panel {panel_idx} generation failed: {e}")

        total_time = time.perf_counter() - t0
        logger.success(
            f"Generated {len(results)}/{len(panels)} panels in {total_time:.1f}s | "
            f"session={session_id}"
        )

        # Return in panel order
        return [results[i] for i in sorted(results.keys())]

    # ── LoRA integration ──────────────────────────────────────────────────────

    def _apply_lora(self, lora_path: str) -> None:
        """
        Load LoRA weights trained on Kaggle and merge into the UNet.
        Call this after __init__ if you have fine-tuned weights.

        lora_path: path to the directory output by diffusers training script
                   (contains adapter_model.safetensors + adapter_config.json)
        """
        try:
            self.pipe.load_lora_weights(lora_path)
            # Fuse LoRA into base weights for faster inference (no overhead at gen time)
            self.pipe.fuse_lora(lora_scale=0.8)
            logger.info(f"LoRA weights loaded and fused from {lora_path}")
        except Exception as e:
            logger.warning(f"LoRA loading failed (continuing without): {e}")

    # ── Utilities ─────────────────────────────────────────────────────────────

    def create_storyboard_grid(
        self,
        images: list[Image.Image],
        cols: int = 3,
        padding: int = 10,
        background: tuple = (20, 20, 20),
    ) -> Image.Image:
        """
        Arrange panel images into a grid for display/export.
        """
        if not images:
            return Image.new("RGB", (512, 512), background)

        w, h = images[0].size
        rows = (len(images) + cols - 1) // cols
        grid_w = cols * w + (cols + 1) * padding
        grid_h = rows * h + (rows + 1) * padding

        grid = Image.new("RGB", (grid_w, grid_h), background)
        for i, img in enumerate(images):
            row, col = divmod(i, cols)
            x = padding + col * (w + padding)
            y = padding + row * (h + padding)
            grid.paste(img, (x, y))

        return grid

    def save_storyboard_grid(
        self,
        images: list[Image.Image],
        session_id: str,
        filename: str = "storyboard_grid.png",
    ) -> Path:
        grid = self.create_storyboard_grid(images)
        path = OUTPUT_DIR / session_id / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        grid.save(path)
        logger.info(f"Storyboard grid saved: {path}")
        return path
