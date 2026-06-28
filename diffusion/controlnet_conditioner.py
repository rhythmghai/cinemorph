"""
Phase 3 — ControlNet Conditioner
==================================
Adds ControlNet conditioning to storyboard generation for compositional
consistency across panels.

Three conditioning modes:
  - CANNY   : edge map from reference image → preserves composition/structure
  - DEPTH   : depth map (MiDaS) → preserves spatial layout
  - POSE    : OpenPose skeleton → preserves character pose

Why ControlNet for storyboards?
  Without conditioning, each DDIM panel is independently sampled — characters
  change appearance, spatial layout is inconsistent. ControlNet lets us lock
  the composition using a reference frame retrieved by the CLIP RAG pipeline,
  making the storyboard visually coherent across panels.

Usage
-----
  # Get a reference image from RAG retrieval
  ref_image = Image.open(rag_result.image_path)

  conditioner = ControlNetConditioner(mode="canny")
  images = conditioner.generate_conditioned(panels, ref_image, session_id)
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from typing import Optional
import threading

import numpy as np
import torch
from loguru import logger
from PIL import Image

from diffusion.scene_decomposer import StoryboardPanel
from diffusion.storyboard_generator import (
    OUTPUT_DIR, GEN_CFG, _resolve_device
)


# ── Conditioning modes ────────────────────────────────────────────────────────

class ConditioningMode(str, Enum):
    CANNY = "canny"
    DEPTH = "depth"
    POSE  = "pose"


# ── Preprocessors ─────────────────────────────────────────────────────────────

class ConditioningPreprocessor:
    """Converts a reference PIL image into a ControlNet conditioning map."""

    @staticmethod
    def canny_map(image: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
        """
        Canny edge detection. Preserves structural composition.
        Best for: matching layout/architecture from a reference frame.
        """
        import cv2
        arr = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, low, high)
        # ControlNet expects RGB
        edges_rgb = np.stack([edges] * 3, axis=-1)
        return Image.fromarray(edges_rgb)

    @staticmethod
    def depth_map(image: Image.Image) -> Image.Image:
        """
        MiDaS depth estimation. Preserves spatial layout.
        Best for: maintaining foreground/background relationships.
        Requires: torch + the transformers MiDaS model (~100MB).
        """
        try:
            from transformers import pipeline as hf_pipeline
            depth_estimator = hf_pipeline(
                "depth-estimation",
                model="Intel/dpt-hybrid-midas",
                device=0 if torch.cuda.is_available() else -1,
            )
            result = depth_estimator(image)
            depth = result["depth"]
            # Normalise to 0-255
            arr = np.array(depth, dtype=np.float32)
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
            depth_img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
            return depth_img.resize(image.size)
        except Exception as e:
            logger.warning(f"Depth map failed ({e}), falling back to canny")
            return ConditioningPreprocessor.canny_map(image)

    @staticmethod
    def pose_map(image: Image.Image) -> Image.Image:
        """
        OpenPose skeleton extraction. Preserves character pose.
        Best for: keeping character body language consistent across panels.
        Requires: controlnet_aux package.
        """
        try:
            from controlnet_aux import OpenposeDetector
            detector = OpenposeDetector.from_pretrained("lllyasviel/ControlNet")
            return detector(image)
        except Exception as e:
            logger.warning(f"Pose map failed ({e}), falling back to canny")
            return ConditioningPreprocessor.canny_map(image)


# ── ControlNet pipeline loader ────────────────────────────────────────────────

_CONTROLNET_MODEL_IDS = {
    ConditioningMode.CANNY: "lllyasviel/sd-controlnet-canny",
    ConditioningMode.DEPTH: "lllyasviel/sd-controlnet-depth",
    ConditioningMode.POSE:  "lllyasviel/sd-controlnet-openpose",
}

_SD_BASE = "runwayml/stable-diffusion-v1-5"


def load_controlnet_pipeline(mode: ConditioningMode):
    """Load ControlNet + SD pipeline for a given conditioning mode."""
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, DDIMScheduler

    device = _resolve_device()
    dtype  = torch.float16 if device == "cuda" else torch.float32

    logger.info(f"Loading ControlNet ({mode.value}) on {device}")

    controlnet = ControlNetModel.from_pretrained(
        _CONTROLNET_MODEL_IDS[mode],
        torch_dtype=dtype,
    )

    scheduler = DDIMScheduler.from_pretrained(
        _SD_BASE,
        subfolder="scheduler",
        clip_sample=False,
        set_alpha_to_one=False,
    )

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        _SD_BASE,
        controlnet=controlnet,
        scheduler=scheduler,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )

    if device == "cuda":
        pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
    elif device == "mps":
        pipe = pipe.to("mps")
        pipe.unet = pipe.unet.to(torch.float32)
        pipe.controlnet = pipe.controlnet.to(torch.float32)
    else:
        pipe = pipe.to("cpu")
        pipe.enable_attention_slicing()

    pipe.set_progress_bar_config(disable=True)
    logger.info(f"ControlNet pipeline ready ({mode.value}) ✓")
    return pipe, device


# ── ControlNet conditioner ────────────────────────────────────────────────────

class ControlNetConditioner:
    """
    Generates storyboard panels conditioned on a reference image's
    structure/depth/pose using ControlNet.

    Usage
    -----
    >>> conditioner = ControlNetConditioner(mode="canny")
    >>> ref = Image.open("reference_frame.jpg")
    >>> results = conditioner.generate_conditioned(panels, ref, "session_01")
    """

    def __init__(self, mode: ConditioningMode | str = ConditioningMode.CANNY):
        self.mode = ConditioningMode(mode)
        self.preprocessor = ConditioningPreprocessor()
        self.pipe, self.device = load_controlnet_pipeline(self.mode)
        self._lock = threading.Lock()

    def _make_conditioning_image(self, ref: Image.Image, target_size: tuple) -> Image.Image:
        ref_resized = ref.resize(target_size)
        if self.mode == ConditioningMode.CANNY:
            return self.preprocessor.canny_map(ref_resized)
        elif self.mode == ConditioningMode.DEPTH:
            return self.preprocessor.depth_map(ref_resized)
        elif self.mode == ConditioningMode.POSE:
            return self.preprocessor.pose_map(ref_resized)
        return self.preprocessor.canny_map(ref_resized)

    def generate_conditioned_panel(
        self,
        panel: StoryboardPanel,
        conditioning_image: Image.Image,
        controlnet_scale: float = 0.8,
        num_steps: int = GEN_CFG.num_inference_steps,
        guidance_scale: float = GEN_CFG.guidance_scale,
        width: int = GEN_CFG.width,
        height: int = GEN_CFG.height,
        seed: Optional[int] = None,
    ) -> Image.Image:
        """Generate one conditioned panel."""
        if seed is None:
            seed = GEN_CFG.base_seed + panel.panel_index

        generator = torch.Generator(device=self.device).manual_seed(seed)

        t0 = time.perf_counter()
        with self._lock:
            result = self.pipe(
                prompt=panel.prompt,
                negative_prompt=panel.negative_prompt,
                image=conditioning_image,
                controlnet_conditioning_scale=controlnet_scale,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator,
            )
        elapsed = time.perf_counter() - t0

        logger.info(
            f"ControlNet panel {panel.panel_index} in {elapsed:.1f}s | "
            f"mode={self.mode.value} scale={controlnet_scale}"
        )
        return result.images[0]

    def generate_conditioned(
        self,
        panels: list[StoryboardPanel],
        reference_image: Image.Image,
        session_id: str,
        controlnet_scale: float = 0.8,
        num_workers: int = GEN_CFG.num_workers,
        save: bool = True,
        **kwargs,
    ) -> list[tuple[StoryboardPanel, Image.Image, Optional[Path]]]:
        """
        Generate all panels conditioned on the same reference image.

        The conditioning image (edge/depth/pose map) is computed once
        from the reference, then reused for all panels — ensuring
        consistent spatial structure across the storyboard.
        """
        target_size = (GEN_CFG.width, GEN_CFG.height)
        conditioning_image = self._make_conditioning_image(reference_image, target_size)
        logger.info(f"Conditioning map computed ({self.mode.value})")

        session_dir = OUTPUT_DIR / session_id
        if save:
            session_dir.mkdir(parents=True, exist_ok=True)
            cond_path = session_dir / f"conditioning_{self.mode.value}.png"
            conditioning_image.save(cond_path)
            logger.info(f"Conditioning image saved: {cond_path}")

        results: dict[int, tuple] = {}

        def _generate_one(panel: StoryboardPanel):
            image = self.generate_conditioned_panel(
                panel, conditioning_image,
                controlnet_scale=controlnet_scale,
                **kwargs,
            )
            save_path = None
            if save:
                save_path = session_dir / f"panel_{panel.panel_index:02d}_conditioned.png"
                image.save(save_path)
            return panel, image, save_path

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_generate_one, p): p.panel_index for p in panels}
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.error(f"Conditioned panel {idx} failed: {e}")

        logger.success(
            f"ControlNet generation done in {time.perf_counter()-t0:.1f}s | "
            f"{len(results)} panels"
        )
        return [results[i] for i in sorted(results.keys())]
