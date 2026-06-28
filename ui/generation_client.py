"""
Generation Client
==================
Handles generation in two modes:

  MODE 1 — API (recommended): sends panel prompts to Kaggle GPU server,
            receives base64 images back. Mac never loads SD model.

  MODE 2 — Local (fallback): runs SD pipeline locally on Mac/MPS.
            Slow and memory-heavy, but works offline.

Set CINEMORPH_API_URL environment variable to switch to API mode:
  export CINEMORPH_API_URL=https://xxxx.ngrok-free.app

If not set, falls back to local mode.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Optional

from loguru import logger
from PIL import Image

from agents.state import CineMorphState
from diffusion.scene_decomposer import StoryboardPanel


# ── Config ────────────────────────────────────────────────────────────────────

API_URL = os.environ.get("CINEMORPH_API_URL", "").rstrip("/")
OUTPUTS_DIR = Path("data/outputs")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def is_api_mode() -> bool:
    return bool(API_URL)


# ── API client ────────────────────────────────────────────────────────────────

def generate_via_api(
    panels: list[StoryboardPanel],
    session_id: str,
    guidance_scale: float = 7.5,
    num_steps: int = 25,
) -> dict:
    """
    Send panel prompts to Kaggle API server.
    Returns dict with panel image paths and grid path.
    """
    import urllib.request

    payload = {
        "session_id": session_id,
        "guidance_scale": guidance_scale,
        "num_steps": num_steps,
        "panels": [
            {
                "panel_index": p.panel_index,
                "prompt": p.prompt,
                "negative_prompt": p.negative_prompt,
                "shot_type": p.shot_type.value,
                "seed": 42 + p.panel_index,
            }
            for p in panels
        ],
    }

    logger.info(f"Calling API: {API_URL}/generate ({len(panels)} panels)")
    t0 = time.time()

    req = urllib.request.Request(
        f"{API_URL}/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        raise RuntimeError(f"API call failed: {e}")

    elapsed = time.time() - t0
    logger.info(f"API returned {len(data['panels'])} panels in {elapsed:.1f}s")

    # Save received images to disk
    session_dir = OUTPUTS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    panel_paths = {}
    for panel_data in data["panels"]:
        idx = panel_data["panel_index"]
        img_bytes = base64.b64decode(panel_data["image_b64"])
        img = Image.open(io.BytesIO(img_bytes))
        path = session_dir / f"panel_{idx:02d}_{panel_data['shot_type']}.png"
        img.save(path)
        panel_paths[idx] = str(path)

    # Save grid
    grid_bytes = base64.b64decode(data["grid_b64"])
    grid_img = Image.open(io.BytesIO(grid_bytes))
    grid_path = session_dir / "storyboard_grid.png"
    grid_img.save(grid_path)

    logger.success(f"Storyboard saved to {session_dir}")
    return {
        "panel_paths": panel_paths,
        "grid_path": str(grid_path),
        "elapsed_s": data.get("elapsed_s", elapsed),
    }


# ── Local generation ──────────────────────────────────────────────────────────

def generate_locally(
    panels: list[StoryboardPanel],
    session_id: str,
    lora_path: Optional[str] = None,
    guidance_scale: float = 7.5,
    num_steps: int = 25,
) -> dict:
    """
    Run SD generation on local Mac (MPS). Slow but works offline.
    """
    from diffusion.pipeline import CineMorphDiffusion

    logger.warning(
        "Running generation locally on Mac — this will be slow and memory-heavy. "
        "Set CINEMORPH_API_URL to use Kaggle GPU instead."
    )

    diff = CineMorphDiffusion(lora_path=lora_path)
    results = diff.generate(
        panels,
        session_id=session_id,
        guidance_scale=guidance_scale,
        num_steps=num_steps,
        save=True,
    )

    panel_paths = {}
    images = []
    for panel, image, path in results:
        if path:
            panel_paths[panel.panel_index] = str(path)
        images.append(image)

    grid_path = diff.generator.save_storyboard_grid(images, session_id)
    return {
        "panel_paths": panel_paths,
        "grid_path": str(grid_path),
        "elapsed_s": 0,
    }


# ── Unified entry point ───────────────────────────────────────────────────────

def generate(
    state: CineMorphState,
    user_edits: Optional[dict[int, str]] = None,
) -> dict:
    """
    Generate storyboard panels. Automatically chooses API or local mode.

    Returns:
        dict with panel_paths, grid_path, elapsed_s
    """
    user_edits = user_edits or {}

    # Apply user edits to panel prompts
    panels = [StoryboardPanel.from_dict(p) for p in state.panels]
    for p in panels:
        if p.panel_index in user_edits:
            p.prompt = user_edits[p.panel_index]

    style_dec = state.style_decision or {}
    guidance_scale = style_dec.get("guidance_scale", 7.5)
    num_steps = style_dec.get("num_inference_steps", 25)

    if is_api_mode():
        logger.info(f"Generation mode: API ({API_URL})")
        return generate_via_api(
            panels, state.session_id,
            guidance_scale=guidance_scale,
            num_steps=num_steps,
        )
    else:
        logger.info("Generation mode: local (MPS)")
        return generate_locally(
            panels, state.session_id,
            lora_path=state.lora_path,
            guidance_scale=guidance_scale,
            num_steps=num_steps,
        )


def check_api_health() -> dict:
    """Check if the Kaggle API server is reachable."""
    if not is_api_mode():
        return {"mode": "local", "api_url": None}
    try:
        import urllib.request
        with urllib.request.urlopen(f"{API_URL}/health", timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return {"mode": "api", "api_url": API_URL, **data}
    except Exception as e:
        return {"mode": "api", "api_url": API_URL, "error": str(e)}
