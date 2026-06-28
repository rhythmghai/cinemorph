"""
Phase 4 — Diffusion Pipeline Facade
=====================================
Single import point for all diffusion operations.
Agents and UI import only this.

    from diffusion.pipeline import CineMorphDiffusion

    diff = CineMorphDiffusion()
    panels = diff.decompose("A noir detective walks into a rainy alley at midnight.")
    results = diff.generate(panels, session_id="demo_01")
    grid = diff.make_grid(results, session_id="demo_01")
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from loguru import logger
from PIL import Image

from diffusion.scene_decomposer import StoryboardPanel, get_decomposer
from diffusion.storyboard_generator import StoryboardGenerator, OUTPUT_DIR, GEN_CFG
from diffusion.controlnet_conditioner import ControlNetConditioner, ConditioningMode


class CineMorphDiffusion:
    """
    Unified diffusion interface for CineMorph.

    Lifecycle
    ---------
    1. Instantiate (lazy — nothing loads until first call).
    2. decompose(story)          → list[StoryboardPanel]
    3. generate(panels)          → list[(panel, image, path)]
    4. generate_conditioned(...) → list[(panel, image, path)]  (with ControlNet)
    5. make_grid(results)        → PIL.Image grid

    The generator is loaded lazily on first generate() call so importing
    this module doesn't trigger a 4GB model download.
    """

    def __init__(
        self,
        model_id: str = GEN_CFG.model_id,
        lora_path: Optional[str] = None,
        use_llm_decomposer: bool = True,
        max_panels: int = 6,
    ):
        self.model_id = model_id
        self.lora_path = lora_path
        self.max_panels = max_panels
        self.use_llm_decomposer = use_llm_decomposer

        self._decomposer = None
        self._generator: Optional[StoryboardGenerator] = None
        self._conditioner: Optional[ControlNetConditioner] = None

    # ── Lazy loaders ──────────────────────────────────────────────────────────

    @property
    def decomposer(self):
        if self._decomposer is None:
            self._decomposer = get_decomposer(
                use_llm=self.use_llm_decomposer,
                max_panels=self.max_panels,
            )
        return self._decomposer

    @property
    def generator(self) -> StoryboardGenerator:
        if self._generator is None:
            self._generator = StoryboardGenerator(
                model_id=self.model_id,
                lora_path=self.lora_path,
            )
        return self._generator

    def get_conditioner(self, mode: str = "canny") -> ControlNetConditioner:
        if self._conditioner is None or self._conditioner.mode.value != mode:
            self._conditioner = ControlNetConditioner(mode=mode)
        return self._conditioner

    # ── Public API ────────────────────────────────────────────────────────────

    def decompose(self, story: str, style_hint: str = "") -> list[StoryboardPanel]:
        """Split story into storyboard panel prompts."""
        panels = self.decomposer.decompose(story, style_hint=style_hint)
        for p in panels:
            logger.info(
                f"  Panel {p.panel_index} [{p.shot_type.value}]: {p.subject}"
            )
        return panels

    def generate(
        self,
        panels: list[StoryboardPanel],
        session_id: Optional[str] = None,
        save: bool = True,
        **kwargs,
    ) -> list[tuple[StoryboardPanel, Image.Image, Optional[Path]]]:
        """Generate storyboard panels without ControlNet conditioning."""
        return self.generator.generate_panels(
            panels, session_id=session_id, save=save, **kwargs
        )

    def generate_conditioned(
        self,
        panels: list[StoryboardPanel],
        reference_image: Image.Image,
        session_id: Optional[str] = None,
        conditioning_mode: str = "canny",
        controlnet_scale: float = 0.8,
        save: bool = True,
        **kwargs,
    ) -> list[tuple[StoryboardPanel, Image.Image, Optional[Path]]]:
        """Generate storyboard panels conditioned on a reference image."""
        conditioner = self.get_conditioner(mode=conditioning_mode)
        return conditioner.generate_conditioned(
            panels,
            reference_image=reference_image,
            session_id=session_id or "session",
            controlnet_scale=controlnet_scale,
            save=save,
            **kwargs,
        )

    def make_grid(
        self,
        results: list[tuple[StoryboardPanel, Image.Image, Optional[Path]]],
        session_id: str = "session",
    ) -> Image.Image:
        """Create a grid image from generation results."""
        images = [img for _, img, _ in results]
        return self.generator.save_storyboard_grid(images, session_id)

    def run(
        self,
        story: str,
        session_id: Optional[str] = None,
        style_hint: str = "",
        reference_image: Optional[Image.Image] = None,
        conditioning_mode: str = "canny",
        use_controlnet: bool = False,
    ) -> dict:
        """
        End-to-end: story text → storyboard grid image.
        This is what the LangGraph orchestrator calls.

        Returns
        -------
        dict with keys:
          panels   : list[StoryboardPanel]
          results  : list[(panel, image, path)]
          grid     : PIL.Image
          session_id: str
        """
        import uuid
        session_id = session_id or str(uuid.uuid4())[:8]

        logger.info(f"CineMorphDiffusion.run() | session={session_id}")

        panels = self.decompose(story, style_hint=style_hint)

        if use_controlnet and reference_image is not None:
            results = self.generate_conditioned(
                panels,
                reference_image=reference_image,
                session_id=session_id,
                conditioning_mode=conditioning_mode,
            )
        else:
            results = self.generate(panels, session_id=session_id)

        grid = self.make_grid(results, session_id=session_id)

        return {
            "panels": panels,
            "results": results,
            "grid": grid,
            "session_id": session_id,
        }
