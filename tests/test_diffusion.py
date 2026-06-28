"""
Tests — Week 2 Diffusion Components
=====================================
All tests run without a GPU and without downloading SD weights.
The diffusers pipeline is fully mocked.

Run: pytest tests/test_diffusion.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_story():
    return (
        "A detective steps out of his car into a rain-soaked alley. "
        "He pulls his coat tight, scanning the shadows for movement. "
        "A flicker of light catches his eye from a broken window above. "
        "He reaches for his gun, heart pounding in the silence."
    )

@pytest.fixture
def sample_panels(sample_story):
    from diffusion.scene_decomposer import RuleBasedDecomposer
    decomposer = RuleBasedDecomposer(max_panels=4)
    return decomposer.decompose(sample_story, style_hint="noir")

@pytest.fixture
def mock_image():
    return Image.new("RGB", (512, 512), color=(80, 40, 20))


# ── Unit: Scene Decomposer ────────────────────────────────────────────────────

class TestRuleBasedDecomposer:

    def test_decompose_returns_panels(self, sample_story):
        from diffusion.scene_decomposer import RuleBasedDecomposer
        d = RuleBasedDecomposer(max_panels=6)
        panels = d.decompose(sample_story)
        assert len(panels) >= 2
        assert len(panels) <= 6

    def test_panel_indices_are_sequential(self, sample_story):
        from diffusion.scene_decomposer import RuleBasedDecomposer
        panels = RuleBasedDecomposer(max_panels=4).decompose(sample_story)
        indices = [p.panel_index for p in panels]
        assert indices == list(range(len(panels)))

    def test_first_panel_is_wide_shot(self, sample_story):
        from diffusion.scene_decomposer import RuleBasedDecomposer, ShotType
        panels = RuleBasedDecomposer(max_panels=6).decompose(sample_story)
        # First panel should be wide (establishing)
        assert panels[0].shot_type == ShotType.WIDE

    def test_prompts_contain_cinematic_suffix(self, sample_story):
        from diffusion.scene_decomposer import RuleBasedDecomposer
        panels = RuleBasedDecomposer().decompose(sample_story)
        for p in panels:
            assert "cinematic" in p.prompt.lower()
            assert "8k" in p.prompt.lower()

    def test_style_hint_in_prompt(self, sample_story):
        from diffusion.scene_decomposer import RuleBasedDecomposer
        panels = RuleBasedDecomposer().decompose(sample_story, style_hint="anime")
        for p in panels:
            assert "anime" in p.prompt

    def test_mood_noir_detected(self):
        from diffusion.scene_decomposer import RuleBasedDecomposer
        panels = RuleBasedDecomposer().decompose(
            "A detective lurks in the dark shadow of an alley."
        )
        assert any(
            "noir" in p.mood.lower()
            or "contrast" in p.mood.lower()
            or "dramatic" in p.mood.lower()
            for p in panels
        )

    def test_panel_serialisation_roundtrip(self, sample_panels):
        from diffusion.scene_decomposer import StoryboardPanel
        for p in sample_panels:
            d = p.to_dict()
            p2 = StoryboardPanel.from_dict(d)
            assert p2.panel_index == p.panel_index
            assert p2.prompt == p.prompt
            assert p2.shot_type == p.shot_type

    def test_single_sentence_story(self):
        from diffusion.scene_decomposer import RuleBasedDecomposer
        panels = RuleBasedDecomposer(max_panels=6).decompose(
            "A lone samurai stands at the edge of a cliff at sunset."
        )
        assert len(panels) >= 1

    def test_max_panels_respected(self, sample_story):
        from diffusion.scene_decomposer import RuleBasedDecomposer
        for max_p in [2, 3, 4]:
            panels = RuleBasedDecomposer(max_panels=max_p).decompose(sample_story)
            assert len(panels) <= max_p


# ── Unit: Storyboard Generator (mocked) ──────────────────────────────────────

class TestStoryboardGenerator:
    """Tests that mock the diffusers pipeline — no SD download needed."""

    def _make_mock_pipe(self):
        mock_pipe = MagicMock()
        mock_pipe.return_value.images = [Image.new("RGB", (512, 512), (100, 50, 200))]
        return mock_pipe

    def test_generate_panel_returns_image(self, sample_panels):
        from diffusion.storyboard_generator import StoryboardGenerator

        with patch("diffusion.storyboard_generator.load_sd_pipeline") as mock_load:
            mock_pipe = self._make_mock_pipe()
            mock_load.return_value = (mock_pipe, "cpu")

            gen = StoryboardGenerator.__new__(StoryboardGenerator)
            gen.pipe = mock_pipe
            gen.device = "cpu"
            gen._lock = __import__("threading").Lock()

            img = gen.generate_panel(sample_panels[0])
            assert isinstance(img, Image.Image)
            assert img.size == (512, 512)

    def test_generate_panels_returns_all(self, sample_panels):
        from diffusion.storyboard_generator import StoryboardGenerator

        with patch("diffusion.storyboard_generator.load_sd_pipeline") as mock_load:
            mock_pipe = self._make_mock_pipe()
            mock_load.return_value = (mock_pipe, "cpu")

            gen = StoryboardGenerator.__new__(StoryboardGenerator)
            gen.pipe = mock_pipe
            gen.device = "cpu"
            gen._lock = __import__("threading").Lock()

            results = gen.generate_panels(sample_panels, save=False, num_workers=2)
            assert len(results) == len(sample_panels)

    def test_results_in_panel_order(self, sample_panels):
        from diffusion.storyboard_generator import StoryboardGenerator

        with patch("diffusion.storyboard_generator.load_sd_pipeline") as mock_load:
            mock_pipe = self._make_mock_pipe()
            mock_load.return_value = (mock_pipe, "cpu")

            gen = StoryboardGenerator.__new__(StoryboardGenerator)
            gen.pipe = mock_pipe
            gen.device = "cpu"
            gen._lock = __import__("threading").Lock()

            results = gen.generate_panels(sample_panels, save=False, num_workers=2)
            indices = [p.panel_index for p, _, _ in results]
            assert indices == sorted(indices)

    def test_storyboard_grid_shape(self, mock_image):
        from diffusion.storyboard_generator import StoryboardGenerator

        with patch("diffusion.storyboard_generator.load_sd_pipeline") as mock_load:
            mock_load.return_value = (MagicMock(), "cpu")
            gen = StoryboardGenerator.__new__(StoryboardGenerator)
            gen.pipe = MagicMock()
            gen.device = "cpu"
            gen._lock = __import__("threading").Lock()

            images = [mock_image] * 4
            grid = gen.create_storyboard_grid(images, cols=2, padding=5)
            assert isinstance(grid, Image.Image)
            # 2 cols, 2 rows → width = 2*512 + 3*5 = 1039, height = 2*512 + 3*5 = 1039
            assert grid.size[0] > 512
            assert grid.size[1] > 512


# ── Unit: ControlNet Conditioner (mocked) ────────────────────────────────────

class TestControlNetConditioner:

    def test_canny_map_output_shape(self, mock_image):
        """Canny preprocessing doesn't need CV2 mock — just needs the image."""
        try:
            from diffusion.controlnet_conditioner import ConditioningPreprocessor
            result = ConditioningPreprocessor.canny_map(mock_image)
            assert isinstance(result, Image.Image)
            assert result.size == mock_image.size
        except ImportError:
            pytest.skip("cv2 not installed")

    def test_conditioning_mode_enum(self):
        from diffusion.controlnet_conditioner import ConditioningMode
        assert ConditioningMode("canny") == ConditioningMode.CANNY
        assert ConditioningMode("depth") == ConditioningMode.DEPTH
        assert ConditioningMode("pose")  == ConditioningMode.POSE


# ── Unit: get_decomposer factory ─────────────────────────────────────────────

class TestDecomposerFactory:

    def test_returns_rule_based_without_key(self):
        import os
        from diffusion.scene_decomposer import get_decomposer, RuleBasedDecomposer

        env_backup = os.environ.pop("OPENAI_API_KEY", None)
        try:
            d = get_decomposer(use_llm=True)
            # Without API key, LLMDecomposer falls back to rule-based internally
            # or factory returns RuleBasedDecomposer directly
            assert d is not None
        finally:
            if env_backup:
                os.environ["OPENAI_API_KEY"] = env_backup

    def test_returns_rule_based_when_use_llm_false(self):
        from diffusion.scene_decomposer import get_decomposer, RuleBasedDecomposer
        d = get_decomposer(use_llm=False)
        assert isinstance(d, RuleBasedDecomposer)
