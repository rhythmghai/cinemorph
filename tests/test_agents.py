"""
Tests — Week 3 LangGraph Orchestrator
=======================================
All tests run without GPU, ChromaDB, or LangGraph installed.
All agents are tested with mocked dependencies.

Run: pytest tests/test_agents.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from PIL import Image
import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def base_state():
    from agents.state import CineMorphState
    return CineMorphState(
        story=(
            "A detective steps out of his car into a rain-soaked alley. "
            "He pulls his coat tight, scanning the shadows for movement. "
            "A flicker of light catches his eye from a broken window above. "
            "He reaches for his gun, heart pounding in the silence."
        ),
        style_hint="noir",
        session_id="test_session",
    )

@pytest.fixture
def decomposed_state(base_state):
    from agents.scene_decomposer_agent import scene_decomposer_agent
    return scene_decomposer_agent(base_state)

@pytest.fixture
def mock_panel_references():
    return {
        0: [{"panel_index": 0, "image_path": "/fake/0.jpg", "score": 0.85,
             "caption": "rain soaked street at night", "style": None,
             "source": "coco", "rank": 1}],
        1: [{"panel_index": 1, "image_path": "/fake/1.jpg", "score": 0.72,
             "caption": "man in dark coat walking", "style": None,
             "source": "coco", "rank": 1}],
    }


# ── Unit: State ───────────────────────────────────────────────────────────────

class TestCineMorphState:
    def test_default_stage_is_init(self, base_state):
        from agents.state import PipelineStage
        assert base_state.stage == PipelineStage.INIT

    def test_log_appends_to_agent_logs(self, base_state):
        base_state.log("test message")
        assert "test message" in base_state.agent_logs

    def test_error_sets_error_stage(self, base_state):
        from agents.state import PipelineStage
        base_state.error("something broke")
        assert base_state.stage == PipelineStage.ERROR
        assert "something broke" in base_state.errors

    def test_serialise_roundtrip(self, base_state):
        from agents.state import CineMorphState, PipelineStage
        d = base_state.to_dict()
        s2 = CineMorphState.from_dict(d)
        assert s2.story == base_state.story
        assert s2.stage == PipelineStage.INIT
        assert s2.session_id == base_state.session_id

    def test_error_state_survives_roundtrip(self, base_state):
        from agents.state import CineMorphState, PipelineStage
        base_state.error("test error")
        d = base_state.to_dict()
        s2 = CineMorphState.from_dict(d)
        assert s2.stage == PipelineStage.ERROR
        assert "test error" in s2.errors


# ── Unit: Scene Decomposer Agent ──────────────────────────────────────────────

class TestSceneDecomposerAgent:
    def test_decompose_sets_panels(self, base_state):
        from agents.scene_decomposer_agent import scene_decomposer_agent
        from agents.state import PipelineStage
        result = scene_decomposer_agent(base_state)
        assert len(result.panels) >= 2
        assert result.n_panels == len(result.panels)
        assert result.stage == PipelineStage.DECOMPOSED

    def test_panels_are_dicts(self, base_state):
        from agents.scene_decomposer_agent import scene_decomposer_agent
        result = scene_decomposer_agent(base_state)
        for p in result.panels:
            assert isinstance(p, dict)
            assert "prompt" in p
            assert "panel_index" in p
            assert "shot_type" in p

    def test_first_panel_is_wide(self, base_state):
        from agents.scene_decomposer_agent import scene_decomposer_agent
        result = scene_decomposer_agent(base_state)
        assert result.panels[0]["shot_type"] == "WIDE"

    def test_style_hint_in_prompts(self, base_state):
        from agents.scene_decomposer_agent import scene_decomposer_agent
        result = scene_decomposer_agent(base_state)
        for p in result.panels:
            assert "noir" in p["prompt"].lower()

    def test_logs_are_recorded(self, base_state):
        from agents.scene_decomposer_agent import scene_decomposer_agent
        result = scene_decomposer_agent(base_state)
        assert any("SceneDecomposerAgent" in log for log in result.agent_logs)


# ── Unit: Style Agent ─────────────────────────────────────────────────────────

class TestStyleAgent:
    def test_style_decision_set(self, decomposed_state, mock_panel_references):
        from agents.style_agent import style_agent
        from agents.state import PipelineStage
        decomposed_state.panel_references = mock_panel_references
        result = style_agent(decomposed_state)
        assert result.style_decision is not None
        assert "primary_style" in result.style_decision
        assert result.stage == PipelineStage.STYLE_DECIDED

    def test_noir_hint_gives_noir_style(self, decomposed_state, mock_panel_references):
        from agents.style_agent import style_agent
        decomposed_state.panel_references = mock_panel_references
        result = style_agent(decomposed_state)
        assert result.style_decision["primary_style"] == "noir"

    def test_lora_trigger_in_prompts(self, decomposed_state, mock_panel_references):
        from agents.style_agent import style_agent
        decomposed_state.panel_references = mock_panel_references
        result = style_agent(decomposed_state)
        trigger = result.style_decision["lora_trigger"]
        for p in result.panels:
            assert trigger in p["prompt"]

    def test_rationale_is_non_empty(self, decomposed_state, mock_panel_references):
        from agents.style_agent import style_agent
        decomposed_state.panel_references = mock_panel_references
        result = style_agent(decomposed_state)
        assert len(result.style_decision["rationale"]) > 0

    def test_no_references_uses_keyword_fallback(self, decomposed_state):
        from agents.style_agent import style_agent
        decomposed_state.panel_references = {}
        result = style_agent(decomposed_state)
        # "noir" should still be detected from panel prompts
        assert result.style_decision["primary_style"] in ["noir", "cinematic"]

    def test_fantasy_hint_gives_fantasy_style(self, base_state):
        from agents.scene_decomposer_agent import scene_decomposer_agent
        from agents.style_agent import style_agent
        base_state.style_hint = "fantasy"
        base_state.story = "A warrior faces a dragon in an ancient forest."
        state = scene_decomposer_agent(base_state)
        state.panel_references = {}
        result = style_agent(state)
        assert result.style_decision["primary_style"] == "fantasy"


# ── Unit: Continuity Checker Agent ────────────────────────────────────────────

class TestContinuityCheckerAgent:
    def test_fewer_than_two_panels_passes(self, base_state):
        from agents.continuity_checker_agent import continuity_checker_agent
        from agents.state import PipelineStage
        base_state.generated_panel_paths = {0: "/fake/panel_00.png"}
        result = continuity_checker_agent(base_state)
        assert result.stage == PipelineStage.CHECKED
        assert result.continuity_report["overall_pass"] is True

    def test_missing_images_handled_gracefully(self, base_state):
        from agents.continuity_checker_agent import continuity_checker_agent
        from agents.state import PipelineStage as PS
        base_state.generated_panel_paths = {
            0: "/nonexistent/panel_00.png",
            1: "/nonexistent/panel_01.png",
        }
        # Files don't exist so CLIPEncoder never gets called — agent handles gracefully
        result = continuity_checker_agent(base_state)
        assert result.stage in [PS.CHECKED, PS.ERROR]

    def test_similarity_score_range(self):
        """Cosine similarity of normalised vectors is always in [-1, 1]."""
        import numpy as np
        a = np.random.randn(768).astype(np.float32)
        b = np.random.randn(768).astype(np.float32)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        sim = float(np.dot(a, b))
        assert -1.0 <= sim <= 1.0

    def test_flagging_below_threshold(self):
        from agents.continuity_checker_agent import SIMILARITY_THRESHOLD
        from agents.state import PanelContinuityScore
        score = PanelContinuityScore(panel_a=0, panel_b=1, similarity=0.10)
        score.flagged = score.similarity < SIMILARITY_THRESHOLD
        assert score.flagged is True

    def test_not_flagged_above_threshold(self):
        from agents.continuity_checker_agent import SIMILARITY_THRESHOLD
        from agents.state import PanelContinuityScore
        score = PanelContinuityScore(panel_a=0, panel_b=1, similarity=0.80)
        score.flagged = score.similarity < SIMILARITY_THRESHOLD
        assert score.flagged is False


# ── Unit: Orchestrator (sequential fallback mode) ─────────────────────────────

class TestOrchestratorSequential:
    def _make_orch(self):
        """Create orchestrator that always uses sequential fallback."""
        from agents.orchestrator import CineMorphOrchestrator
        orch = CineMorphOrchestrator()
        orch._graph = None   # force sequential fallback
        return orch

    def test_start_returns_awaiting_human(self):
        from agents.state import PipelineStage
        orch = self._make_orch()

        with patch("agents.clip_retriever_agent.clip_retriever_agent",
                   side_effect=lambda s: (setattr(s, 'panel_references', {}) or s)):
            state = orch.start(
                story="A detective walks into a rainy alley.",
                style_hint="noir",
            )

        assert state.stage == PipelineStage.AWAITING_HUMAN
        assert len(state.panels) >= 1

    def test_resume_cancelled(self):
        from agents.orchestrator import CineMorphOrchestrator
        from agents.state import CineMorphState, PipelineStage

        orch = CineMorphOrchestrator()
        state = CineMorphState(
            story="test", session_id="t1",
            stage=PipelineStage.AWAITING_HUMAN,
            panels=[],
        )
        result = orch.resume(state, approved=False)
        assert result.approved is False

    @pytest.mark.integration
    def test_user_edits_applied(self):
        from agents.orchestrator import generation_node
        from agents.state import CineMorphState
        from diffusion.scene_decomposer import RuleBasedDecomposer, StoryboardPanel, ShotType

        story = (
            "A detective steps into the rain-soaked alley at midnight. "
            "He draws his gun, scanning the darkness carefully."
        )
        panels = RuleBasedDecomposer(max_panels=2).decompose(story)
        while len(panels) < 2:
            panels.append(StoryboardPanel(
                panel_index=len(panels), subject="extra scene",
                prompt="a cinematic scene", negative_prompt="blurry",
                shot_type=ShotType.MEDIUM,
            ))

        state = CineMorphState(
            story=story, session_id="edit_test",
            panels=[p.to_dict() for p in panels],
            approved=True,
            user_edits={0: "CUSTOM PROMPT FOR PANEL ZERO"},
        )

        mock_diff = MagicMock()
        mock_img = Image.new("RGB", (512, 512))
        mock_diff.generate.return_value = [
            (panels[0], mock_img, Path("/tmp/p0.png")),
            (panels[1], mock_img, Path("/tmp/p1.png")),
        ]
        mock_diff.generator.save_storyboard_grid.return_value = Path("/tmp/grid.png")

        with patch("agents.orchestrator.CineMorphDiffusion", return_value=mock_diff):
            result = generation_node(state)

        call_args = mock_diff.generate.call_args
        generated_panels = call_args[0][0]
        assert generated_panels[0].prompt == "CUSTOM PROMPT FOR PANEL ZERO"

    @pytest.mark.integration
    def test_full_pipeline_auto_approve(self):
        from agents.state import PipelineStage, CineMorphState
        from diffusion.scene_decomposer import RuleBasedDecomposer, StoryboardPanel, ShotType
        import numpy as np

        orch = self._make_orch()
        mock_img = Image.new("RGB", (512, 512))

        story = (
            "A detective steps into the rain-soaked alley at midnight. "
            "He draws his gun, scanning the darkness carefully."
        )
        panels = RuleBasedDecomposer(max_panels=2).decompose(story)
        while len(panels) < 2:
            panels.append(StoryboardPanel(
                panel_index=len(panels), subject="extra",
                prompt="cinematic scene", negative_prompt="blurry",
                shot_type=ShotType.MEDIUM,
            ))

        mock_diff = MagicMock()
        mock_diff.generate.return_value = [
            (panels[0], mock_img, Path("/tmp/p0.png")),
            (panels[1], mock_img, Path("/tmp/p1.png")),
        ]
        mock_diff.generator.save_storyboard_grid.return_value = Path("/tmp/grid.png")

        fake_embeds = np.random.randn(2, 768).astype("float32")
        fake_embeds /= np.linalg.norm(fake_embeds, axis=1, keepdims=True)

        with patch("agents.orchestrator.CineMorphDiffusion", return_value=mock_diff), \
             patch("agents.clip_retriever_agent.CineMorphRAG") as mock_rag, \
             patch("clip_rag.embeddings.clip_encoder.CLIPEncoder") as mock_enc_cls:

            mock_rag.return_value.is_indexed.return_value = False
            mock_enc = MagicMock()
            mock_enc.encode_images.return_value = fake_embeds
            mock_enc_cls.return_value = mock_enc

            state = CineMorphState(
                story=story, style_hint="noir", session_id="auto_test"
            )
            result = orch._run_sequential(state, auto_approve=True)

        assert result.approved is True
        assert result.stage in [PipelineStage.DONE, PipelineStage.CHECKED,
                                 PipelineStage.ERROR]