"""
Agent 1 — Scene Decomposer
===========================
Reads:  state.story, state.style_hint
Writes: state.panels, state.n_panels, state.stage
"""

from __future__ import annotations
from loguru import logger
from agents.state import CineMorphState, PipelineStage


def scene_decomposer_agent(state: CineMorphState) -> CineMorphState:
    """
    LangGraph node: split story into structured storyboard panels.
    Uses LLMDecomposer if OPENAI_API_KEY set, else RuleBasedDecomposer.
    """
    state.log("SceneDecomposerAgent: starting")

    try:
        from diffusion.scene_decomposer import get_decomposer
        decomposer = get_decomposer(use_llm=True, max_panels=6)
        panels = decomposer.decompose(state.story, style_hint=state.style_hint)

        state.panels = [p.to_dict() for p in panels]
        state.n_panels = len(panels)
        state.stage = PipelineStage.DECOMPOSED

        state.log(f"SceneDecomposerAgent: {len(panels)} panels decomposed")
        for p in panels:
            state.log(f"  Panel {p.panel_index} [{p.shot_type.value}]: {p.subject}")

    except Exception as e:
        state.error(f"SceneDecomposerAgent failed: {e}")

    return state
