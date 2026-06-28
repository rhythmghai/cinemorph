"""
Phase 3 — LangGraph Orchestrator
==================================
Wires all 4 agents into a StateGraph with a human-in-the-loop checkpoint.

Graph topology:
  START
    ↓
  scene_decomposer          (Agent 1 — split story)
    ↓
  clip_retriever            (Agent 2 — parallel RAG per panel)
    ↓
  style_agent               (Agent 3 — decide style + enrich prompts)
    ↓
  human_review              (INTERRUPT — user approves or edits panels)
    ↓  [approved]
  generation                (calls CineMorphDiffusion.run())
    ↓
  continuity_checker        (Agent 4 — CLIP similarity across panels)
    ↓
  END

Human-in-the-loop:
  LangGraph's interrupt_before=["generation"] pauses the graph at the
  generation node. The Gradio UI reads the current state, displays panel
  prompts for review, and resumes with state.approved=True (or with
  user_edits populated).

Parallelism:
  - clip_retriever runs panel retrievals in parallel (ThreadPoolExecutor inside agent)
  - continuity_checker runs pair scoring in parallel (ThreadPoolExecutor inside agent)
  - generation runs panel generation in parallel (ThreadPoolExecutor inside StoryboardGenerator)

Usage
-----
  from agents.orchestrator import CineMorphOrchestrator

  orch = CineMorphOrchestrator()

  # Auto-approve mode (no human checkpoint) — for testing
  result = orch.run(
      story="A detective walks into a rainy alley...",
      style_hint="noir",
      auto_approve=True,
  )

  # Human-in-the-loop mode — for Gradio UI
  state = orch.start(story, style_hint)  # runs up to human checkpoint
  # ... UI shows state.panels for review ...
  result = orch.resume(state, approved=True, user_edits={})
"""

from __future__ import annotations

import uuid
from typing import Optional

from loguru import logger

from agents.state import CineMorphState, PipelineStage
from agents.scene_decomposer_agent import scene_decomposer_agent
from agents.clip_retriever_agent import clip_retriever_agent
from agents.style_agent import style_agent
from agents.continuity_checker_agent import continuity_checker_agent


# ── Generation node (not a separate agent file — thin wrapper) ────────────────

def generation_node(state: CineMorphState) -> CineMorphState:
    """
    LangGraph node: generate panel images using CineMorphDiffusion.
    Applies user edits to prompts before generation if provided.
    """
    state.log("GenerationNode: starting")

    try:
        from diffusion.pipeline import CineMorphDiffusion
        from diffusion.scene_decomposer import StoryboardPanel

        # Apply user edits to panel prompts
        panels_data = list(state.panels)
        for panel_idx, new_prompt in state.user_edits.items():
            for p in panels_data:
                if p["panel_index"] == panel_idx:
                    p["prompt"] = new_prompt
                    state.log(f"  GenerationNode: panel {panel_idx} prompt overridden by user")

        panels = [StoryboardPanel.from_dict(p) for p in panels_data]

        # Get style decision parameters
        style_dec = state.style_decision or {}
        guidance_scale      = style_dec.get("guidance_scale", 7.5)
        num_inference_steps = style_dec.get("num_inference_steps", 25)

        lora_path = state.lora_path if state.use_lora else None

        diff = CineMorphDiffusion(lora_path=lora_path)
        results = diff.generate(
            panels,
            session_id=state.session_id,
            guidance_scale=guidance_scale,
            num_steps=num_inference_steps,
            save=True,
        )

        # Store generated paths
        for panel, image, path in results:
            if path:
                state.generated_panel_paths[panel.panel_index] = str(path)

        # Build grid
        images = [img for _, img, _ in results]
        grid_path = diff.generator.save_storyboard_grid(images, state.session_id)
        state.storyboard_grid_path = str(grid_path)

        state.stage = PipelineStage.GENERATED
        state.log(
            f"GenerationNode: {len(results)} panels generated | "
            f"grid={state.storyboard_grid_path}"
        )

    except Exception as e:
        state.error(f"GenerationNode failed: {e}")

    return state


# ── Human review node ─────────────────────────────────────────────────────────

def human_review_node(state: CineMorphState) -> CineMorphState:
    """
    Marks state as awaiting human approval.
    In Gradio UI mode: graph is interrupted here and this state is returned.
    In auto-approve mode: orchestrator sets approved=True and skips.
    """
    state.stage = PipelineStage.AWAITING_HUMAN
    state.log("HumanReviewNode: awaiting user approval of panel prompts")
    return state


# ── Routing functions ─────────────────────────────────────────────────────────

def should_generate(state: CineMorphState) -> str:
    """Route after human review: generate if approved, else end."""
    if state.stage == PipelineStage.ERROR:
        return "end"
    if state.approved:
        return "generate"
    return "end"


def after_generation(state: CineMorphState) -> str:
    """Always run continuity check after successful generation."""
    if state.stage == PipelineStage.ERROR:
        return "end"
    return "check"


# ── Orchestrator ──────────────────────────────────────────────────────────────

class CineMorphOrchestrator:
    """
    Main orchestrator. Builds and runs the LangGraph StateGraph.

    Two modes:
      1. auto_approve=True  — runs the full pipeline end-to-end (testing/API)
      2. auto_approve=False — pauses at human_review, returns state for UI

    Usage
    -----
    Auto mode:
      orch = CineMorphOrchestrator()
      result = orch.run("A detective in the rain...", style_hint="noir", auto_approve=True)
      print(result.storyboard_grid_path)

    UI mode:
      state = orch.start("A detective in the rain...", style_hint="noir")
      # show state.panels to user in Gradio
      result = orch.resume(state, approved=True, user_edits={0: "new prompt for panel 0"})
    """

    def __init__(self, lora_path: Optional[str] = None):
        self.lora_path = lora_path
        self._graph = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph StateGraph."""
        try:
            from langgraph.graph import StateGraph, END
        except ImportError:
            logger.warning(
                "langgraph not installed — using fallback sequential runner. "
                "Install with: pip install langgraph"
            )
            return None

        # LangGraph requires a TypedDict or dataclass for state.
        # We use a dict-based wrapper since CineMorphState is a dataclass.
        from typing import TypedDict, Any, Annotated
        import operator

        class GraphState(TypedDict):
            data: dict   # holds the serialised CineMorphState dict

        def wrap(fn):
            """Wrap a CineMorphState function for LangGraph dict interface."""
            def node(state: dict) -> dict:
                cs = CineMorphState.from_dict(state["data"])
                cs = fn(cs)
                return {"data": cs.to_dict()}
            node.__name__ = fn.__name__
            return node

        graph = StateGraph(GraphState)

        graph.add_node("decompose",    wrap(scene_decomposer_agent))
        graph.add_node("retrieve",     wrap(clip_retriever_agent))
        graph.add_node("style",        wrap(style_agent))
        graph.add_node("human_review", wrap(human_review_node))
        graph.add_node("generate",     wrap(generation_node))
        graph.add_node("check",        wrap(continuity_checker_agent))

        graph.set_entry_point("decompose")
        graph.add_edge("decompose", "retrieve")
        graph.add_edge("retrieve",  "style")
        graph.add_edge("style",     "human_review")

        graph.add_conditional_edges(
            "human_review",
            lambda s: should_generate(CineMorphState.from_dict(s["data"])),
            {"generate": "generate", "end": END},
        )
        graph.add_conditional_edges(
            "generate",
            lambda s: after_generation(CineMorphState.from_dict(s["data"])),
            {"check": "check", "end": END},
        )
        graph.add_edge("check", END)

        return graph.compile()

    # ── Public API ────────────────────────────────────────────────────────────

    def run(
        self,
        story: str,
        style_hint: str = "",
        session_id: Optional[str] = None,
        auto_approve: bool = True,
        lora_path: Optional[str] = None,
    ) -> CineMorphState:
        """
        Run the full pipeline end-to-end.
        auto_approve=True skips the human checkpoint.
        """
        session_id = session_id or str(uuid.uuid4())[:8]
        lora_path  = lora_path or self.lora_path

        state = CineMorphState(
            story=story,
            style_hint=style_hint,
            session_id=session_id,
            lora_path=lora_path,
            use_lora=lora_path is not None,
        )

        logger.info(f"CineMorphOrchestrator.run() | session={session_id}")

        if self._graph is not None:
            # LangGraph path
            state.approved = auto_approve
            graph_input = {"data": state.to_dict()}
            final = self._graph.invoke(graph_input)
            return CineMorphState.from_dict(final["data"])
        else:
            # Fallback sequential path (no langgraph installed)
            return self._run_sequential(state, auto_approve)

    def start(
        self,
        story: str,
        style_hint: str = "",
        session_id: Optional[str] = None,
        lora_path: Optional[str] = None,
    ) -> CineMorphState:
        """
        Run up to the human checkpoint and return state.
        Use in Gradio UI: show panels → user approves → call resume().
        """
        session_id = session_id or str(uuid.uuid4())[:8]
        state = CineMorphState(
            story=story,
            style_hint=style_hint,
            session_id=session_id,
            lora_path=lora_path or self.lora_path,
            use_lora=(lora_path or self.lora_path) is not None,
            approved=False,
        )
        # Run agents up to human_review
        state = scene_decomposer_agent(state)
        state = clip_retriever_agent(state)
        state = style_agent(state)
        state = human_review_node(state)
        return state

    def resume(
        self,
        state: CineMorphState,
        approved: bool,
        user_edits: Optional[dict[int, str]] = None,
    ) -> CineMorphState:
        """
        Resume after human review. Called by Gradio UI after user approves.
        """
        state.approved = approved
        state.user_edits = user_edits or {}

        if not approved:
            state.log("Pipeline cancelled by user")
            return state

        state = generation_node(state)
        state = continuity_checker_agent(state)
        state.stage = PipelineStage.DONE
        return state

    # ── Fallback sequential runner ────────────────────────────────────────────

    def _run_sequential(
        self, state: CineMorphState, auto_approve: bool
    ) -> CineMorphState:
        """Sequential fallback when langgraph is not installed."""
        logger.info("Running in sequential fallback mode (no LangGraph)")

        state = scene_decomposer_agent(state)
        if state.stage == PipelineStage.ERROR:
            return state

        state = clip_retriever_agent(state)
        if state.stage == PipelineStage.ERROR:
            return state

        state = style_agent(state)
        if state.stage == PipelineStage.ERROR:
            return state

        state = human_review_node(state)

        if auto_approve:
            state.approved = True

        if state.approved:
            state = generation_node(state)
            if state.stage != PipelineStage.ERROR:
                state = continuity_checker_agent(state)
                state.stage = PipelineStage.DONE

        return state