"""
Agent 2 — CLIP RAG Retriever
==============================
Reads:  state.panels, state.style_hint
Writes: state.panel_references, state.stage

Runs retrieval for all panels in parallel using ThreadPoolExecutor.
Each panel gets top-5 cinematic references from the 100K ChromaDB index.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger

from agents.state import CineMorphState, PanelReference, PipelineStage
from diffusion.scene_decomposer import StoryboardPanel


def clip_retriever_agent(state: CineMorphState) -> CineMorphState:
    """
    LangGraph node: retrieve cinematic references for each panel in parallel.
    """
    state.log("CLIPRetrieverAgent: starting")

    try:
        from clip_rag.pipeline import CineMorphRAG
        rag = CineMorphRAG()

        if not rag.is_indexed():
            state.log("CLIPRetrieverAgent: index empty — skipping retrieval")
            state.stage = PipelineStage.RETRIEVED
            return state

        panels = [StoryboardPanel.from_dict(p) for p in state.panels]

        def retrieve_for_panel(panel: StoryboardPanel) -> tuple[int, list[dict]]:
            """Retrieve references for a single panel."""
            # Use panel prompt as text query + style hint
            query_text = f"{panel.raw_sentence} {state.style_hint}".strip()
            results = rag.retrieve(
                text=query_text,
                top_k=5,
                style_filter=state.style_hint if state.style_hint else None,
            )

            refs = [
                PanelReference(
                    panel_index=panel.panel_index,
                    image_path=r.image_path,
                    score=r.score,
                    caption=r.captions[0] if r.captions else "",
                    style=r.style,
                    source=r.source,
                    rank=r.rank,
                ).__dict__
                for r in results
            ]
            return panel.panel_index, refs

        # Parallel retrieval — one thread per panel
        panel_references: dict[int, list[dict]] = {}

        with ThreadPoolExecutor(max_workers=min(len(panels), 4)) as executor:
            futures = {
                executor.submit(retrieve_for_panel, p): p.panel_index
                for p in panels
            }
            for future in as_completed(futures):
                panel_idx = futures[future]
                try:
                    idx, refs = future.result()
                    panel_references[idx] = refs
                    state.log(
                        f"  CLIPRetrieverAgent: panel {idx} → "
                        f"{len(refs)} references (top score: "
                        f"{refs[0]['score']:.3f if refs else 0:.3f})"
                    )
                except Exception as e:
                    state.log(f"  CLIPRetrieverAgent: panel {panel_idx} retrieval failed: {e}")
                    panel_references[panel_idx] = []

        state.panel_references = panel_references
        state.stage = PipelineStage.RETRIEVED
        state.log(f"CLIPRetrieverAgent: retrieved references for {len(panel_references)} panels")

    except Exception as e:
        state.error(f"CLIPRetrieverAgent failed: {e}")

    return state
