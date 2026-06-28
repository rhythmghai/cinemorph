"""
Agent 4 — Continuity Checker
==============================
Reads:  state.generated_panel_paths
Writes: state.continuity_report, state.stage

Runs AFTER generation. Computes CLIP similarity between adjacent panels
to detect visual inconsistencies (e.g. character changes, style drift).

Parallelism: computes all adjacent pairs concurrently with ThreadPoolExecutor.

Threshold: pairs with similarity < 0.25 are flagged.
  - Very dissimilar panels may indicate style drift or generation failure.
  - Report is surfaced in the Gradio UI for human review.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from agents.state import (
    CineMorphState, ContinuityReport,
    PanelContinuityScore, PipelineStage,
)


SIMILARITY_THRESHOLD = 0.25   # flag pairs below this


def continuity_checker_agent(state: CineMorphState) -> CineMorphState:
    """
    LangGraph node: check visual continuity across generated panels.
    """
    state.log("ContinuityCheckerAgent: starting")

    paths = state.generated_panel_paths
    if len(paths) < 2:
        state.log("ContinuityCheckerAgent: fewer than 2 panels, skipping")
        state.continuity_report = ContinuityReport(
            overall_pass=True,
            recommendation="Only one panel generated, no continuity check needed."
        ).__dict__
        state.stage = PipelineStage.CHECKED
        return state

    try:
        from clip_rag.embeddings.clip_encoder import CLIPEncoder
        encoder = CLIPEncoder()

        # Load panel images in index order
        sorted_indices = sorted(paths.keys())
        panel_images = []
        valid_indices = []

        for idx in sorted_indices:
            path = Path(paths[idx])
            if path.exists():
                panel_images.append(Image.open(path).convert("RGB"))
                valid_indices.append(idx)
            else:
                state.log(f"  ContinuityCheckerAgent: panel {idx} not found at {path}")

        if len(panel_images) < 2:
            state.log("ContinuityCheckerAgent: not enough valid panels")
            state.stage = PipelineStage.CHECKED
            return state

        # Encode all panels at once
        embeddings = encoder.encode_images(panel_images)   # [N, 768]

        # Compute adjacent-pair similarities in parallel
        pairs = [
            (valid_indices[i], valid_indices[i + 1], i, i + 1)
            for i in range(len(valid_indices) - 1)
        ]

        scores: list[PanelContinuityScore] = []

        def score_pair(pair):
            idx_a, idx_b, emb_a, emb_b = pair
            sim = float(np.dot(embeddings[emb_a], embeddings[emb_b]))
            flagged = sim < SIMILARITY_THRESHOLD
            return PanelContinuityScore(
                panel_a=idx_a,
                panel_b=idx_b,
                similarity=round(sim, 4),
                flagged=flagged,
            )

        with ThreadPoolExecutor(max_workers=len(pairs)) as executor:
            futures = {executor.submit(score_pair, p): p for p in pairs}
            for future in as_completed(futures):
                scores.append(future.result())

        scores.sort(key=lambda s: s.panel_a)

        # Build report
        flagged_pairs = [(s.panel_a, s.panel_b) for s in scores if s.flagged]
        avg_sim = float(np.mean([s.similarity for s in scores]))
        overall_pass = len(flagged_pairs) == 0

        recommendation = _build_recommendation(scores, flagged_pairs, avg_sim)

        report = ContinuityReport(
            scores=scores,
            avg_similarity=round(avg_sim, 4),
            flagged_pairs=flagged_pairs,
            overall_pass=overall_pass,
            recommendation=recommendation,
        )

        # Serialise scores list (dataclasses → dicts)
        report_dict = {
            "scores": [s.__dict__ for s in scores],
            "avg_similarity": report.avg_similarity,
            "flagged_pairs": report.flagged_pairs,
            "overall_pass": report.overall_pass,
            "recommendation": report.recommendation,
        }
        state.continuity_report = report_dict
        state.stage = PipelineStage.CHECKED

        state.log(
            f"ContinuityCheckerAgent: avg_similarity={avg_sim:.3f} "
            f"flagged={len(flagged_pairs)} pairs "
            f"pass={overall_pass}"
        )
        for s in scores:
            flag_str = " ⚠ FLAGGED" if s.flagged else ""
            state.log(
                f"  Panel {s.panel_a}↔{s.panel_b}: "
                f"similarity={s.similarity:.3f}{flag_str}"
            )
        state.log(f"  Recommendation: {recommendation}")

    except Exception as e:
        state.error(f"ContinuityCheckerAgent failed: {e}")

    return state


def _build_recommendation(
    scores: list[PanelContinuityScore],
    flagged_pairs: list[tuple],
    avg_sim: float,
) -> str:
    if not flagged_pairs:
        if avg_sim > 0.5:
            return "Excellent visual continuity across all panels."
        return "Good visual continuity. Minor style variation is acceptable."

    pair_strs = [f"panels {a}↔{b}" for a, b in flagged_pairs]
    return (
        f"Low visual similarity detected between {', '.join(pair_strs)}. "
        f"Consider regenerating those panels or adjusting the style prompt."
    )
