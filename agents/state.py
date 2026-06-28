"""
Phase 1 — CineMorph Graph State
=================================
The single typed state object that flows through every LangGraph node.

Design principles:
  - Every field is Optional with a default so nodes can be added incrementally
  - Agents read upstream fields and write their own output fields
  - No agent mutates another agent's output field
  - Human-in-the-loop fields (approved, user_edits) are set by interrupt nodes
  - All fields are JSON-serialisable so state can be checkpointed to disk

Flow:
  story (str)
    ↓ SceneDecomposerAgent
  panels (list[StoryboardPanel])
    ↓ CLIPRetrieverAgent (parallel per panel)
  panel_references (dict[int, list[RetrievalResult]])
    ↓ StyleAgent
  style_decision (StyleDecision)
    ↓ [HUMAN CHECKPOINT — approve / edit panels]
  approved (bool)
    ↓ ContinuityCheckerAgent (runs after generation)
  continuity_report (ContinuityReport)
    ↓ END
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
from pathlib import Path


# ── Enums ─────────────────────────────────────────────────────────────────────

class PipelineStage(str, Enum):
    INIT           = "init"
    DECOMPOSED     = "decomposed"
    RETRIEVED      = "retrieved"
    STYLE_DECIDED  = "style_decided"
    AWAITING_HUMAN = "awaiting_human"
    APPROVED       = "approved"
    GENERATED      = "generated"
    CHECKED        = "checked"
    DONE           = "done"
    ERROR          = "error"


# ── Sub-dataclasses ───────────────────────────────────────────────────────────

@dataclass
class PanelReference:
    """Cinematic reference retrieved for a single panel."""
    panel_index: int
    image_path: str
    score: float
    caption: str
    style: Optional[str] = None
    source: str = "coco"
    rank: int = 1


@dataclass
class StyleDecision:
    """Output of the Style Agent."""
    primary_style: str                        # e.g. "noir", "anime", "watercolor"
    lora_trigger: str                         # appended to every panel prompt
    cyclegan_style: Optional[str] = None      # if CycleGAN post-processing requested
    guidance_scale: float = 7.5
    num_inference_steps: int = 25
    rationale: str = ""                       # why this style was chosen


@dataclass
class PanelContinuityScore:
    """CLIP similarity score between adjacent panels."""
    panel_a: int
    panel_b: int
    similarity: float                         # cosine similarity [0, 1]
    flagged: bool = False                     # True if similarity < threshold


@dataclass
class ContinuityReport:
    """Output of the Continuity Checker Agent."""
    scores: list[PanelContinuityScore] = field(default_factory=list)
    avg_similarity: float = 0.0
    flagged_pairs: list[tuple[int, int]] = field(default_factory=list)
    overall_pass: bool = True
    recommendation: str = ""


# ── Main state ────────────────────────────────────────────────────────────────

@dataclass
class CineMorphState:
    """
    Complete pipeline state. Every LangGraph node reads and writes this.

    Immutability contract: nodes NEVER modify fields set by upstream nodes.
    Each node only writes its designated output fields (documented below).
    """

    # ── Input (set by user before graph run) ─────────────────────────────────
    story: str = ""                            # raw story text
    style_hint: str = ""                       # optional user style hint
    session_id: str = ""                       # unique run identifier
    use_controlnet: bool = False               # whether to use ControlNet
    use_lora: bool = True                      # whether to apply LoRA weights
    lora_path: Optional[str] = None            # path to LoRA weights

    # ── SceneDecomposerAgent output ───────────────────────────────────────────
    panels: list[dict] = field(default_factory=list)   # list of StoryboardPanel.to_dict()
    n_panels: int = 0

    # ── CLIPRetrieverAgent output ─────────────────────────────────────────────
    panel_references: dict[int, list[dict]] = field(default_factory=dict)
    # panel_index → list of PanelReference dicts

    # ── StyleAgent output ─────────────────────────────────────────────────────
    style_decision: Optional[dict] = None      # StyleDecision as dict

    # ── Human-in-the-loop ─────────────────────────────────────────────────────
    approved: bool = False
    user_edits: dict[int, str] = field(default_factory=dict)
    # panel_index → replacement prompt (if user edited)

    # ── Generation output ─────────────────────────────────────────────────────
    generated_panel_paths: dict[int, str] = field(default_factory=dict)
    # panel_index → absolute path to saved PNG
    storyboard_grid_path: Optional[str] = None

    # ── ContinuityCheckerAgent output ─────────────────────────────────────────
    continuity_report: Optional[dict] = None   # ContinuityReport as dict

    # ── Pipeline metadata ─────────────────────────────────────────────────────
    stage: PipelineStage = PipelineStage.INIT
    errors: list[str] = field(default_factory=list)
    agent_logs: list[str] = field(default_factory=list)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def log(self, message: str) -> None:
        from loguru import logger
        logger.info(message)
        self.agent_logs.append(message)

    def error(self, message: str) -> None:
        from loguru import logger
        logger.error(message)
        self.errors.append(message)
        self.stage = PipelineStage.ERROR

    def to_dict(self) -> dict:
        """Serialise state to plain dict for checkpointing."""
        import dataclasses
        d = dataclasses.asdict(self)
        d["stage"] = self.stage.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CineMorphState":
        d = dict(d)
        d["stage"] = PipelineStage(d.get("stage", "init"))
        return cls(**d)
