"""
Agent 3 — Style Agent
======================
Reads:  state.panel_references, state.style_hint, state.panels
Writes: state.style_decision, state.stage

Analyses the retrieved cinematic references and the user's style hint
to decide:
  - primary_style     : dominant visual style for generation
  - lora_trigger      : token appended to every panel prompt
  - cyclegan_style    : optional post-processing style
  - guidance_scale    : CFG strength (higher = more prompt-adherent)
  - rationale         : why this style was chosen (useful for UI display)

Also enriches panel prompts with style tokens before generation.
"""

from __future__ import annotations

from collections import Counter
from loguru import logger

from agents.state import CineMorphState, StyleDecision, PipelineStage


# ── Style profiles ────────────────────────────────────────────────────────────
# Maps style keywords → generation parameters

STYLE_PROFILES = {
    "noir": {
        "lora_trigger": "noir style, high contrast, dark shadows, rain-slicked streets, 35mm film",
        "cyclegan_style": None,
        "guidance_scale": 8.5,
        "num_inference_steps": 28,
    },
    "anime": {
        "lora_trigger": "anime style, cel shading, vibrant colors, manga aesthetic",
        "cyclegan_style": "anime",
        "guidance_scale": 7.0,
        "num_inference_steps": 25,
    },
    "watercolor": {
        "lora_trigger": "watercolor painting, soft edges, artistic, painterly",
        "cyclegan_style": "watercolor",
        "guidance_scale": 6.5,
        "num_inference_steps": 25,
    },
    "fantasy": {
        "lora_trigger": "epic fantasy, dramatic lighting, matte painting, high detail, 8k",
        "cyclegan_style": None,
        "guidance_scale": 8.0,
        "num_inference_steps": 30,
    },
    "cinematic": {
        "lora_trigger": "cinematic still, 35mm film, anamorphic lens, dramatic lighting",
        "cyclegan_style": None,
        "guidance_scale": 7.5,
        "num_inference_steps": 25,
    },
    "impressionism": {
        "lora_trigger": "impressionist painting, visible brushstrokes, soft light, artistic",
        "cyclegan_style": "impressionism",
        "guidance_scale": 6.0,
        "num_inference_steps": 25,
    },
}

DEFAULT_STYLE = "cinematic"


def style_agent(state: CineMorphState) -> CineMorphState:
    """
    LangGraph node: decide visual style from references + user hint.
    Enriches panel prompts with style tokens.
    """
    state.log("StyleAgent: starting")

    try:
        # 1. Determine primary style
        primary_style = _infer_style(state)
        profile = STYLE_PROFILES.get(primary_style, STYLE_PROFILES[DEFAULT_STYLE])

        # 2. Build rationale
        rationale = _build_rationale(state, primary_style)

        # 3. Create style decision
        decision = StyleDecision(
            primary_style=primary_style,
            lora_trigger=profile["lora_trigger"],
            cyclegan_style=profile.get("cyclegan_style"),
            guidance_scale=profile["guidance_scale"],
            num_inference_steps=profile["num_inference_steps"],
            rationale=rationale,
        )
        state.style_decision = decision.__dict__

        # 4. Enrich panel prompts with style trigger token
        enriched_panels = []
        for panel_dict in state.panels:
            panel_dict = dict(panel_dict)
            if decision.lora_trigger not in panel_dict["prompt"]:
                panel_dict["prompt"] = (
                    f"{panel_dict['prompt']}, {decision.lora_trigger}"
                )
            enriched_panels.append(panel_dict)
        state.panels = enriched_panels

        state.stage = PipelineStage.STYLE_DECIDED
        state.log(
            f"StyleAgent: style='{primary_style}' "
            f"guidance={decision.guidance_scale} "
            f"steps={decision.num_inference_steps}"
        )
        state.log(f"StyleAgent rationale: {rationale}")

    except Exception as e:
        state.error(f"StyleAgent failed: {e}")

    return state


# ── Helpers ───────────────────────────────────────────────────────────────────

def _infer_style(state: CineMorphState) -> str:
    """
    Infer the primary style from:
      1. User's explicit style_hint (highest priority)
      2. WikiArt styles from retrieved references
      3. Keyword matching against panel prompts
      4. Default to 'cinematic'
    """
    # Priority 1: explicit user hint
    if state.style_hint:
        hint_lower = state.style_hint.lower()
        for style_key in STYLE_PROFILES:
            if style_key in hint_lower:
                return style_key
        # Partial match
        if "film" in hint_lower or "movie" in hint_lower:
            return "cinematic"
        if "dark" in hint_lower or "shadow" in hint_lower:
            return "noir"
        if "paint" in hint_lower or "art" in hint_lower:
            return "watercolor"

    # Priority 2: styles from retrieved references
    style_votes: list[str] = []
    for refs in state.panel_references.values():
        for ref in refs:
            if ref.get("style"):
                style_votes.append(ref["style"])

    if style_votes:
        most_common_style = Counter(style_votes).most_common(1)[0][0]
        # Map WikiArt style names to our profile keys
        wikiart_map = {
            "impressionism": "impressionism",
            "expressionism": "noir",
            "ukiyo_e": "anime",
            "romanticism": "fantasy",
        }
        mapped = wikiart_map.get(most_common_style)
        if mapped:
            return mapped

    # Priority 3: keyword scan across panel prompts
    all_prompts = " ".join(p.get("prompt", "") for p in state.panels).lower()
    keyword_map = {
        "noir": ["shadow", "rain", "detective", "alley", "dark", "mystery"],
        "fantasy": ["dragon", "magic", "sword", "forest", "warrior", "ancient"],
        "anime": ["anime", "manga", "cel", "vibrant"],
        "watercolor": ["watercolor", "paint", "artistic", "soft"],
    }
    for style, keywords in keyword_map.items():
        if any(kw in all_prompts for kw in keywords):
            return style

    return DEFAULT_STYLE


def _build_rationale(state: CineMorphState, style: str) -> str:
    """Build a human-readable explanation of the style decision."""
    parts = []

    if state.style_hint:
        parts.append(f"User requested '{state.style_hint}'")

    ref_count = sum(len(v) for v in state.panel_references.values())
    if ref_count > 0:
        top_captions = []
        for refs in list(state.panel_references.values())[:2]:
            if refs:
                top_captions.append(refs[0]["caption"][:50])
        if top_captions:
            parts.append(f"Top references: {'; '.join(top_captions)}")

    parts.append(f"Applied '{style}' visual profile")
    return ". ".join(parts) + "."
