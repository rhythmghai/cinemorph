"""
Phase 1 — Scene Decomposer
===========================
Takes a raw story paragraph and decomposes it into structured
storyboard panel prompts ready for diffusion generation.

Each panel has:
  - prompt        : enriched cinematic description for SD
  - negative_prompt : what to avoid
  - shot_type     : WIDE | MEDIUM | CLOSE_UP | EXTREME_CLOSE_UP | AERIAL
  - mood          : lighting/atmosphere descriptor
  - subject       : primary subject of the panel
  - panel_index   : position in storyboard (0-based)

Two decomposition modes:
  - LLM mode  : uses an LLM (OpenAI/Anthropic) for rich, story-aware splits
  - Rule mode : pure regex/heuristic fallback — no API key needed, always works

Design decision: rule-mode first, LLM-mode as an upgrade.
This means the pipeline works out of the box without any API keys,
and you can swap in the LLM enhancer later without touching downstream code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional
import os

from loguru import logger


# ── Shot types ────────────────────────────────────────────────────────────────

class ShotType(str, Enum):
    WIDE         = "WIDE"
    MEDIUM       = "MEDIUM"
    CLOSE_UP     = "CLOSE_UP"
    EXTREME_CLOSE_UP = "EXTREME_CLOSE_UP"
    AERIAL       = "AERIAL"
    OVER_SHOULDER = "OVER_SHOULDER"


# ── Panel dataclass ───────────────────────────────────────────────────────────

@dataclass
class StoryboardPanel:
    panel_index: int
    subject: str
    prompt: str                          # full SD-ready prompt
    negative_prompt: str
    shot_type: ShotType = ShotType.MEDIUM
    mood: str = "cinematic, dramatic lighting"
    style_hint: str = ""                 # e.g. "noir", "anime" — for Style Agent
    raw_sentence: str = ""              # original sentence this came from

    def to_dict(self) -> dict:
        d = asdict(self)
        d["shot_type"] = self.shot_type.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StoryboardPanel":
        d["shot_type"] = ShotType(d["shot_type"])
        return cls(**d)


# ── Cinematic prompt templates ────────────────────────────────────────────────

SHOT_PREFIXES = {
    ShotType.WIDE:         "wide establishing shot,",
    ShotType.MEDIUM:       "medium shot,",
    ShotType.CLOSE_UP:     "close-up shot,",
    ShotType.EXTREME_CLOSE_UP: "extreme close-up,",
    ShotType.AERIAL:       "aerial drone shot,",
    ShotType.OVER_SHOULDER: "over-the-shoulder shot,",
}

CINEMATIC_SUFFIX = (
    "cinematic composition, 35mm film, dramatic lighting, "
    "shallow depth of field, photorealistic, 8k, masterpiece"
)

NEGATIVE_PROMPT_BASE = (
    "blurry, low quality, distorted faces, extra limbs, "
    "bad anatomy, watermark, text, duplicate, ugly, cartoon"
)

# Keywords that suggest shot types
SHOT_KEYWORDS = {
    ShotType.WIDE:         ["landscape", "city", "establishing", "crowd", "horizon", "vast", "open"],
    ShotType.AERIAL:       ["aerial", "bird's eye", "overhead", "rooftop", "flying", "above"],
    ShotType.CLOSE_UP:     ["face", "eyes", "hand", "detail", "tears", "expression", "smile", "fear"],
    ShotType.EXTREME_CLOSE_UP: ["iris", "lips", "scar", "drop", "trigger", "key"],
    ShotType.OVER_SHOULDER: ["conversation", "talking", "dialogue", "said", "replied", "answered"],
}

MOOD_KEYWORDS = {
    "golden hour, warm tones":          ["sunset", "dusk", "golden", "warm", "afternoon"],
    "high contrast noir lighting":      ["shadow", "noir", "alley", "detective", "mystery"],
    "blue hour, cold tones":            ["night", "dark", "midnight", "cold", "rain", "storm"],
    "soft natural lighting":            ["morning", "dawn", "soft", "gentle", "peaceful"],
    "harsh midday sunlight":            ["desert", "summer", "bright", "scorching", "noon"],
    "foggy, atmospheric, moody":        ["fog", "mist", "haze", "eerie", "haunted"],
    "dramatic chiaroscuro lighting":    ["dramatic", "intense", "confrontation", "climax"],
}


# ── Rule-based decomposer ─────────────────────────────────────────────────────

class RuleBasedDecomposer:
    """
    Splits a story into panels using sentence segmentation + keyword heuristics.
    No API key required. Fast. Good enough for 4-6 panel storyboards.
    """

    def __init__(self, max_panels: int = 6):
        self.max_panels = max_panels

    def decompose(self, story: str, style_hint: str = "") -> list[StoryboardPanel]:
        sentences = self._split_sentences(story)
        sentences = self._merge_short(sentences)
        sentences = sentences[: self.max_panels]

        panels = []
        for i, sentence in enumerate(sentences):
            shot_type = self._infer_shot_type(sentence, i, len(sentences))
            mood      = self._infer_mood(sentence)
            subject   = self._extract_subject(sentence)
            prompt    = self._build_prompt(sentence, shot_type, mood, style_hint)

            panels.append(StoryboardPanel(
                panel_index=i,
                subject=subject,
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT_BASE,
                shot_type=shot_type,
                mood=mood,
                style_hint=style_hint,
                raw_sentence=sentence,
            ))

        logger.info(f"Decomposed story into {len(panels)} panels (rule-based)")
        return panels

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _split_sentences(self, text: str) -> list[str]:
        text = text.strip()
        # Split on . ! ? but keep abbreviations intact
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def _merge_short(self, sentences: list[str], min_len: int = 30) -> list[str]:
        """Merge very short sentences with the next one."""
        merged = []
        buf = ""
        for s in sentences:
            buf = (buf + " " + s).strip()
            if len(buf) >= min_len:
                merged.append(buf)
                buf = ""
        if buf:
            if merged:
                merged[-1] += " " + buf
            else:
                merged.append(buf)
        return merged

    def _infer_shot_type(
        self, sentence: str, idx: int, total: int
    ) -> ShotType:
        lower = sentence.lower()
        # Check keywords
        for shot_type, keywords in SHOT_KEYWORDS.items():
            if any(kw in lower for kw in keywords):
                return shot_type
        # Position heuristic: first panel = wide, last = close
        if idx == 0:
            return ShotType.WIDE
        if idx == total - 1:
            return ShotType.CLOSE_UP
        return ShotType.MEDIUM

    def _infer_mood(self, sentence: str) -> str:
        lower = sentence.lower()
        for mood, keywords in MOOD_KEYWORDS.items():
            if any(kw in lower for kw in keywords):
                return mood
        return "cinematic, dramatic lighting"

    def _extract_subject(self, sentence: str) -> str:
        """Simple subject extraction: first noun phrase."""
        # Remove filler words and grab first meaningful chunk
        sentence = re.sub(r'\b(the|a|an|his|her|their|its)\b', '', sentence, flags=re.I)
        words = sentence.strip().split()
        subject = " ".join(words[:4]) if words else "scene"
        return subject.strip(" .,!?")

    def _build_prompt(
        self, sentence: str, shot_type: ShotType, mood: str, style_hint: str
    ) -> str:
        prefix = SHOT_PREFIXES[shot_type]
        style  = f"{style_hint}, " if style_hint else ""
        return f"{prefix} {sentence}, {mood}, {style}{CINEMATIC_SUFFIX}"


# ── LLM-powered decomposer ────────────────────────────────────────────────────

class LLMDecomposer:
    """
    Uses an LLM to produce richer, more story-aware panel decompositions.
    Falls back to RuleBasedDecomposer if no API key is set.

    Set env var: OPENAI_API_KEY or ANTHROPIC_API_KEY
    """

    SYSTEM_PROMPT = """You are a professional storyboard artist and cinematographer.
Given a story excerpt, decompose it into exactly {n_panels} storyboard panels.

Return ONLY valid JSON — a list of objects with these exact keys:
  panel_index     : int (0-based)
  subject         : str (primary subject, max 6 words)
  raw_sentence    : str (the part of the story this panel covers)
  prompt          : str (detailed Stable Diffusion prompt, cinematic language)
  negative_prompt : str (what to avoid)
  shot_type       : one of WIDE | MEDIUM | CLOSE_UP | EXTREME_CLOSE_UP | AERIAL | OVER_SHOULDER
  mood            : str (lighting and atmosphere descriptor)
  style_hint      : str (visual style if specified, else empty string)

Prompt guidelines:
- Use cinematographic language: "establishing shot", "golden hour", "rack focus"
- Be specific about lighting, composition, colour palette
- Include "cinematic, 35mm film, 8k, masterpiece" at the end of every prompt
- Negative prompts should prevent: blurry, distorted, low quality, watermarks
"""

    def __init__(self, max_panels: int = 6, model: str = "gpt-4o-mini"):
        self.max_panels = max_panels
        self.model = model
        self._fallback = RuleBasedDecomposer(max_panels)
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import openai
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            self._client = openai.OpenAI(api_key=api_key)
            return self._client
        except Exception as e:
            logger.warning(f"LLM client unavailable: {e}. Will use rule-based fallback.")
            return None

    def decompose(self, story: str, style_hint: str = "") -> list[StoryboardPanel]:
        client = self._get_client()
        if client is None:
            logger.info("Falling back to rule-based decomposer")
            return self._fallback.decompose(story, style_hint)

        try:
            import json
            system = self.SYSTEM_PROMPT.format(n_panels=self.max_panels)
            user_msg = f"Story:\n{story}\n\nStyle: {style_hint or 'realistic cinematic'}"

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=0.7,
                response_format={"type": "json_object"},
            )

            raw = response.choices[0].message.content
            # Handle both {"panels": [...]} and bare [...]
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                panels_data = next(iter(parsed.values()))
            else:
                panels_data = parsed

            panels = [StoryboardPanel.from_dict(p) for p in panels_data]
            logger.info(f"LLM decomposed story into {len(panels)} panels")
            return panels

        except Exception as e:
            logger.warning(f"LLM decomposition failed: {e}. Falling back to rule-based.")
            return self._fallback.decompose(story, style_hint)


# ── Public factory ────────────────────────────────────────────────────────────

def get_decomposer(use_llm: bool = True, max_panels: int = 6):
    """
    Factory: returns LLMDecomposer if OPENAI_API_KEY is set, else RuleBased.
    Always safe to call — never raises.
    """
    if use_llm and os.environ.get("OPENAI_API_KEY"):
        return LLMDecomposer(max_panels=max_panels)
    return RuleBasedDecomposer(max_panels=max_panels)
