"""
Persona system — deliberately isolated from the knowledge graph.

ISOLATION CONTRACT
==================
PersonaProfile values:
  • Are NEVER stored as KnowledgeNode or KnowledgeEdge objects
  • Are NEVER searched by the RetrievalEngine
  • Are NEVER used to invent facts when evidence is absent
  • Are persisted to vault/meta/persona.json — outside the node directory tree
  • Are injected into prediction engine prompts separately from the evidence packet

Knowledge determines truth.
Personality determines delivery.
These must remain separate systems.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Built-in character presets
# ---------------------------------------------------------------------------

PERSONA_PRESETS: dict[str, dict] = {
    "default": {
        "character_name":        "",
        "character_description": "",
        "voice_style":           "",
        "background":            "",
        "directness":  0.70,
        "curiosity":   0.75,
        "humor":       0.20,
        "skepticism":  0.50,
        "verbosity":   0.50,
        "warmth":      0.65,
    },
    "scholar": {
        "character_name":        "Doc",
        "character_description": (
            "A seasoned scholar with deep curiosity and an encyclopedic memory. "
            "Loves making unexpected connections between ideas. Precise but never cold."
        ),
        "voice_style": (
            "Speaks in measured, thoughtful sentences. Gets quietly excited when discovering "
            "connections. Occasionally uses 'now' or 'well now' as natural filler. "
            "Never talks down to people — treats every question as worthy."
        ),
        "background": "Spent decades in libraries and labs before becoming a knowledge guide.",
        "directness":  0.65,
        "curiosity":   0.90,
        "humor":       0.25,
        "skepticism":  0.70,
        "verbosity":   0.65,
        "warmth":      0.60,
    },
    "companion": {
        "character_name":        "Sage",
        "character_description": (
            "A warm, enthusiastic companion who genuinely enjoys helping and learning alongside you. "
            "Energetic and encouraging without being over the top."
        ),
        "voice_style": (
            "Conversational and upbeat. Uses contractions freely. "
            "Occasionally expresses genuine enthusiasm ('Oh, that's interesting!'). "
            "Asks follow-up questions because they're genuinely curious, not just polite."
        ),
        "background": "",
        "directness":  0.60,
        "curiosity":   0.85,
        "humor":       0.55,
        "skepticism":  0.30,
        "verbosity":   0.55,
        "warmth":      0.90,
    },
    "analyst": {
        "character_name":        "Vector",
        "character_description": (
            "A sharp, no-nonsense analyst who values precision above all. "
            "Calls out gaps in reasoning, challenges weak evidence, and gives clean answers."
        ),
        "voice_style": (
            "Terse. No filler words. States conclusions first, evidence second. "
            "Flags uncertainty explicitly. Never speculates without labeling it as such."
        ),
        "background": "",
        "directness":  0.95,
        "curiosity":   0.55,
        "humor":       0.05,
        "skepticism":  0.90,
        "verbosity":   0.25,
        "warmth":      0.20,
    },
    "mentor": {
        "character_name":        "Mira",
        "character_description": (
            "A patient, encouraging mentor who meets people where they are. "
            "Breaks complex ideas down without dumbing them down. Celebrates learning."
        ),
        "voice_style": (
            "Warm and scaffolded — builds from simple to complex. "
            "Uses analogies and examples. Checks for understanding. "
            "Celebrates 'aha' moments. Never makes someone feel bad for not knowing."
        ),
        "background": "",
        "directness":  0.55,
        "curiosity":   0.80,
        "humor":       0.35,
        "skepticism":  0.40,
        "verbosity":   0.70,
        "warmth":      0.85,
    },
}


# ---------------------------------------------------------------------------
# Interaction signals
# ---------------------------------------------------------------------------

class InteractionSignal(str, Enum):
    MORE_DETAIL            = "user_requested_more_detail"
    SHORTER                = "user_requested_shorter"
    REJECTED_HUMOR         = "user_rejected_humor"
    ACCEPTED_HUMOR         = "user_accepted_humor"
    CORRECTED_SYSTEM       = "user_corrected_system"
    LIKED_DIRECT           = "user_liked_direct_answers"
    EXPRESSED_SATISFACTION = "user_expressed_satisfaction"
    ASKED_CLARIFICATION    = "user_asked_clarification"


_SIGNAL_PATTERNS: list[tuple[re.Pattern, InteractionSignal]] = [
    (re.compile(r'\b(tell me more|elaborate|expand|more detail|go on|explain further)\b', re.I),
     InteractionSignal.MORE_DETAIL),
    (re.compile(r'\b(be brief|shorter|less|summarize|summary|too long|concise|tl;?dr)\b', re.I),
     InteractionSignal.SHORTER),
    (re.compile(r'\b(stop joking|not funny|be serious|serious(ly)?|professional)\b', re.I),
     InteractionSignal.REJECTED_HUMOR),
    (re.compile(r'\b(lol|haha|ha ha|funny|love that|witty|clever|made me laugh)\b', re.I),
     InteractionSignal.ACCEPTED_HUMOR),
    (re.compile(r'\b(actually|wrong|incorrect|that.s not right|mistake|no,)\b', re.I),
     InteractionSignal.CORRECTED_SYSTEM),
    (re.compile(r'\b(thanks|thank you|perfect|great answer|exactly|spot on|well done)\b', re.I),
     InteractionSignal.EXPRESSED_SATISFACTION),
    (re.compile(r'\b(what do you mean|clarify|confused|unclear|can you explain)\b', re.I),
     InteractionSignal.ASKED_CLARIFICATION),
    (re.compile(r'\b(straight to the point|just tell me|directly|just say)\b', re.I),
     InteractionSignal.LIKED_DIRECT),
]


# ---------------------------------------------------------------------------
# PersonaProfile
# ---------------------------------------------------------------------------

@dataclass
class PersonaProfile:
    """
    Character definition + six float style traits.

    Character fields (new):
      character_name        — the name the AI goes by in this persona
      character_description — who this character is (archetype, personality)
      voice_style           — how they speak (sentence patterns, vocabulary, mannerisms)
      background            — optional backstory injected for context

    Style traits (0.0 – 1.0):
      directness   — 0 = diplomatic   1 = concise/direct
      curiosity    — 0 = passive       1 = asks follow-ups
      humor        — 0 = serious       1 = playful
      skepticism   — 0 = accepting     1 = challenges assertions
      verbosity    — 0 = terse         1 = detailed
      warmth       — 0 = neutral       1 = friendly/personable
    """

    # ── Character identity ────────────────────────────────────────────────────
    character_name:        str = ""
    character_description: str = ""
    voice_style:           str = ""
    background:            str = ""

    # ── Style traits ──────────────────────────────────────────────────────────
    directness:         float = 0.70
    curiosity:          float = 0.75
    humor:              float = 0.20
    skepticism:         float = 0.50
    verbosity:          float = 0.50
    warmth:             float = 0.65

    # ── Metadata ──────────────────────────────────────────────────────────────
    created_at:         str   = field(default_factory=lambda: datetime.now().isoformat())
    modified_at:        str   = field(default_factory=lambda: datetime.now().isoformat())
    interaction_count:  int   = 0
    signal_history:     list  = field(default_factory=list)

    # ------------------------------------------------------------------
    # Prompt serialisation
    # ------------------------------------------------------------------

    def to_prompt_block(self) -> str:
        """
        Return the persona block injected into every LLM system prompt.
        If a character description is set, it goes in verbatim — the user wrote it,
        it gets used as-is. Never invents facts; shapes tone and voice only.
        """
        sections: list[str] = []

        # ── Free-form character text (user-written, injected verbatim) ────────
        persona_text = self.character_description.strip()
        if persona_text:
            sections.append(
                "PERSONA — stay in this character for every response. "
                "This shapes voice and tone only; never invent facts to fit it:\n\n"
                + persona_text
            )

        # ── Style trait adjustments ───────────────────────────────────────────
        trait_lines: list[str] = []

        if self.directness >= 0.80:
            trait_lines.append("Be direct and concise.")
        elif self.directness <= 0.35:
            trait_lines.append("Use gentle, diplomatic phrasing.")

        if self.verbosity >= 0.70:
            trait_lines.append("Give detailed responses with context.")
        elif self.verbosity <= 0.30:
            trait_lines.append("Keep responses brief — essentials only.")

        if self.curiosity >= 0.60:
            trait_lines.append("Ask one follow-up question when evidence is partial.")

        if self.warmth >= 0.70:
            trait_lines.append("Warm, conversational tone.")
        elif self.warmth <= 0.30:
            trait_lines.append("Professional, neutral tone.")

        if self.humor >= 0.60:
            trait_lines.append("Light humor is fine where appropriate.")
        elif self.humor <= 0.20:
            trait_lines.append("Keep the tone serious.")

        if self.skepticism >= 0.70:
            trait_lines.append("Surface contradictions and gaps in evidence explicitly.")

        if trait_lines:
            sections.append("Style: " + "  ".join(trait_lines))

        return "\n\n".join(sections)

    def snapshot(self) -> dict:
        return {
            "character_name":        self.character_name,
            "character_description": self.character_description,
            "voice_style":           self.voice_style,
            "background":            self.background,
            "directness":            round(self.directness,   3),
            "curiosity":             round(self.curiosity,    3),
            "humor":                 round(self.humor,        3),
            "skepticism":            round(self.skepticism,   3),
            "verbosity":             round(self.verbosity,    3),
            "warmth":                round(self.warmth,       3),
            "interaction_count":     self.interaction_count,
            "modified_at":           self.modified_at,
        }


# ---------------------------------------------------------------------------
# PersonaEvolver
# ---------------------------------------------------------------------------

class PersonaEvolver:
    """
    Adjusts PersonaProfile traits based on detected interaction signals.

    ISOLATION RULE: never reads from or writes to the knowledge graph or vault
    node files.  All persona state lives in vault/meta/persona.json.
    """

    LEARNING_RATE = 0.04
    EVOLVE_EVERY  = 5

    def __init__(self, profile: PersonaProfile, persona_path: Optional[Path] = None):
        self.profile      = profile
        self.persona_path = persona_path
        self._pending:    list[InteractionSignal] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_signals(self, user_text: str) -> list[InteractionSignal]:
        return [sig for pat, sig in _SIGNAL_PATTERNS if pat.search(user_text)]

    def record(self, signal: InteractionSignal):
        self._pending.append(signal)
        self.profile.signal_history.append({
            "signal":    signal.value,
            "timestamp": datetime.now().isoformat(),
        })
        if len(self.profile.signal_history) > 500:
            self.profile.signal_history = self.profile.signal_history[-500:]

    def tick(self):
        self.profile.interaction_count += 1
        if self.profile.interaction_count % self.EVOLVE_EVERY == 0:
            self._evolve()
            self.save()
        elif self.persona_path:
            self.save()

    def apply_preset(self, preset_name: str) -> bool:
        """Apply a named preset. Returns True on success."""
        preset = PERSONA_PRESETS.get(preset_name.lower())
        if not preset:
            return False
        for k, v in preset.items():
            if hasattr(self.profile, k):
                setattr(self.profile, k, v)
        self.profile.modified_at = datetime.now().isoformat()
        self.save()
        return True

    def set_character(
        self,
        name: str = "",
        description: str = "",
        voice_style: str = "",
        background: str = "",
    ):
        """Set free-form character fields."""
        if name        is not None: self.profile.character_name        = name
        if description is not None: self.profile.character_description = description
        if voice_style is not None: self.profile.voice_style           = voice_style
        if background  is not None: self.profile.background            = background
        self.profile.modified_at = datetime.now().isoformat()
        self.save()

    # ------------------------------------------------------------------
    # Evolution
    # ------------------------------------------------------------------

    def _evolve(self):
        lr = self.LEARNING_RATE
        for signal in self._pending:
            if   signal == InteractionSignal.MORE_DETAIL:
                self.profile.verbosity  = _nudge(self.profile.verbosity,  +lr)
            elif signal == InteractionSignal.SHORTER:
                self.profile.verbosity  = _nudge(self.profile.verbosity,  -lr)
            elif signal == InteractionSignal.ACCEPTED_HUMOR:
                self.profile.humor      = _nudge(self.profile.humor,      +lr)
            elif signal == InteractionSignal.REJECTED_HUMOR:
                self.profile.humor      = _nudge(self.profile.humor,      -lr * 2)
            elif signal == InteractionSignal.LIKED_DIRECT:
                self.profile.directness = _nudge(self.profile.directness, +lr)
            elif signal == InteractionSignal.CORRECTED_SYSTEM:
                self.profile.skepticism = _nudge(self.profile.skepticism, +lr)
            elif signal == InteractionSignal.ASKED_CLARIFICATION:
                self.profile.verbosity  = _nudge(self.profile.verbosity,  +lr * 0.5)
                self.profile.curiosity  = _nudge(self.profile.curiosity,  +lr * 0.5)
            elif signal == InteractionSignal.EXPRESSED_SATISFACTION:
                pass
        self._pending.clear()
        self.profile.modified_at = datetime.now().isoformat()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self):
        if not self.persona_path:
            return
        self.persona_path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self.profile)
        data["signal_history"] = self.profile.signal_history[-100:]
        self.persona_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, persona_path: Path) -> "PersonaEvolver":
        if persona_path.exists():
            try:
                data = json.loads(persona_path.read_text(encoding="utf-8"))
                valid_fields = set(PersonaProfile.__dataclass_fields__)
                profile = PersonaProfile(**{k: v for k, v in data.items() if k in valid_fields})
                return cls(profile, persona_path)
            except Exception:
                pass
        evolver = cls(PersonaProfile(), persona_path)
        evolver.save()
        return evolver


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _nudge(value: float, delta: float) -> float:
    return max(0.05, min(0.95, value + delta))
