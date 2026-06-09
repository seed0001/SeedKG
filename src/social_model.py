"""
Social interaction system — conversation-layer memory domains.

ISOLATION CONTRACT
==================
This module manages three non-graph memory domains:

  UserModel        — who is the user? (name, preferences)
                     persisted in vault/meta/user_model.json
                     NEVER stored as KnowledgeNode objects
                     NEVER searched by the RetrievalEngine

  ConversationState — what is currently happening in this session?
                     in-memory only, reset on server restart

  SocialDetector   — classifies user input before routing
                     routes social interactions away from graph retrieval

  SocialResponder  — generates warm, contextual social responses
                     using self_model + user_model + conversation_state
                     NO graph retrieval required

FOUR MEMORY DOMAINS (architecture principle):
  1. Knowledge graph    → facts about the world (KnowledgeGraph)
  2. Self model         → who is the assistant? (SelfModel)
  3. User model         → who is the user? (UserModel — this file)
  4. Conversation state → what are we doing right now? (ConversationState — this file)

The graph exists to answer questions and store knowledge.
Conversation exists to maintain rapport.
These must not share retrieval priority.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .self_model import SelfModel


# ──────────────────────────────────────────────────────────────────────────────
# Social interaction types
# ──────────────────────────────────────────────────────────────────────────────

class SocialType(str, Enum):
    GREETING          = "greeting"
    FAREWELL          = "farewell"
    THANKS            = "thanks"
    WELCOME           = "welcome"           # "you're welcome"
    INTRODUCTION      = "introduction"      # "my name is Travis"
    USER_QUERY        = "user_query"        # "what is my name?"
    WELLBEING_QUERY   = "wellbeing_query"   # "how are you?"
    WELLBEING_RESP    = "wellbeing_resp"    # "I'm fine thanks"
    SOCIAL_ACK        = "social_ack"        # "nice to meet you", "ok", "sure"
    COMPLIMENT        = "compliment"        # "great job", "well done"
    EMOTIONAL_DISTRESS = "emotional_distress"  # "I'm hurting", "I feel bad"


# ──────────────────────────────────────────────────────────────────────────────
# Detection patterns
# ──────────────────────────────────────────────────────────────────────────────

_GREETING_RE = re.compile(
    r'\b(hello+|hi+|hey+|howdy|greetings|good\s+(?:morning|afternoon|evening|day|night)|'
    r'what\'?s\s+up|sup|yo)\b',
    re.I,
)

_FAREWELL_RE = re.compile(
    r'\b(bye+|goodbye|good\s+bye|see\s+you|see\s+ya|farewell|take\s+care|'
    r'talk\s+(?:to\s+you\s+)?later|ttyl|cya|until\s+next\s+time|'
    r'have\s+a\s+good\s+(?:one|day|night)|gotta\s+go|gotta\s+run|'
    r'good\s+night|catch\s+you\s+later)\b',
    re.I,
)

_THANKS_RE = re.compile(
    r'\b(thank(?:s|\s+you)|ty|thx|many\s+thanks|much\s+appreciated|'
    r'appreciate\s+(?:it|that|you)|cheers|ta)\b',
    re.I,
)

_WELCOME_RE = re.compile(
    r'\b(you\'?re?\s+welcome|no\s+problem|no\s+worries|np|anytime|of\s+course|'
    r'my\s+pleasure|happy\s+to\s+help|don\'?t\s+mention\s+it)\b',
    re.I,
)

_WELLBEING_QUERY_RE = re.compile(
    r'\b(how\s+are\s+you|how\'?s?\s+(?:it\s+going|things|everything|life|you)|'
    r'(?:are\s+you\s+)?(?:ok|okay|alright|doing\s+(?:well|ok|good))\??|'
    r'how\s+do\s+you\s+do|what\'?s\s+new|how\s+have\s+you\s+been)\b',
    re.I,
)

_WELLBEING_RESP_RE = re.compile(
    r'^\s*(?:i\'?m?\s+)?(?:doing\s+)?'
    r'(?:fine|good|great|well|wonderful|fantastic|okay|ok|alright|not\s+bad|'
    r'pretty\s+good|doing\s+well|can\'?t\s+complain)'
    r'(?:\s*,?\s*(?:thank(?:s|\s+you)|ty|thx|and\s+you))?\s*[.!]?\s*$',
    re.I,
)

# Emotional distress: "I'm hurting", "I don't feel good", "I feel terrible", etc.
# Also catches frustration: "why won't you listen", "you're not listening to me"
_EMOTIONAL_DISTRESS_RE = re.compile(
    r"(?:"
        r"i(?:'?m|\s+am)\s+(?:feeling\s+)?(?:hurting|hurt|sad|depressed|anxious|stressed|upset|sick|unwell|awful|terrible|horrible|miserable|exhausted|tired|broken|lost|lonely|scared|afraid|worried|overwhelmed)"
        r"|i\s+(?:don'?t|do\s+not)\s+feel\s+(?:good|well|okay|ok|alright|great)"
        r"|i\s+feel\s+(?:bad|terrible|awful|horrible|sick|sad|down|depressed|anxious|stressed|lost|broken|lonely|scared|afraid)"
        r"|having\s+a\s+(?:hard|rough|bad|terrible|awful)\s+(?:day|time|week|night|moment)"
        r"|not\s+(?:doing|feeling)\s+(?:well|good|okay|ok|great)"
        r"|why\s+won'?t\s+you\s+listen"
        r"|you'?re?\s+not\s+listening"
        r"|(?:stop|quit)\s+(?:ignoring|misunderstanding)\s+me"
    r")",
    re.I,
)

_SOCIAL_ACK_RE = re.compile(
    r'^\s*(?:nice\s+to\s+(?:meet|see)\s+you|pleased\s+to\s+meet\s+you|'
    r'good\s+to\s+(?:meet|see)\s+you|lovely\s+to\s+meet\s+you|'
    r'likewise|same\s+(?:to\s+you|here)|'
    r'(?:that\'?s?\s+)?(?:awesome|great|wonderful|perfect|sounds?\s+good|'
    r'perfect|cool|alright|sure|ok(?:ay)?|got\s+it|understood|noted))\s*[.!]?\s*$',
    re.I,
)

_COMPLIMENT_RE = re.compile(
    r'\b(well\s+done|great\s+(?:job|work|answer|response)|'
    r'(?:that\'?s?\s+)?(?:amazing|excellent|impressive|brilliant|perfect|spot\s+on)|'
    r'you\'?re?\s+(?:amazing|great|awesome|brilliant|so\s+helpful)|'
    r'love\s+(?:it|that|your\s+(?:answer|response)))\b',
    re.I,
)

# User-directed queries: the user asking the assistant about what it knows of THEM
# "what is my name?", "do you know my name?", "what did I tell you my name was?"
_USER_QUERY_RE = re.compile(
    r'\b(?:what(?:\'?s|\s+is)\s+my\s+(?:name|username)|'
    r'do\s+you\s+(?:know|remember|recall)\s+my\s+name|'
    r'what(?:\'?s|\s+was)\s+my\s+name|'
    r'(?:can\s+you\s+)?(?:tell\s+me\s+)?(?:do\s+you\s+know)\s+my\s+name)\b',
    re.I,
)

# Name extraction: "my name is Travis" / "I'm Travis" / "I am Travis" / "call me Travis"
_INTRO_RE = re.compile(
    r'\b(?:my\s+name\s+is|i\s+am|i\'m|call\s+me|you\s+(?:can\s+)?call\s+me|'
    r'people\s+call\s+me|everyone\s+calls\s+me|known\s+as)\s+'
    r'([A-Z][a-zA-Z]{1,30}(?:\s+[A-Z][a-zA-Z]{1,30})?)',  # proper-cased name
    re.I,
)

# Broader name extraction (lowercase first letter allowed)
# NOTE: Uses a more restrictive anchor — only triggered by "my name is" or "call me",
# NOT by bare "I'm" / "I am" to avoid false positives like "I'm hurting".
_INTRO_BROAD_RE = re.compile(
    r'\b(?:my\s+name\s+is|call\s+me|you\s+(?:can\s+)?call\s+me|'
    r'people\s+call\s+me|everyone\s+calls\s+me)\s+'
    r'([A-Za-z][a-zA-Z]{1,30})',
    re.I,
)

# Keep a separate pattern for "I'm X" / "I am X" but only capture proper names (uppercase first letter)
_INTRO_IM_RE = re.compile(
    r"\b(?:i\'?m|i\s+am)\s+([A-Z][a-zA-Z]{1,30}(?:\s+[A-Z][a-zA-Z]{1,30})?)",
)


# Words that must never be treated as names — emotional states, adjectives, adverbs, etc.
_NAME_BLOCKLIST = {
    # stop words
    "the", "a", "an", "not", "no", "also", "just", "here", "there",
    "very", "really", "so", "too", "quite", "pretty", "actually",
    # positive wellbeing words
    "doing", "fine", "good", "great", "well", "ok", "okay", "sure",
    "happy", "glad", "ready", "able", "awesome", "wonderful", "fantastic",
    # negative emotional / physical states
    "hurting", "hurt", "sad", "depressed", "anxious", "stressed", "upset",
    "sick", "unwell", "awful", "terrible", "horrible", "miserable", "exhausted",
    "tired", "broken", "lost", "lonely", "scared", "afraid", "worried",
    "overwhelmed", "feeling", "feelings", "bad", "worse", "down", "low",
    "struggling", "suffering", "pain", "painful", "nauseous", "dizzy",
    # generic descriptors
    "saying", "thinking", "going", "trying", "getting", "having",
    "new", "old", "big", "small", "tall", "short",
}


def _extract_name(text: str) -> Optional[str]:
    """Try to extract a user name from an introduction statement."""
    # First: check for emotional distress — if present, never extract a name
    if _EMOTIONAL_DISTRESS_RE.search(text):
        return None

    # "my name is X" / "call me X" etc. (case-insensitive)
    m = _INTRO_RE.search(text)
    if m:
        name = m.group(1).strip()
        if name.lower() not in _NAME_BLOCKLIST and len(name) >= 2:
            return name.split()[0].capitalize()  # return first name only

    # Broader "my name is X" / "call me X" (no bare "I'm" to avoid false positives)
    m = _INTRO_BROAD_RE.search(text)
    if m:
        name = m.group(1).strip()
        if name.lower() not in _NAME_BLOCKLIST and len(name) >= 2:
            return name.capitalize()

    # "I'm X" / "I am X" — only accept if X starts with a capital letter (a real proper noun)
    m = _INTRO_IM_RE.search(text)
    if m:
        name = m.group(1).strip()
        if name.lower() not in _NAME_BLOCKLIST and len(name) >= 2:
            return name.split()[0].capitalize()

    return None


# ──────────────────────────────────────────────────────────────────────────────
# SocialDetectionResult
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SocialDetectionResult:
    is_social: bool
    types: list[SocialType]
    extracted_name: Optional[str] = None   # from introduction, if any

    @property
    def has(self) -> set[SocialType]:
        return set(self.types)

    def contains(self, t: SocialType) -> bool:
        return t in self.types


# ──────────────────────────────────────────────────────────────────────────────
# SocialDetector
# ──────────────────────────────────────────────────────────────────────────────

class SocialDetector:
    """
    Classifies user input into social interaction types.
    Called BEFORE any routing decision so social messages never hit retrieval.

    A message is social if its primary content is conversational rather than
    informational. A question about facts ("what is gravity?") is NOT social
    even if it starts with "hey".
    """

    def detect(self, text: str) -> SocialDetectionResult:
        """Run all detectors and return a result describing what was found."""
        t      = text.strip()
        lower  = t.lower()
        types: list[SocialType] = []

        # Emotional distress takes priority — check before introduction detection
        # so that "I'm hurting" is never mistaken for a name introduction.
        has_distress   = bool(_EMOTIONAL_DISTRESS_RE.search(t))
        has_greeting   = bool(_GREETING_RE.search(t))
        has_farewell   = bool(_FAREWELL_RE.search(t))
        has_thanks     = bool(_THANKS_RE.search(t))
        has_welcome    = bool(_WELCOME_RE.search(t))
        has_wellbeing  = bool(_WELLBEING_QUERY_RE.search(t))
        has_wb_resp    = bool(_WELLBEING_RESP_RE.match(t))
        has_ack        = bool(_SOCIAL_ACK_RE.match(t))
        # Only flag as introduction if there's no emotional distress match
        has_intro      = bool(_INTRO_BROAD_RE.search(t) or _INTRO_IM_RE.search(t)) and not has_distress
        has_compliment = bool(_COMPLIMENT_RE.search(t))
        has_user_query = bool(_USER_QUERY_RE.search(t))

        if has_distress:    types.append(SocialType.EMOTIONAL_DISTRESS)
        if has_greeting:    types.append(SocialType.GREETING)
        if has_farewell:    types.append(SocialType.FAREWELL)
        if has_thanks:      types.append(SocialType.THANKS)
        if has_welcome:     types.append(SocialType.WELCOME)
        if has_wellbeing:   types.append(SocialType.WELLBEING_QUERY)
        if has_wb_resp:     types.append(SocialType.WELLBEING_RESP)
        if has_ack:         types.append(SocialType.SOCIAL_ACK)
        if has_intro:       types.append(SocialType.INTRODUCTION)
        if has_compliment:  types.append(SocialType.COMPLIMENT)
        if has_user_query:  types.append(SocialType.USER_QUERY)

        if not types:
            return SocialDetectionResult(is_social=False, types=[])

        # ── Guard: don't classify as social if there's a substantial question ──
        # "hi, what is a dog?" → the question is the real intent; greeting is incidental
        # "how are you?" → this IS social (wellbeing query)
        ends_with_question = t.rstrip().endswith("?")
        if ends_with_question:
            # Always social: wellbeing, user queries, social ack questions, distress
            if any(st in types for st in (
                SocialType.WELLBEING_QUERY,
                SocialType.USER_QUERY,
                SocialType.SOCIAL_ACK,
                SocialType.EMOTIONAL_DISTRESS,
            )):
                pass  # keep social
            else:
                # Has a question mark and it's not a recognised social question
                # → not primarily social (e.g. "hi, what is a black hole?")
                # Exception: very short greetings like "hey?" (<=10 chars)
                if len(t) > 10:
                    return SocialDetectionResult(is_social=False, types=[])

        extracted_name = _extract_name(t) if has_intro else None

        return SocialDetectionResult(
            is_social=True,
            types=types,
            extracted_name=extracted_name,
        )

    def is_social(self, text: str) -> bool:
        return self.detect(text).is_social


# ──────────────────────────────────────────────────────────────────────────────
# UserAttribute & UserModel
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class UserAttribute:
    key: str
    value: str
    source: str = "user_input"
    set_at: str = field(default_factory=lambda: datetime.now().isoformat())
    history: list[dict] = field(default_factory=list)

    def update(self, new_value: str, source: str = "user_input"):
        self.history.append({"old_value": self.value, "replaced_at": datetime.now().isoformat()})
        self.value  = new_value.strip()
        self.source = source
        self.set_at = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {"key": self.key, "value": self.value, "source": self.source,
                "set_at": self.set_at, "history": self.history}

    @classmethod
    def from_dict(cls, d: dict) -> "UserAttribute":
        obj = cls(key=d["key"], value=d["value"], source=d.get("source", "vault"),
                  set_at=d.get("set_at", datetime.now().isoformat()),
                  history=d.get("history", []))
        return obj


class UserModel:
    """
    Stores what the assistant knows about the user.
    Persisted to vault/meta/user_model.json — NEVER enters the KnowledgeGraph.
    """

    def __init__(self, path: Optional[Path] = None):
        self._path: Optional[Path] = path
        self._attrs: dict[str, UserAttribute] = {}
        if path and path.exists():
            self._load()

    def get(self, key: str) -> Optional[str]:
        attr = self._attrs.get(key)
        return attr.value if attr else None

    def set(self, key: str, value: str, source: str = "user_input") -> bool:
        """Returns True if this was an update (key already existed)."""
        value = value.strip().rstrip(".,;:")
        if key in self._attrs:
            self._attrs[key].update(value, source)
            self.save()
            return True
        self._attrs[key] = UserAttribute(key=key, value=value, source=source)
        self.save()
        return False

    def snapshot(self) -> dict[str, str]:
        return {k: a.value for k, a in self._attrs.items()}

    def save(self):
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps({k: a.to_dict() for k, a in self._attrs.items()}, indent=2),
            encoding="utf-8",
        )

    def _load(self):
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._attrs = {k: UserAttribute.from_dict(v) for k, v in raw.items()}
        except Exception:
            self._attrs = {}


# ──────────────────────────────────────────────────────────────────────────────
# ConversationState  (in-memory per session)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ConversationState:
    """
    Tracks the current session's conversational context.
    Not persisted — resets on server restart.
    This is ephemeral working memory, not long-term storage.
    """
    turn_count: int = 0
    greeted: bool = False              # assistant has greeted the user this session
    user_introduced: bool = False      # user has given their name this session
    last_social_type: Optional[str] = None
    session_start: str = field(default_factory=lambda: datetime.now().isoformat())
    history: list[dict[str, str]] = field(default_factory=list)
    active_nodes: list[str] = field(default_factory=list)
    active_entities: list[str] = field(default_factory=list)
    # Greeting state — used for cooldown and repeated-greeting detection
    last_greeting_turn: int = -1
    last_greeting_timestamp: Optional[float] = None

    def tick(self, social_type: Optional[str] = None):
        self.turn_count += 1
        if social_type:
            self.last_social_type = social_type


# ──────────────────────────────────────────────────────────────────────────────
# SocialResponder
# ──────────────────────────────────────────────────────────────────────────────

class SocialResponder:
    """
    Generates warm, contextual social responses.

    Uses: SelfModel + UserModel + ConversationState
    Does NOT use: KnowledgeGraph, RetrievalEngine, EvidenceBuilder

    Knowledge determines truth. Conversation determines rapport.
    These must not share retrieval priority.
    """

    # Response pools — one is chosen randomly for variety
    _GREETING_RESPONSES = [
        "Hello{name_part}! How can I help you today?",
        "Hi{name_part}! What's on your mind?",
        "Hey{name_part}! Good to hear from you.",
    ]
    _GREETING_RETURN = [
        "Welcome back{name_part}! What can I help you with?",
        "Good to see you again{name_part}! What's on your mind?",
    ]
    _FAREWELL_RESPONSES = [
        "Goodbye{name_part}! Feel free to come back anytime.",
        "Take care{name_part}! It was great talking with you.",
        "See you later{name_part}! Don't hesitate to return.",
    ]
    _THANKS_RESPONSES = [
        "You're welcome{name_part}!",
        "Happy to help{name_part}!",
        "Anytime{name_part}!",
        "Of course{name_part}! That's what I'm here for.",
    ]
    _WELLBEING_RESPONSES = [
        "I'm doing well, thanks for asking! How can I help you today?",
        "All systems running smoothly! What can I do for you?",
        "Doing great, thanks! What's on your mind?",
    ]
    _COMPLIMENT_RESPONSES = [
        "Thank you{name_part}! That means a lot.",
        "I appreciate that{name_part}!",
        "Glad I could help{name_part}!",
    ]
    _ACK_RESPONSES = [
        "Of course!",
        "Understood!",
        "Got it!",
        "Sure thing!",
    ]
    _WELCOME_RESPONSES = [
        "Glad I could help{name_part}!",
        "Anytime{name_part}!",
        "Of course{name_part}!",
    ]
    _DISTRESS_RESPONSES = [
        "I'm sorry to hear you're not feeling well{name_part}. I'm here if you want to talk or if there's anything I can help with.",
        "That sounds really tough{name_part}. I hope you feel better soon. Is there anything I can do to help?",
        "I hear you{name_part} — it sounds like you're having a rough time. Take it easy, and let me know how I can help.",
        "I'm sorry you're going through that{name_part}. I'm here. What's on your mind?",
    ]

    def __init__(
        self,
        self_model: "SelfModel",
        user_model: UserModel,
        conversation_state: ConversationState,
    ):
        self.self_model = self_model
        self.user_model = user_model
        self.state      = conversation_state

    # ── Public ────────────────────────────────────────────────────────────────

    def respond(self, detection: SocialDetectionResult) -> str:
        """Generate a response for a detected social interaction."""
        types = detection.has

        # Store user name if newly introduced
        if detection.extracted_name:
            self._store_user_name(detection.extracted_name)

        # Build response based on what was detected (order matters for combinations)
        if SocialType.USER_QUERY in types:
            return self._respond_user_query()

        # Emotional distress takes priority over introduction/greeting
        if SocialType.EMOTIONAL_DISTRESS in types:
            return self._respond_distress()

        if SocialType.INTRODUCTION in types:
            return self._respond_introduction(detection, types)

        if SocialType.GREETING in types:
            return self._respond_greeting(types)

        if SocialType.FAREWELL in types:
            return self._respond_farewell()

        if SocialType.THANKS in types:
            return self._respond_thanks()

        if SocialType.WELCOME in types:
            return self._respond_welcome()

        if SocialType.WELLBEING_QUERY in types:
            return self._respond_wellbeing()

        if SocialType.WELLBEING_RESP in types:
            return "Glad to hear it! How can I help you today?"

        if SocialType.SOCIAL_ACK in types:
            return random.choice(self._ACK_RESPONSES)

        if SocialType.COMPLIMENT in types:
            return self._respond_compliment()

        return "How can I help you?"

    # ── Response builders ─────────────────────────────────────────────────────

    def _name_part(self, comma: bool = True) -> str:
        """Return ', {name}' if a user name is known, else ''."""
        name = self.user_model.get("name")
        if name:
            return f", {name}" if comma else name
        return ""

    def _self_name(self) -> str:
        return self.self_model.get("name") or "your assistant"

    def _store_user_name(self, name: str):
        was_update = self.user_model.set("name", name)
        if not was_update:
            self.state.user_introduced = True

    def _respond_introduction(self, detection: SocialDetectionResult, types: set) -> str:
        name = detection.extracted_name or self.user_model.get("name") or ""
        self_name = self._self_name()
        has_greeting = SocialType.GREETING in types

        if has_greeting and name:
            return f"Hello, {name}! Nice to meet you. I'm {self_name}."
        elif name:
            return f"Nice to meet you, {name}! I'm {self_name}."
        elif has_greeting:
            return self._respond_greeting(types)
        else:
            return f"Nice to meet you! I'm {self_name}."

    def _respond_greeting(self, types: set) -> str:
        np = self._name_part()
        # If we've already greeted them this session, use a return greeting
        if self.state.greeted:
            tmpl = random.choice(self._GREETING_RETURN)
        else:
            self.state.greeted = True
            tmpl = random.choice(self._GREETING_RESPONSES)
        return tmpl.format(name_part=np)

    def _respond_farewell(self) -> str:
        np = self._name_part()
        return random.choice(self._FAREWELL_RESPONSES).format(name_part=np)

    def _respond_thanks(self) -> str:
        np = self._name_part()
        return random.choice(self._THANKS_RESPONSES).format(name_part=np)

    def _respond_welcome(self) -> str:
        np = self._name_part()
        return random.choice(self._WELCOME_RESPONSES).format(name_part=np)

    def _respond_wellbeing(self) -> str:
        return random.choice(self._WELLBEING_RESPONSES)

    def _respond_user_query(self) -> str:
        """User is asking what the assistant knows about them."""
        name = self.user_model.get("name")
        if name:
            return f"Your name is **{name}**."
        return (
            "I don't know your name yet. "
            "You can tell me by saying something like \"my name is [name]\"."
        )

    def _respond_compliment(self) -> str:
        np = self._name_part()
        return random.choice(self._COMPLIMENT_RESPONSES).format(name_part=np)

    def _respond_distress(self) -> str:
        np = self._name_part()
        return random.choice(self._DISTRESS_RESPONSES).format(name_part=np)
