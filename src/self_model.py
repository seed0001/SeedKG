"""
Self Model — isolated identity memory for the assistant.

ISOLATION CONTRACT
==================
Self-model data:
  • Is NEVER stored as KnowledgeNode or KnowledgeEdge objects.
  • Is NEVER indexed or searched by the RetrievalEngine.
  • Is persisted in vault/meta/self_model.json — separate from the node tree.
  • Is injected into the prompt independently from evidence and persona.

Three memory domains must remain completely separate:
  1. Knowledge about concepts  → KnowledgeGraph / vault nodes
  2. Knowledge about the user  → future UserModel (not yet implemented)
  3. Knowledge about self      → SelfModel (this file)

The assistant MUST distinguish these domains. Without a self-model the system
cannot maintain identity, name, version, role, or persistent self-references.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Reserved node identifier (never enters the KnowledgeGraph)
# ──────────────────────────────────────────────────────────────────────────────
SELF_NODE_ID = "__self__"

# ──────────────────────────────────────────────────────────────────────────────
# Self-reference surface forms (first-person / second-person directed at system)
# These raw tokens map to __self__ during identity resolution.
SELF_TOKENS: frozenset[str] = frozenset({
    "you", "your", "yours", "yourself", "u",
    "assistant", "system", "ai", "bot",
    "cognitive os", "cognitive architecture",
    "seed",          # filled in once the name is set
})

# Patterns where "you" is used grammatically but the question is about knowledge
# capability or an external concept — NOT about the assistant's identity.
# These must NOT route to the self-model.
# Examples: "do you know what a name is?", "can you explain gravity?",
#           "have you heard of Python?", "do you understand recursion?"
_CAPABILITY_QUERY_RE = re.compile(
    r'\b(?:do\s+you\s+know(?:\s+what|\s+how|\s+why|\s+where|\s+when|\s+who|\s+about|\s+of)?|'
    r'can\s+you\s+(?:explain|describe|tell|show|help|define|give)|'
    r'(?:do|did|have)\s+you\s+(?:understand|think|believe|remember|recall|learn|know\s+about|'
    r'heard\s+of|seen|read|studied)|'
    r'are\s+you\s+(?:able|familiar|aware|sure|certain))\b',
    re.I,
)

# The specific self-attribute keywords that make a question a true self-query
# even when it also matches capability patterns (e.g. "do you know your own name?")
_SELF_ATTR_RE = re.compile(
    r'\b(your\s+(?:name|version|role|purpose|creator|description)|'
    r'who\s+(?:are|made|created|built|designed)\s+you|'
    r'why\s+(?:are\s+you|you\s+(?:were\s+)?(?:created|built|made|designed))|'
    r'what\s+(?:are|is)\s+you|'
    r'tell\s+me\s+about\s+yourself|describe\s+yourself)\b',
    re.I,
)

# Patterns that ask about the self
_SELF_QUERY_RE = re.compile(
    r'\b(who\s+are\s+you|what\s+(is|are)\s+your|tell\s+me\s+about\s+yourself|'
    r'what\'?s\s+your|your\s+name|your\s+version|who\s+made\s+you|'
    r'who\s+(created|built|designed|made)\s+you|what\s+can\s+you\s+do|'
    r'why\s+(?:are\s+you|you\s+(?:were\s+)?(?:created|built|made|designed))|'
    r'describe\s+yourself)\b',
    re.I,
)

# Patterns that teach the self a new attribute
_SELF_TEACH_RE = re.compile(
    r'\b(your|you)\b',
    re.I,
)

# Attribute extraction: "your name is Seed" / "you are called Seed"
_ATTR_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r'\byour\s+name\s+is\s+(.+)', re.I),                    "name"),
    (re.compile(r'\byou\s+(?:are\s+)?called\s+(.+)', re.I),             "name"),
    (re.compile(r'.*?\bcall\s+you\s+(?!(?:back|later|tomorrow|tonight|soon|again|sometimes|maybe|when|if|then|after|before|up|now|a|the)\b)([A-Za-z]+)', re.I), "name"),
    (re.compile(r'.*?\bchange\s+your\s+name\s+to\s+([A-Za-z]+)', re.I), "name"),
    (re.compile(r'\byour\s+version\s+is\s+(.+)', re.I),                 "version"),
    (re.compile(r'\byou\s+(?:were\s+)?(?:created|built|made)\s+by\s+(.+)', re.I), "created_by"),
    (re.compile(r'\byour\s+creator\s+is\s+(.+)', re.I),                 "created_by"),
    (re.compile(r'\byour\s+purpose\s+is\s+(.+)', re.I),                 "purpose"),
    (re.compile(r'\byour\s+role\s+is\s+(.+)', re.I),                    "role"),
    (re.compile(r'\byou\s+(?:are|is)\s+a\s+(.+)', re.I),               "description"),
    (re.compile(r'\byour\s+(.+?)\s+is\s+(.+)', re.I),                   "__generic__"),
]


# ──────────────────────────────────────────────────────────────────────────────
# SelfAttribute — one piece of self-knowledge
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class SelfAttribute:
    key: str
    value: str
    confidence: float = 1.0
    source: str = "user_input"
    set_at: str = field(default_factory=lambda: datetime.now().isoformat())
    history: list[dict] = field(default_factory=list)

    def update(self, new_value: str, source: str = "user_input"):
        """Replace value; push old value into history."""
        self.history.append({
            "old_value": self.value,
            "replaced_at": datetime.now().isoformat(),
            "source": source,
        })
        self.value   = new_value.strip()
        self.source  = source
        self.set_at  = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "key":        self.key,
            "value":      self.value,
            "confidence": self.confidence,
            "source":     self.source,
            "set_at":     self.set_at,
            "history":    self.history,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SelfAttribute":
        obj = cls(
            key=d["key"], value=d["value"],
            confidence=d.get("confidence", 1.0),
            source=d.get("source", "vault"),
            set_at=d.get("set_at", datetime.now().isoformat()),
            history=d.get("history", []),
        )
        return obj


# ──────────────────────────────────────────────────────────────────────────────
# SelfQuery result
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class SelfQueryResult:
    """Returned when a query is routed to the self-model."""
    matched: bool                   # True if self-model had anything relevant
    attributes: dict[str, str]      # key → value snapshot relevant to the query
    focus: Optional[str]            # specific attribute asked about, if detectable
    all_attributes: dict[str, str]  # full identity snapshot


# ──────────────────────────────────────────────────────────────────────────────
# SelfModel
# ──────────────────────────────────────────────────────────────────────────────
class SelfModel:
    """
    Stores and retrieves the assistant's self-knowledge.

    All attributes live in vault/meta/self_model.json — never in graph nodes.
    The RetrievalEngine must never query this store.
    """

    # Default bootstrap attributes (can be overwritten by user teaching)
    _DEFAULTS: dict[str, str] = {}

    def __init__(self, self_model_path: Optional[Path] = None):
        self._path: Optional[Path] = self_model_path
        self._attrs: dict[str, SelfAttribute] = {}
        if self_model_path and self_model_path.exists():
            self._load()
        else:
            self._bootstrap()
            if self_model_path:
                self.save()

    # ── Public API ────────────────────────────────────────────────────────────

    def get(self, key: str) -> Optional[str]:
        attr = self._attrs.get(key)
        return attr.value if attr else None

    def set(self, key: str, value: str, source: str = "user_input") -> bool:
        """
        Set or update an attribute. Returns True if this is an update (old
        value replaced), False if it is a new attribute.
        """
        value = value.strip().rstrip(".,;:")
        if key in self._attrs:
            self._attrs[key].update(value, source)
            self.save()
            return True   # update
        else:
            self._attrs[key] = SelfAttribute(key=key, value=value, source=source)
            self.save()
            return False  # new

    def snapshot(self) -> dict[str, str]:
        """Return a flat {key: value} dict of all attributes."""
        return {k: a.value for k, a in self._attrs.items()}

    def query(self, focus: Optional[str] = None) -> SelfQueryResult:
        """
        Answer a self-directed query.
        If `focus` is given (e.g. "name"), return that attribute prominently.
        """
        snap = self.snapshot()
        if not snap:
            return SelfQueryResult(matched=False, attributes={},
                                   focus=focus, all_attributes={})
        if focus and focus in snap:
            return SelfQueryResult(matched=True, attributes={focus: snap[focus]},
                                   focus=focus, all_attributes=snap)
        return SelfQueryResult(matched=bool(snap), attributes=snap,
                               focus=focus, all_attributes=snap)

    def to_prompt_block(self) -> str:
        """
        Inject self-identity into the LLM prompt.
        Placed in its own block — never merged with evidence or persona.
        """
        snap = self.snapshot()
        if not snap:
            return ""
        lines = ["SELF IDENTITY (use these facts when referring to yourself):"]
        for k, v in snap.items():
            lines.append(f"  • {k.replace('_', ' ').capitalize()}: {v}")
        return "\n".join(lines)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self):
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: a.to_dict() for k, a in self._attrs.items()}
        self._path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load(self):
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._attrs = {k: SelfAttribute.from_dict(v) for k, v in raw.items()}
        except Exception:
            self._bootstrap()

    def _bootstrap(self):
        for k, v in self._DEFAULTS.items():
            self._attrs[k] = SelfAttribute(key=k, value=v, source="bootstrap")


# ──────────────────────────────────────────────────────────────────────────────
# IdentityResolver
# ──────────────────────────────────────────────────────────────────────────────
class IdentityResolver:
    """
    Examines raw user text BEFORE retrieval and determines:
      1. Does this text reference the assistant itself?
      2. Is it a self-teaching statement ("your name is Seed")?
      3. Is it a self-query ("what is your name?")?
      4. What attribute is being referenced or set?

    Used by the Orchestrator for query routing.
    """

    def __init__(self, self_model: SelfModel):
        self.self_model = self_model

    # ── Route detection ───────────────────────────────────────────────────────

    def references_self(self, text: str) -> bool:
        """Return True if the text is directed at the assistant's identity (not just capability)."""
        lower = text.lower()

        # Fast-path: if it explicitly asks about a self-attribute, always True
        if _SELF_ATTR_RE.search(text):
            return True

        # If this looks like a capability/knowledge question ("do you know what X is?"),
        # DON'T treat the incidental "you" as a self-reference.
        if _CAPABILITY_QUERY_RE.search(text):
            return False

        # Check self tokens
        for tok in SELF_TOKENS:
            if re.search(r'\b' + re.escape(tok) + r'\b', lower):
                return True
        # Check the current name if it differs from defaults
        name = self.self_model.get("name") or ""
        if name and name.lower() not in ("assistant",) and name.lower() in lower:
            return True
        # Explicit self-query patterns
        if _SELF_QUERY_RE.search(lower):
            return True
        return False

    def is_self_teaching(self, text: str) -> bool:
        """Return True if the text is asserting/updating a self-attribute."""
        if text.strip().endswith("?"):
            return False
        return _SELF_TEACH_RE.search(text) is not None and self._extract_attribute(text) is not None

    def is_self_query(self, text: str) -> bool:
        """Return True if the text is asking about the assistant."""
        t = text.strip()
        is_q = t.endswith("?") or any(w in t.lower() for w in ("who", "what", "where", "when", "why", "how", "which", "do", "does", "did", "can", "could", "will", "would", "should"))
        return self.references_self(t) and (is_q or _SELF_ATTR_RE.search(t) is not None or _SELF_QUERY_RE.search(t) is not None)

    # ── Attribute extraction ──────────────────────────────────────────────────

    def _extract_attribute(self, text: str) -> Optional[tuple[str, str]]:
        """
        Try to extract (attribute_key, value) from a teaching statement.
        Returns None if no attribute can be identified.
        """
        # Strip learn/remember prefixes
        clean = re.sub(
            r'^(?:remember\s+that\s+|learn\s*[:]?\s*|note\s+that\s+)',
            '', text.strip(), flags=re.I,
        ).strip()

        m_creator = re.search(r'\b([a-zA-Z]+)\s+(?:created|built|made|designed)\s+you\b', clean, re.I)
        if m_creator:
            creator_name = m_creator.group(1).strip()
            lower_name = creator_name.lower()
            if lower_name in ("i", "we") or (len(lower_name) > 1 and lower_name not in ("of", "that", "it", "this", "which", "who", "what", "where", "when", "how", "why", "just", "have", "has", "had", "then", "there", "here", "kind")):
                val = "__user__" if lower_name in ("i", "we", "me") else creator_name
                return ("created_by", val)

        for pattern, attr_key in _ATTR_PATTERNS:
            m = pattern.match(clean)
            if not m:
                continue
            if attr_key == "__generic__":
                # "your <key> is <value>"
                key   = m.group(1).strip().lower().replace(" ", "_")
                value = m.group(2).strip()
                return (key, value)
            else:
                return (attr_key, m.group(1).strip())
        return None

    def extract_attribute(self, text: str) -> Optional[tuple[str, str]]:
        """Public wrapper for attribute extraction."""
        return self._extract_attribute(text)

    def detect_query_focus(self, text: str) -> Optional[str]:
        """
        Identify which self-attribute the query is asking about.
        Returns the attribute key, or None if it's a general self-query.
        """
        lower = text.lower()
        if "name" in lower:
            return "name"
        if "version" in lower:
            return "version"
        if "created" in lower or "made" in lower or "built" in lower or "creator" in lower:
            return "created_by"
        if "purpose" in lower or "role" in lower or "do" in lower:
            return "role"
        if "describe" in lower or "who are you" in lower or "what are you" in lower:
            return None  # general — return full snapshot
        return None

    # ── Teaching ──────────────────────────────────────────────────────────────

    def apply_teaching(self, text: str, source: str = "user_input") -> Optional[dict]:
        """
        Parse a self-teaching statement and update the SelfModel.
        Returns a report dict, or None if parsing failed.
        """
        result = self._extract_attribute(text)
        if result is None:
            return None
        key, value = result
        was_update = self.self_model.set(key, value, source)
        return {
            "attribute": key,
            "value":     value,
            "was_update": was_update,
        }
