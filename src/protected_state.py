"""
Protected State Guard — confirmation layer for established identity values.

Philosophy
----------
Knowledge acquisition and state modification are different operations.
Teaching a new fact is easy.
Overwriting established identity requires confirmation.

Two categories
--------------
MUTABLE      — can update immediately (likes, interests, observations, memories)
PROTECTED    — requires user confirmation before replacement

Protected fields
----------------
  user_name         User's name as stored in UserModel
  assistant_name    Assistant's name in SelfModel
  assistant_creator Who created the assistant
  user_location     User's location (lower priority — silently updatable)
  persona_trait     Any persona float trait
  behavior_rule     Conduct instruction in BehaviorModel

Confirmation flow
-----------------
  1. Field is protected and an existing value is found
  2. New value differs from existing value
  3. PendingChange is queued; write is blocked
  4. Confirmation response generated (dynamic, not templated)
  5. User replies with confirm/reject keyword
  6. Change applied or discarded
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Protected field registry
# ─────────────────────────────────────────────────────────────────────────────

PROTECTED_FIELDS: frozenset[str] = frozenset({
    "user_name",
    "assistant_name",
    "assistant_creator",
    "assistant_identity",
    "persona_trait",
    "behavior_rule",
})

# ─────────────────────────────────────────────────────────────────────────────
# Confirmation / rejection detection
# ─────────────────────────────────────────────────────────────────────────────

_CONFIRM_RE = re.compile(
    r'\b(?:yes|yeah|yep|yup|confirm|confirmed|do\s+it|change\s+it|'
    r'replace\s+it|go\s+ahead|sounds\s+good|sure|ok(?:ay)?|'
    r'update\s+it|switch\s+it|make\s+the\s+change|accept)\b',
    re.I,
)

_REJECT_RE = re.compile(
    r'\b(?:no|nope|nah|cancel|keep\s+(?:it|current|the\s+current)|'
    r'leave\s+it(?:\s+alone)?|don\'?t|forget\s+it|abort|'
    r'never\s+mind|nevermind|revert|keep\s+(?:my|the)\s+\w+)\b',
    re.I,
)


def detect_confirmation(text: str) -> Optional[str]:
    """
    Return "confirm", "reject", or None based on the user's reply text.
    Only fires when a pending change is active.
    """
    t = text.strip()
    if _CONFIRM_RE.search(t):
        return "confirm"
    if _REJECT_RE.search(t):
        return "reject"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PendingChange:
    field: str           # e.g. "user_name", "assistant_name"
    old_value: str
    new_value: str
    source_text: str     # original user input that triggered the conflict
    requires_confirmation: bool = True
    # Internal: callable that applies the change when confirmed
    # Stored as a lambda/closure by the orchestrator; not serialised.
    _apply_fn: object = field(default=None, repr=False, compare=False)

    def apply(self) -> None:
        if self._apply_fn:
            self._apply_fn()

    def to_dict(self) -> dict:
        return {
            "field":                self.field,
            "old_value":            self.old_value,
            "new_value":            self.new_value,
            "source_text":          self.source_text,
            "requires_confirmation": self.requires_confirmation,
            "status":               "awaiting_confirmation",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Guard
# ─────────────────────────────────────────────────────────────────────────────

class ProtectedStateGuard:
    """
    Detects conflicts between an incoming value and an established protected
    field, queues a PendingChange, and generates natural confirmation requests.

    Usage (inside orchestrator handlers)
    -------------------------------------
        pending = self.state_guard.check(
            field="user_name",
            old_value=self.user_model.get("name") or "",
            new_value=extracted_name,
            source_text=text,
            apply_fn=lambda: self.user_model.set("name", extracted_name),
        )
        if pending:
            self._pending_change = pending
            return self._confirmation_trace(pending, t0, signals)
        # else: proceed with write
    """

    def check(
        self,
        field: str,
        old_value: str,
        new_value: str,
        source_text: str,
        apply_fn=None,
    ) -> Optional[PendingChange]:
        """
        Return a PendingChange if confirmation is needed, else None.
        Conditions:
          - field is in PROTECTED_FIELDS
          - old_value is non-empty
          - new_value differs from old_value (case-insensitive)
        """
        if field not in PROTECTED_FIELDS:
            return None
        if not old_value or not old_value.strip():
            return None
        if old_value.strip().lower() == new_value.strip().lower():
            return None

        return PendingChange(
            field=field,
            old_value=old_value.strip(),
            new_value=new_value.strip(),
            source_text=source_text,
            requires_confirmation=True,
            _apply_fn=apply_fn,
        )

    def confirmation_message(self, pending: PendingChange) -> str:
        """
        Generate a natural confirmation request.  Dynamic — no fixed templates.
        Phrasing varies by field type.
        """
        old = f"**{pending.old_value}**"
        new = f"**{pending.new_value}**"

        if pending.field == "user_name":
            return (
                f"I currently know you as {old}. "
                f"Should I replace that with {new}?"
            )
        if pending.field == "assistant_name":
            return (
                f"I've been using {old} as my name. "
                f"Do you want me to switch to {new}?"
            )
        if pending.field in ("assistant_creator", "assistant_identity"):
            label = pending.field.replace("assistant_", "").replace("_", " ")
            return (
                f"My {label} is currently recorded as {old}. "
                f"Should I update it to {new}?"
            )
        if pending.field == "persona_trait":
            return (
                f"My {pending.old_value.split(':')[0] if ':' in pending.old_value else 'trait'} "
                f"is currently set to {old}. "
                f"Should I update it to {new}?"
            )
        if pending.field == "behavior_rule":
            return (
                f"I already have a rule covering that behavior ({old}). "
                f"Do you want me to replace it with {new}, or keep both?"
            )
        # Generic fallback
        label = pending.field.replace("_", " ")
        return (
            f"I currently have {old} recorded for {label}. "
            f"Should I replace it with {new}?"
        )

    def rejection_message(self, pending: PendingChange) -> str:
        old = f"**{pending.old_value}**"
        label = pending.field.replace("_", " ")
        return f"Understood. I'll keep {old} as your {label}."

    def confirmation_applied_message(self, pending: PendingChange) -> str:
        new = f"**{pending.new_value}**"
        label = pending.field.replace("_", " ")
        return f"Done. I've updated your {label} to {new}."
