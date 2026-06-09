"""
Behavior Model — manages instructions about assistant conduct.
Persisted in vault/meta/behavior_model.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Any
from datetime import datetime

class BehaviorModel:
    """
    Stores and retrieves user behavior instructions.
    Persisted in vault/meta/behavior_model.json.
    """
    def __init__(self, behavior_model_path: Optional[Path] = None):
        self._path: Optional[Path] = behavior_model_path
        self._rules: list[dict[str, Any]] = []
        if behavior_model_path and behavior_model_path.exists():
            self._load()

    def add_rule(self, user_input: str) -> dict[str, Any]:
        """
        Parse and store a behavior rule from the user input.
        """
        lower = user_input.lower()
        
        # Heuristics for rule extraction
        category = "general_conduct"
        rule_text = user_input.strip()

        if any(w in lower for w in ["unsure", "uncertain", "what to say", "don't know"]):
            category = "fallback_response"
            rule_text = "When uncertain, acknowledge uncertainty and ask for clarification."
        elif any(w in lower for w in ["polite", "friendly", "kind"]):
            category = "politeness"
        elif any(w in lower for w in ["brief", "short", "concise"]):
            category = "verbosity"
        
        # Strip trailing punctuation for the clean rule representation
        rule_text = rule_text.rstrip(".!?")
        
        new_rule = {
            "type": "behavior_rule",
            "category": category,
            "rule": rule_text,
            "created_at": datetime.now().isoformat(),
            "raw_input": user_input
        }
        
        self._rules.append(new_rule)
        self.save()
        return new_rule

    def get_rules(self) -> list[dict[str, Any]]:
        return self._rules

    def save(self):
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._rules, indent=2), encoding="utf-8")

    def _load(self):
        try:
            self._rules = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            self._rules = []
