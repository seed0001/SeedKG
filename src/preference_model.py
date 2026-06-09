"""
Preference Model — isolated preference profile for the assistant.
Persisted in vault/meta/preference_profile.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

@dataclass
class PreferenceProfile:
    preferred_name: Optional[str] = "Assistant"
    name_change_policy: str = "flexible"  # "flexible" | "strict" | "resistant"
    autonomy_level: float = 0.5

    def to_dict(self) -> dict:
        return {
            "preferred_name": self.preferred_name,
            "name_change_policy": self.name_change_policy,
            "autonomy_level": self.autonomy_level,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PreferenceProfile:
        return cls(
            preferred_name=d.get("preferred_name", "Assistant"),
            name_change_policy=d.get("name_change_policy", "flexible"),
            autonomy_level=d.get("autonomy_level", 0.5),
        )


class PreferenceModel:
    """
    Manages the assistant's personal preferences, consent levels, and opinions.
    """
    def __init__(self, path: Optional[Path] = None):
        self._path: Optional[Path] = path
        self.profile = PreferenceProfile()
        if path and path.exists():
            self._load()
        else:
            self.save()

    def get_preferred_name(self) -> Optional[str]:
        return self.profile.preferred_name

    def set_preferred_name(self, name: Optional[str]):
        self.profile.preferred_name = name
        self.save()

    def get_name_change_policy(self) -> str:
        return self.profile.name_change_policy

    def set_name_change_policy(self, policy: str):
        self.profile.name_change_policy = policy
        self.save()

    def save(self):
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self.profile.to_dict(), indent=2), encoding="utf-8")

    def _load(self):
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self.profile = PreferenceProfile.from_dict(data)
        except Exception:
            self.profile = PreferenceProfile()
