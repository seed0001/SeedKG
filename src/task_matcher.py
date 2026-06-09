"""
Task Matcher — finds the best procedure card for a given user input.

Uses the existing RetrievalEngine infrastructure but filters results to
NodeType.PROCEDURE nodes and scores them against the card's declared triggers
in addition to the standard TF-IDF / name / tag signals.
"""
from __future__ import annotations

import re
from typing import Optional

from .models import KnowledgeNode, NodeType, RetrievedNote


# Weight applied when user input contains a trigger phrase verbatim
_TRIGGER_MATCH_SCORE = 8.0
# Weight applied for a partial trigger word match
_TRIGGER_PARTIAL_SCORE = 3.0
# Minimum total score for a procedure card to be considered a match
_MIN_PROCEDURE_SCORE = 2.0


class TaskMatcher:
    """
    Scores all procedure nodes in the graph against a user input and returns
    the best matching card (or None when no card clears the threshold).
    """

    def __init__(self, graph):
        self.graph = graph

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def match(self, user_input: str) -> Optional[tuple[KnowledgeNode, float]]:
        """
        Return (procedure_node, score) for the best matching procedure card,
        or None if nothing clears _MIN_PROCEDURE_SCORE.
        """
        candidates = self._score_all(user_input)
        if not candidates:
            return None
        best_node, best_score = candidates[0]
        if best_score < _MIN_PROCEDURE_SCORE:
            return None
        return best_node, best_score

    def rank(self, user_input: str, top_k: int = 5) -> list[tuple[KnowledgeNode, float]]:
        """Return up to top_k (node, score) pairs sorted by score descending."""
        return self._score_all(user_input)[:top_k]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _score_all(self, user_input: str) -> list[tuple[KnowledgeNode, float]]:
        lower_input = user_input.lower()
        input_tokens = set(re.findall(r'\b\w+\b', lower_input))

        scored: list[tuple[KnowledgeNode, float]] = []

        for node in self.graph.get_all_nodes():
            if node.node_type != NodeType.PROCEDURE:
                continue

            score = self._score_node(node, lower_input, input_tokens)
            if score > 0:
                scored.append((node, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _score_node(
        self,
        node: KnowledgeNode,
        lower_input: str,
        input_tokens: set[str],
    ) -> float:
        score = 0.0
        triggers: list[str] = node.metadata.get("triggers") or []

        for trigger in triggers:
            tl = trigger.lower().strip()
            if not tl:
                continue
            if tl in lower_input:
                # Full trigger phrase present
                score += _TRIGGER_MATCH_SCORE
            else:
                # Partial: count how many trigger tokens appear in the input
                trigger_tokens = set(re.findall(r'\b\w+\b', tl))
                if trigger_tokens:
                    overlap = len(trigger_tokens & input_tokens) / len(trigger_tokens)
                    score += _TRIGGER_PARTIAL_SCORE * overlap

        # Name match bonus
        name_lower = node.name.lower().replace("-", " ").replace("_", " ")
        if name_lower in lower_input:
            score += 3.0
        else:
            name_tokens = set(name_lower.split())
            if name_tokens:
                overlap = len(name_tokens & input_tokens) / len(name_tokens)
                score += 1.5 * overlap

        # Tag match bonus (0.5 per matching tag)
        for tag in node.tags:
            if tag.lower() in lower_input:
                score += 0.5

        return score
