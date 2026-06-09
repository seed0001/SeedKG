"""
Token Bucket Classifier — universal input analysis layer.

Runs BEFORE routing on every user input.

Philosophy
----------
The cognitive architecture guarantees no fact, inference, or retrieval is hidden.
This component extends that guarantee to input processing:
  Every token must belong to at least one bucket.
  Nothing is silently discarded.
  Unknown tokens are flagged, counted, and surfaced — never dropped.

Pipeline position
-----------------
  User Input
    → TokenBucketClassifier.classify()   ← this file
    → Route Scoring
    → routing.py (classify_input)
    → Retrieval / Learning
    → Evidence Packet

Design constraints (v1)
------------------------
  * Fully deterministic — no LLM, no embeddings, no semantic guessing
  * Explicit token-to-bucket mappings only
  * Traceability first
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Bucket definitions
# ─────────────────────────────────────────────────────────────────────────────

# Each entry: token (lowercase) → {"bucket": BUCKET_NAME, "weight": int}
# Weights reflect how strongly a token signals its bucket.
# Higher = stronger signal.

TOKEN_BUCKETS: dict[str, dict] = {

    # ── MEMORY ───────────────────────────────────────────────────────────────
    "memory":       {"bucket": "MEMORY", "weight": 5},
    "remember":     {"bucket": "MEMORY", "weight": 8},
    "remembered":   {"bucket": "MEMORY", "weight": 7},
    "forgot":       {"bucket": "MEMORY", "weight": 10},
    "forget":       {"bucket": "MEMORY", "weight": 9},
    "forgotten":    {"bucket": "MEMORY", "weight": 9},
    "recall":       {"bucket": "MEMORY", "weight": 8},
    "stored":       {"bucket": "MEMORY", "weight": 6},
    "store":        {"bucket": "MEMORY", "weight": 6},
    "learned":      {"bucket": "MEMORY", "weight": 6},
    "learn":        {"bucket": "MEMORY", "weight": 5},
    "taught":       {"bucket": "MEMORY", "weight": 6},
    "teach":        {"bucket": "MEMORY", "weight": 5},
    "note":         {"bucket": "MEMORY", "weight": 4},
    "noted":        {"bucket": "MEMORY", "weight": 4},
    "know":         {"bucket": "MEMORY", "weight": 4},
    "knew":         {"bucket": "MEMORY", "weight": 4},
    "knowledge":    {"bucket": "MEMORY", "weight": 5},

    # ── GREETING ─────────────────────────────────────────────────────────────
    "hello":        {"bucket": "GREETING", "weight": 10},
    "hi":           {"bucket": "GREETING", "weight": 10},
    "hey":          {"bucket": "GREETING", "weight": 8},
    "howdy":        {"bucket": "GREETING", "weight": 8},
    "greetings":    {"bucket": "GREETING", "weight": 9},
    "sup":          {"bucket": "GREETING", "weight": 6},
    "yo":           {"bucket": "GREETING", "weight": 5},
    "morning":      {"bucket": "GREETING", "weight": 6},
    "afternoon":    {"bucket": "GREETING", "weight": 5},
    "evening":      {"bucket": "GREETING", "weight": 5},
    "welcome":      {"bucket": "GREETING", "weight": 6},
    "hiya":         {"bucket": "GREETING", "weight": 8},

    # ── FAREWELL ─────────────────────────────────────────────────────────────
    "bye":          {"bucket": "FAREWELL", "weight": 10},
    "goodbye":      {"bucket": "FAREWELL", "weight": 10},
    "later":        {"bucket": "FAREWELL", "weight": 7},
    "farewell":     {"bucket": "FAREWELL", "weight": 10},
    "cya":          {"bucket": "FAREWELL", "weight": 8},
    "ttyl":         {"bucket": "FAREWELL", "weight": 8},
    "peace":        {"bucket": "FAREWELL", "weight": 5},
    "goodnight":    {"bucket": "FAREWELL", "weight": 9},
    "night":        {"bucket": "FAREWELL", "weight": 6},
    "done":         {"bucket": "FAREWELL", "weight": 3},

    # ── SOCIAL ───────────────────────────────────────────────────────────────
    "thanks":       {"bucket": "SOCIAL", "weight": 8},
    "thank":        {"bucket": "SOCIAL", "weight": 7},
    "please":       {"bucket": "SOCIAL", "weight": 5},
    "sorry":        {"bucket": "SOCIAL", "weight": 6},
    "excuse":       {"bucket": "SOCIAL", "weight": 4},
    "awesome":      {"bucket": "SOCIAL", "weight": 5},
    "great":        {"bucket": "SOCIAL", "weight": 4},
    "nice":         {"bucket": "SOCIAL", "weight": 4},
    "cool":         {"bucket": "SOCIAL", "weight": 3},
    "good":         {"bucket": "SOCIAL", "weight": 3},
    "perfect":      {"bucket": "SOCIAL", "weight": 5},
    "wonderful":    {"bucket": "SOCIAL", "weight": 5},
    "appreciate":   {"bucket": "SOCIAL", "weight": 7},

    # ── QUERY ────────────────────────────────────────────────────────────────
    "what":         {"bucket": "QUERY", "weight": 6},
    "who":          {"bucket": "QUERY", "weight": 6},
    "where":        {"bucket": "QUERY", "weight": 6},
    "when":         {"bucket": "QUERY", "weight": 6},
    "why":          {"bucket": "QUERY", "weight": 6},
    "how":          {"bucket": "QUERY", "weight": 5},
    "which":        {"bucket": "QUERY", "weight": 5},
    "whose":        {"bucket": "QUERY", "weight": 5},
    "does":         {"bucket": "QUERY", "weight": 5},
    "do":           {"bucket": "QUERY", "weight": 4},
    "did":          {"bucket": "QUERY", "weight": 5},
    "is":           {"bucket": "QUERY", "weight": 3},
    "are":          {"bucket": "QUERY", "weight": 3},
    "was":          {"bucket": "QUERY", "weight": 3},
    "were":         {"bucket": "QUERY", "weight": 3},
    "can":          {"bucket": "QUERY", "weight": 4},
    "could":        {"bucket": "QUERY", "weight": 4},
    "would":        {"bucket": "QUERY", "weight": 4},
    "should":       {"bucket": "QUERY", "weight": 4},
    "tell":         {"bucket": "QUERY", "weight": 5},

    # ── TEACHING / ASSERTION ─────────────────────────────────────────────────
    "fact":         {"bucket": "TEACHING", "weight": 7},
    "true":         {"bucket": "TEACHING", "weight": 5},
    "actually":     {"bucket": "TEACHING", "weight": 6},
    "correct":      {"bucket": "TEACHING", "weight": 6},
    "right":        {"bucket": "TEACHING", "weight": 4},
    "exactly":      {"bucket": "TEACHING", "weight": 5},
    "information":  {"bucket": "TEACHING", "weight": 5},
    "data":         {"bucket": "TEACHING", "weight": 4},
    "concept":      {"bucket": "TEACHING", "weight": 5},
    "definition":   {"bucket": "TEACHING", "weight": 6},
    "means":        {"bucket": "TEACHING", "weight": 5},
    "define":       {"bucket": "TEACHING", "weight": 7},

    # ── IDENTITY ─────────────────────────────────────────────────────────────
    "name":         {"bucket": "IDENTITY", "weight": 7},
    "called":       {"bucket": "IDENTITY", "weight": 7},
    "am":           {"bucket": "IDENTITY", "weight": 4},
    "myself":       {"bucket": "IDENTITY", "weight": 6},
    "yourself":     {"bucket": "IDENTITY", "weight": 6},
    "identity":     {"bucket": "IDENTITY", "weight": 8},
    "self":         {"bucket": "IDENTITY", "weight": 6},
    "person":       {"bucket": "IDENTITY", "weight": 5},
    "i":            {"bucket": "IDENTITY", "weight": 2},
    "me":           {"bucket": "IDENTITY", "weight": 3},
    "my":           {"bucket": "IDENTITY", "weight": 3},
    "your":         {"bucket": "IDENTITY", "weight": 3},
    "you":          {"bucket": "IDENTITY", "weight": 3},

    # ── LOCATION ─────────────────────────────────────────────────────────────
    "live":         {"bucket": "LOCATION", "weight": 7},
    "lives":        {"bucket": "LOCATION", "weight": 7},
    "located":      {"bucket": "LOCATION", "weight": 8},
    "reside":       {"bucket": "LOCATION", "weight": 8},
    "resides":      {"bucket": "LOCATION", "weight": 8},
    "from":         {"bucket": "LOCATION", "weight": 4},
    "city":         {"bucket": "LOCATION", "weight": 6},
    "state":        {"bucket": "LOCATION", "weight": 6},
    "country":      {"bucket": "LOCATION", "weight": 6},
    "address":      {"bucket": "LOCATION", "weight": 7},
    "place":        {"bucket": "LOCATION", "weight": 5},
    "location":     {"bucket": "LOCATION", "weight": 8},

    # ── OWNERSHIP ────────────────────────────────────────────────────────────
    "own":          {"bucket": "OWNERSHIP", "weight": 8},
    "owns":         {"bucket": "OWNERSHIP", "weight": 8},
    "owned":        {"bucket": "OWNERSHIP", "weight": 7},
    "have":         {"bucket": "OWNERSHIP", "weight": 5},
    "has":          {"bucket": "OWNERSHIP", "weight": 5},
    "belong":       {"bucket": "OWNERSHIP", "weight": 7},
    "belongs":      {"bucket": "OWNERSHIP", "weight": 7},
    "mine":         {"bucket": "OWNERSHIP", "weight": 7},
    "possess":      {"bucket": "OWNERSHIP", "weight": 8},
    "possesses":    {"bucket": "OWNERSHIP", "weight": 8},

    # ── RELATIONSHIP ─────────────────────────────────────────────────────────
    "friend":       {"bucket": "RELATIONSHIP", "weight": 7},
    "friends":      {"bucket": "RELATIONSHIP", "weight": 7},
    "family":       {"bucket": "RELATIONSHIP", "weight": 7},
    "parent":       {"bucket": "RELATIONSHIP", "weight": 7},
    "child":        {"bucket": "RELATIONSHIP", "weight": 7},
    "sibling":      {"bucket": "RELATIONSHIP", "weight": 7},
    "brother":      {"bucket": "RELATIONSHIP", "weight": 7},
    "sister":       {"bucket": "RELATIONSHIP", "weight": 7},
    "partner":      {"bucket": "RELATIONSHIP", "weight": 7},
    "spouse":       {"bucket": "RELATIONSHIP", "weight": 7},
    "married":      {"bucket": "RELATIONSHIP", "weight": 8},
    "related":      {"bucket": "RELATIONSHIP", "weight": 6},
    "knows":        {"bucket": "RELATIONSHIP", "weight": 6},
    "connected":    {"bucket": "RELATIONSHIP", "weight": 5},
    "son":          {"bucket": "RELATIONSHIP", "weight": 7},
    "daughter":     {"bucket": "RELATIONSHIP", "weight": 7},
    "father":       {"bucket": "RELATIONSHIP", "weight": 7},
    "mother":       {"bucket": "RELATIONSHIP", "weight": 7},

    # ── INFERENCE ────────────────────────────────────────────────────────────
    "therefore":    {"bucket": "INFERENCE", "weight": 8},
    "thus":         {"bucket": "INFERENCE", "weight": 8},
    "hence":        {"bucket": "INFERENCE", "weight": 8},
    "because":      {"bucket": "INFERENCE", "weight": 6},
    "implies":      {"bucket": "INFERENCE", "weight": 8},
    "conclude":     {"bucket": "INFERENCE", "weight": 8},
    "infer":        {"bucket": "INFERENCE", "weight": 8},
    "means":        {"bucket": "INFERENCE", "weight": 5},
    "suggests":     {"bucket": "INFERENCE", "weight": 7},
    "follows":      {"bucket": "INFERENCE", "weight": 6},
    "since":        {"bucket": "INFERENCE", "weight": 5},
    "so":           {"bucket": "INFERENCE", "weight": 3},

    # ── CORRECTION ───────────────────────────────────────────────────────────
    "correction":   {"bucket": "CORRECTION", "weight": 10},
    "wrong":        {"bucket": "CORRECTION", "weight": 8},
    "incorrect":    {"bucket": "CORRECTION", "weight": 9},
    "mistake":      {"bucket": "CORRECTION", "weight": 8},
    "error":        {"bucket": "CORRECTION", "weight": 7},
    "fix":          {"bucket": "CORRECTION", "weight": 7},
    "fixed":        {"bucket": "CORRECTION", "weight": 6},
    "update":       {"bucket": "CORRECTION", "weight": 6},
    "changed":      {"bucket": "CORRECTION", "weight": 5},
    "change":       {"bucket": "CORRECTION", "weight": 5},
    "different":    {"bucket": "CORRECTION", "weight": 5},
    "instead":      {"bucket": "CORRECTION", "weight": 6},

    # ── NEGATION ─────────────────────────────────────────────────────────────
    "not":          {"bucket": "NEGATION", "weight": 7},
    "no":           {"bucket": "NEGATION", "weight": 6},
    "never":        {"bucket": "NEGATION", "weight": 8},
    "none":         {"bucket": "NEGATION", "weight": 7},
    "nothing":      {"bucket": "NEGATION", "weight": 7},
    "neither":      {"bucket": "NEGATION", "weight": 7},
    "nor":          {"bucket": "NEGATION", "weight": 6},
    "without":      {"bucket": "NEGATION", "weight": 5},
    "cant":         {"bucket": "NEGATION", "weight": 7},
    "wont":         {"bucket": "NEGATION", "weight": 7},
    "isnt":         {"bucket": "NEGATION", "weight": 7},
    "doesnt":       {"bucket": "NEGATION", "weight": 7},
    "didnt":        {"bucket": "NEGATION", "weight": 7},

    # ── TEMPLATE ─────────────────────────────────────────────────────────────
    "template":     {"bucket": "TEMPLATE", "weight": 8},
    "format":       {"bucket": "TEMPLATE", "weight": 6},
    "structure":    {"bucket": "TEMPLATE", "weight": 5},
    "pattern":      {"bucket": "TEMPLATE", "weight": 5},
    "layout":       {"bucket": "TEMPLATE", "weight": 5},
    "schema":       {"bucket": "TEMPLATE", "weight": 7},
    "blueprint":    {"bucket": "TEMPLATE", "weight": 7},

    # ── BUG_REPORT ───────────────────────────────────────────────────────────
    "bug":          {"bucket": "BUG_REPORT", "weight": 10},
    "broken":       {"bucket": "BUG_REPORT", "weight": 9},
    "crash":        {"bucket": "BUG_REPORT", "weight": 9},
    "crashed":      {"bucket": "BUG_REPORT", "weight": 9},
    "fail":         {"bucket": "BUG_REPORT", "weight": 8},
    "failed":       {"bucket": "BUG_REPORT", "weight": 8},
    "issue":        {"bucket": "BUG_REPORT", "weight": 7},
    "problem":      {"bucket": "BUG_REPORT", "weight": 7},
    "glitch":       {"bucket": "BUG_REPORT", "weight": 9},
    "stuck":        {"bucket": "BUG_REPORT", "weight": 6},
    "broken":       {"bucket": "BUG_REPORT", "weight": 9},
    "doesnt work":  {"bucket": "BUG_REPORT", "weight": 10},
    "not working":  {"bucket": "BUG_REPORT", "weight": 10},
    "exception":    {"bucket": "BUG_REPORT", "weight": 9},
    "traceback":    {"bucket": "BUG_REPORT", "weight": 10},

    # ── SYSTEM_COMMAND ───────────────────────────────────────────────────────
    "consolidate":  {"bucket": "SYSTEM_COMMAND", "weight": 10},
    "reload":       {"bucket": "SYSTEM_COMMAND", "weight": 9},
    "reset":        {"bucket": "SYSTEM_COMMAND", "weight": 9},
    "export":       {"bucket": "SYSTEM_COMMAND", "weight": 8},
    "inspect":      {"bucket": "SYSTEM_COMMAND", "weight": 8},
    "debug":        {"bucket": "SYSTEM_COMMAND", "weight": 8},
    "stats":        {"bucket": "SYSTEM_COMMAND", "weight": 7},
    "engine":       {"bucket": "SYSTEM_COMMAND", "weight": 7},

    # ── HESITATION (speech artifacts) ────────────────────────────────────────
    "uh":           {"bucket": "HESITATION", "weight": 5},
    "um":           {"bucket": "HESITATION", "weight": 5},
    "er":           {"bucket": "HESITATION", "weight": 4},
    "uhh":          {"bucket": "HESITATION", "weight": 5},
    "umm":          {"bucket": "HESITATION", "weight": 5},
    "hmm":          {"bucket": "HESITATION", "weight": 4},
    "hm":           {"bucket": "HESITATION", "weight": 4},
    "ah":           {"bucket": "HESITATION", "weight": 3},
    "aha":          {"bucket": "HESITATION", "weight": 3},
    "uhm":          {"bucket": "HESITATION", "weight": 5},

    # ── SELF_CORRECTION ──────────────────────────────────────────────────────
    "wait":         {"bucket": "SELF_CORRECTION", "weight": 7},
    "nevermind":    {"bucket": "SELF_CORRECTION", "weight": 9},
    "nvm":          {"bucket": "SELF_CORRECTION", "weight": 9},
    "scratch":      {"bucket": "SELF_CORRECTION", "weight": 7},
    "ignore":       {"bucket": "SELF_CORRECTION", "weight": 7},
    "rephrase":     {"bucket": "SELF_CORRECTION", "weight": 8},
    "meant":        {"bucket": "SELF_CORRECTION", "weight": 7},

    # ── UNCERTAINTY ──────────────────────────────────────────────────────────
    "maybe":        {"bucket": "UNCERTAINTY", "weight": 8},
    "possibly":     {"bucket": "UNCERTAINTY", "weight": 8},
    "perhaps":      {"bucket": "UNCERTAINTY", "weight": 8},
    "might":        {"bucket": "UNCERTAINTY", "weight": 6},
    "probably":     {"bucket": "UNCERTAINTY", "weight": 7},
    "unsure":       {"bucket": "UNCERTAINTY", "weight": 9},
    "uncertain":    {"bucket": "UNCERTAINTY", "weight": 9},
    "idk":          {"bucket": "UNCERTAINTY", "weight": 8},
    "dunno":        {"bucket": "UNCERTAINTY", "weight": 8},
    "guess":        {"bucket": "UNCERTAINTY", "weight": 6},
    "suppose":      {"bucket": "UNCERTAINTY", "weight": 6},
    "reckon":       {"bucket": "UNCERTAINTY", "weight": 6},
    "think":        {"bucket": "UNCERTAINTY", "weight": 4},

    # ── FRUSTRATION ──────────────────────────────────────────────────────────
    "frustrated":   {"bucket": "FRUSTRATION", "weight": 10},
    "annoyed":      {"bucket": "FRUSTRATION", "weight": 9},
    "ugh":          {"bucket": "FRUSTRATION", "weight": 8},
    "argh":         {"bucket": "FRUSTRATION", "weight": 8},
    "ugh":          {"bucket": "FRUSTRATION", "weight": 8},
    "damn":         {"bucket": "FRUSTRATION", "weight": 7},
    "wtf":          {"bucket": "FRUSTRATION", "weight": 9},
    "seriously":    {"bucket": "FRUSTRATION", "weight": 5},
    "still":        {"bucket": "FRUSTRATION", "weight": 4},
    "again":        {"bucket": "FRUSTRATION", "weight": 5},
    "keeps":        {"bucket": "FRUSTRATION", "weight": 6},
    "always":       {"bucket": "FRUSTRATION", "weight": 4},

    # ── THINKING_OUT_LOUD ────────────────────────────────────────────────────
    "well":         {"bucket": "THINKING_OUT_LOUD", "weight": 4},
    "let":          {"bucket": "THINKING_OUT_LOUD", "weight": 3},
    "thinking":     {"bucket": "THINKING_OUT_LOUD", "weight": 6},
    "wonder":       {"bucket": "THINKING_OUT_LOUD", "weight": 7},
    "wondering":    {"bucket": "THINKING_OUT_LOUD", "weight": 7},
    "pondering":    {"bucket": "THINKING_OUT_LOUD", "weight": 8},
    "interesting":  {"bucket": "THINKING_OUT_LOUD", "weight": 5},
    "curious":      {"bucket": "THINKING_OUT_LOUD", "weight": 6},
    "huh":          {"bucket": "THINKING_OUT_LOUD", "weight": 5},
    "oh":           {"bucket": "THINKING_OUT_LOUD", "weight": 3},

    # ── VOICE_ERROR (voice-to-text artifacts) ────────────────────────────────
    "inaudible":    {"bucket": "VOICE_ERROR", "weight": 10},
    "unclear":      {"bucket": "VOICE_ERROR", "weight": 8},
    "garbled":      {"bucket": "VOICE_ERROR", "weight": 9},
    "noise":        {"bucket": "VOICE_ERROR", "weight": 6},
}

# ─────────────────────────────────────────────────────────────────────────────
# Bucket → suggested route mapping
# ─────────────────────────────────────────────────────────────────────────────

BUCKET_ROUTE_MAP: dict[str, str] = {
    "MEMORY":           "MEMORY_QUERY",
    "GREETING":         "SOCIAL",
    "FAREWELL":         "SOCIAL",
    "SOCIAL":           "SOCIAL",
    "QUERY":            "GRAPH_QUERY",
    "TEACHING":         "KNOWLEDGE",
    "IDENTITY":         "SELF_QUERY",
    "LOCATION":         "GRAPH_QUERY",
    "OWNERSHIP":        "GRAPH_QUERY",
    "RELATIONSHIP":     "GRAPH_QUERY",
    "INFERENCE":        "GRAPH_QUERY",
    "CORRECTION":       "KNOWLEDGE",
    "NEGATION":         "GRAPH_QUERY",
    "TEMPLATE":         "TEMPLATE_DISCUSSION",
    "BUG_REPORT":       "BUG_REPORT",
    "SYSTEM_COMMAND":   "COMMAND",
    "HESITATION":       "ARTIFACT",
    "SELF_CORRECTION":  "ARTIFACT",
    "UNCERTAINTY":      "ARTIFACT",
    "FRUSTRATION":      "ARTIFACT",
    "THINKING_OUT_LOUD":"ARTIFACT",
    "VOICE_ERROR":      "ARTIFACT",
    "UNKNOWN":          "UNKNOWN",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TokenMatch:
    token: str
    normalized: str
    bucket: str
    weight: float
    position: int          # token index in the original token list


GREETING_COOLDOWN_TURNS: int = 5        # turns before greeting weight resets
GREETING_COOLDOWN_SECONDS: float = 300  # seconds before greeting weight resets


@dataclass
class ResponseStrategy:
    """
    Advisory response plan derived from bucket scores.
    The routing engine may use this but is not required to.
    """
    greeting_present: bool
    primary_intent: str
    secondary_intents: list[str]
    greeting_only: bool        # True when greeting is the only detected intent
    repeated_greeting: bool    # True when a greeting was seen recently


@dataclass
class InputAnalysisPacket:
    original_text: str
    tokens: list[TokenMatch]
    bucket_scores: dict[str, float]       # bucket → total weight
    route_scores: dict[str, float]        # suggested_route → total weight
    unknown_tokens: list[str]             # tokens with no bucket mapping
    unknown_count: int
    confidence: float                     # 1.0 − (unknown_count / total_tokens)
    suggested_routes: list[dict]          # [{"route": ..., "score": ...}] sorted desc
    # Greeting metadata — populated by set_greeting_metadata()
    greeting_detected: bool = False
    greeting_strength: float = 0.0
    recent_greeting: bool = False
    greeting_suppressed: bool = False
    greeting_cooldown_active: bool = False
    response_strategy: Optional[ResponseStrategy] = None

    def set_greeting_metadata(
        self,
        last_greeting_turn: int,
        current_turn: int,
        cooldown_turns: int = GREETING_COOLDOWN_TURNS,
    ) -> None:
        """
        Populate greeting-state fields and apply cooldown weight reduction.
        Call this once per turn after initial classification, passing the
        current conversation_state values.
        """
        raw_greeting_score = self.bucket_scores.get("GREETING", 0.0)
        self.greeting_detected = raw_greeting_score > 0
        self.greeting_strength = raw_greeting_score

        recent = (
            last_greeting_turn >= 0
            and current_turn - last_greeting_turn < cooldown_turns
        )
        self.recent_greeting = recent
        self.greeting_cooldown_active = recent

        if recent and self.greeting_detected:
            # Dampen the greeting signal so substantive intents take priority
            self.bucket_scores["GREETING"] = raw_greeting_score * 0.2
            if "SOCIAL" in self.route_scores:
                self.route_scores["SOCIAL"] = (
                    self.route_scores["SOCIAL"]
                    - raw_greeting_score
                    + raw_greeting_score * 0.2
                )
            self.greeting_suppressed = True

        # Build ResponseStrategy
        routes_by_score = sorted(
            [(r["route"], r["score"]) for r in self.suggested_routes],
            key=lambda x: -x[1],
        )
        non_social = [(r, s) for r, s in routes_by_score if r not in ("SOCIAL", "ARTIFACT")]
        primary = non_social[0][0] if non_social else (routes_by_score[0][0] if routes_by_score else "UNKNOWN")
        secondary = [r for r, _ in non_social[1:]]
        self.response_strategy = ResponseStrategy(
            greeting_present=self.greeting_detected,
            primary_intent=primary,
            secondary_intents=secondary,
            greeting_only=self.greeting_detected and not non_social,
            repeated_greeting=recent and self.greeting_detected,
        )

    def to_dict(self) -> dict:
        rs = None
        if self.response_strategy:
            rs = {
                "greeting_present":  self.response_strategy.greeting_present,
                "primary_intent":    self.response_strategy.primary_intent,
                "secondary_intents": self.response_strategy.secondary_intents,
                "greeting_only":     self.response_strategy.greeting_only,
                "repeated_greeting": self.response_strategy.repeated_greeting,
            }
        return {
            "original_text":          self.original_text,
            "tokens": [
                {
                    "token":      t.token,
                    "normalized": t.normalized,
                    "bucket":     t.bucket,
                    "weight":     t.weight,
                    "position":   t.position,
                }
                for t in self.tokens
            ],
            "bucket_scores":          self.bucket_scores,
            "route_scores":           self.route_scores,
            "unknown_tokens":         self.unknown_tokens,
            "unknown_count":          self.unknown_count,
            "confidence":             round(self.confidence, 4),
            "suggested_routes":       self.suggested_routes,
            "greeting_detected":      self.greeting_detected,
            "greeting_strength":      self.greeting_strength,
            "recent_greeting":        self.recent_greeting,
            "greeting_suppressed":    self.greeting_suppressed,
            "greeting_cooldown_active": self.greeting_cooldown_active,
            "response_strategy":      rs,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Classifier
# ─────────────────────────────────────────────────────────────────────────────

class TokenBucketClassifier:
    """
    Classifies every token from user input into predefined buckets.

    Design rules
    ------------
    * Deterministic — no LLM, no embeddings, no semantic guessing
    * Every token gets a bucket.  Unknown tokens → "UNKNOWN" bucket (weight 0)
    * Unknown tokens are logged, counted, and returned in the packet for UI display
    * Multi-word phrases (bigrams) are checked before single tokens so that
      "not working" beats "not" + "working" individually
    """

    # Contractions we normalise before lookup
    _CONTRACTIONS: dict[str, str] = {
        "i'm":    "i am",
        "i've":   "i have",
        "i'll":   "i will",
        "i'd":    "i would",
        "can't":  "cannot",
        "won't":  "will not",
        "isn't":  "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "didn't": "did not",
        "don't":  "do not",
        "doesn't":"does not",
        "that's": "that is",
        "it's":   "it is",
        "he's":   "he is",
        "she's":  "she is",
        "they're":"they are",
        "we're":  "we are",
        "you're": "you are",
        "would've":"would have",
        "could've":"could have",
        "should've":"should have",
        "let's":  "let us",
    }

    def __init__(self, buckets: dict[str, dict] | None = None):
        self._buckets = buckets if buckets is not None else TOKEN_BUCKETS
        # Precompute sorted bigram keys (longest first) for greedy matching
        self._bigrams = sorted(
            [k for k in self._buckets if " " in k],
            key=len, reverse=True,
        )

    # ── Public ───────────────────────────────────────────────────────────────

    def classify(self, text: str) -> InputAnalysisPacket:
        """
        Classify every token in *text* and return a fully populated
        InputAnalysisPacket.  Never raises — unknown tokens are bucketed as
        UNKNOWN with weight 0.
        """
        normalized_text = self._normalize_text(text)
        raw_tokens = self._tokenize(normalized_text)

        matches: list[TokenMatch] = []
        unknown_tokens: list[str] = []
        i = 0

        while i < len(raw_tokens):
            tok = raw_tokens[i]

            # Try bigram first (greedy)
            bigram_matched = False
            if i + 1 < len(raw_tokens):
                bigram = f"{tok} {raw_tokens[i + 1]}"
                if bigram in self._buckets:
                    entry = self._buckets[bigram]
                    matches.append(TokenMatch(
                        token=bigram,
                        normalized=bigram,
                        bucket=entry["bucket"],
                        weight=float(entry["weight"]),
                        position=i,
                    ))
                    i += 2
                    bigram_matched = True

            if bigram_matched:
                continue

            # Single token lookup
            if tok in self._buckets:
                entry = self._buckets[tok]
                matches.append(TokenMatch(
                    token=tok,
                    normalized=tok,
                    bucket=entry["bucket"],
                    weight=float(entry["weight"]),
                    position=i,
                ))
            else:
                # Unknown — never silently discard
                unknown_tokens.append(tok)
                logger.debug("TokenBucketClassifier: UNKNOWN token %r", tok)
                matches.append(TokenMatch(
                    token=tok,
                    normalized=tok,
                    bucket="UNKNOWN",
                    weight=0.0,
                    position=i,
                ))

            i += 1

        bucket_scores = self._score_buckets(matches)
        route_scores  = self._score_routes(bucket_scores)
        suggested     = sorted(
            [{"route": r, "score": s} for r, s in route_scores.items() if s > 0],
            key=lambda x: -x["score"],
        )
        total = len(matches)
        confidence = 1.0 - (len(unknown_tokens) / total) if total else 1.0

        packet = InputAnalysisPacket(
            original_text=text,
            tokens=matches,
            bucket_scores=bucket_scores,
            route_scores=route_scores,
            unknown_tokens=unknown_tokens,
            unknown_count=len(unknown_tokens),
            confidence=round(confidence, 4),
            suggested_routes=suggested,
        )

        if unknown_tokens:
            logger.info(
                "TokenBucketClassifier: %d unknown token(s) in input %r: %s",
                len(unknown_tokens), text[:60], unknown_tokens,
            )

        return packet

    # ── Private ──────────────────────────────────────────────────────────────

    def _normalize_text(self, text: str) -> str:
        """Lowercase, expand contractions, strip punctuation."""
        t = text.lower().strip()
        for contraction, expanded in self._CONTRACTIONS.items():
            t = re.sub(r'\b' + re.escape(contraction) + r'\b', expanded, t)
        # Strip punctuation except apostrophes (already expanded) and hyphens
        t = re.sub(r"[^\w\s'-]", " ", t)
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    def _tokenize(self, text: str) -> list[str]:
        """Split into individual word tokens."""
        return [t for t in text.split() if t]

    def _score_buckets(self, matches: list[TokenMatch]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for m in matches:
            if m.bucket == "UNKNOWN":
                continue
            scores[m.bucket] = scores.get(m.bucket, 0.0) + m.weight
        return dict(sorted(scores.items(), key=lambda x: -x[1]))

    def _score_routes(self, bucket_scores: dict[str, float]) -> dict[str, float]:
        routes: dict[str, float] = {}
        for bucket, score in bucket_scores.items():
            route = BUCKET_ROUTE_MAP.get(bucket, "UNKNOWN")
            routes[route] = routes.get(route, 0.0) + score
        return dict(sorted(routes.items(), key=lambda x: -x[1]))
