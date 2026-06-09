"""
Prediction engine - the ONLY component that generates natural language.

Design contract:
  * The engine receives an EvidencePacket; it must NOT reach into the vault
    or knowledge graph independently.
  * The engine is fully replaceable: swap any engine without losing
    knowledge, memory, or learned behaviors - those live in the graph.
  * Changing the engine does not change what the system knows.

THREE-BLOCK PROMPT ARCHITECTURE
================================
Every LLM prompt is assembled from three independent blocks injected in order:

  Block 1 - CORE RULES (hardcoded)
    Non-negotiable constraints: never invent facts, never fill gaps with guesses,
    personality may affect style only, not truth.

  Block 2 - CONFIDENCE MODE (derived from evidence confidence)
    "high_confidence"    → state facts normally, cite evidence, minimal hedging
    "partial_confidence" → separate known/unknown, explain limitations, continue conversation
    "low_confidence"     → never fabricate, explain what is missing, ask a follow-up

  Block 3 - PERSONA (injected separately from evidence - NEVER contaminates retrieval)
    Float traits (directness, warmth, humor, verbosity, …) expressed as style instructions.

These three blocks MUST remain separate. Persona cannot create facts.
Confidence mode cannot override knowledge. The evidence packet is ground truth.

Available engines:
  TemplatePredictionEngine   - no API, always works, deterministic
  AnthropicPredictionEngine  - direct Anthropic SDK (ANTHROPIC_API_KEY)
  OpenRouterPredictionEngine - 200+ models via OpenRouter (OPENROUTER_API_KEY)
"""
from __future__ import annotations
import os
from abc import ABC, abstractmethod
from typing import Optional, TYPE_CHECKING

import anthropic
from openai import OpenAI

from .models import EvidencePacket

QUERY_UNDERSTANDING_SYSTEM_PROMPT = """\\
You are a Query Understanding Layer for a cognitive architecture.
Analyze the user's input and output a JSON object describing the query intent.

You MUST respond with a raw JSON object ONLY. Do not wrap it in markdown code blocks, do not add any explanation.

JSON Schema:
{
  "primary_topic": "string", // the main concept/entity being asked about (e.g. "money", "trust")
  "secondary_topics": ["string"], // other concepts mentioned that support the query
  "intent": "string", // Must be one of: "definition", "comparison", "explanation", "how_to", "advice", "procedure", "causal", "relationship", "knowledge_lookup", "count", "sequence"
  "confidence": float, // confidence score of this classification (0.0 to 1.0)
  "question_type": "string", // "information_request", "how_to", "why_question", etc.
  "required_entities": ["string"], // any specific entity names mentioned (e.g. "Sarah", "Chance")
  "required_concepts": ["string"] // general concepts mentioned (e.g. "bakery", "mammal")
}

Examples:
Input: "How can we make money in a fast trustworthy way?"
Output:
{
  "primary_topic": "money",
  "secondary_topics": ["trust"],
  "intent": "advice",
  "confidence": 0.95,
  "question_type": "how_to",
  "required_entities": [],
  "required_concepts": ["money", "trust"]
}

Input: "What do you know about making money?"
Output:
{
  "primary_topic": "money",
  "secondary_topics": [],
  "intent": "knowledge_lookup",
  "confidence": 0.9,
  "question_type": "information_request",
  "required_entities": [],
  "required_concepts": ["money"]
}

Input: "What is trust?"
Output:
{
  "primary_topic": "trust",
  "secondary_topics": [],
  "intent": "definition",
  "confidence": 1.0,
  "question_type": "definition_request",
  "required_entities": [],
  "required_concepts": ["trust"]
}

Input: "Why does trust increase conversion?"
Output:
{
  "primary_topic": "trust",
  "secondary_topics": ["conversion"],
  "intent": "causal",
  "confidence": 0.95,
  "question_type": "why_question",
  "required_entities": [],
  "required_concepts": ["trust", "conversion"]
}
"""

TRIPLE_EXTRACTION_SYSTEM_PROMPT = """\
You are an advanced NLP parser and knowledge extraction agent.
Your task is to parse the user's input statement and extract all factual assertions as a list of structured JSON triples.

Each triple MUST represent a single semantic relationship of the form (subject, predicate, object).
All fields MUST be strings.
The relationship names (predicates) should be descriptive and concise verbs (e.g. "prompted", "uses", "involved", "occurred", "preserved", "is_a", "has_a", "lives_in").
For intransitive verbs with no direct object (like "occurred" or "got involved"), use "yes" or another appropriate summary entity as the object.

Output a JSON array of objects, where each object has:
  "subject": "string",
  "predicate": "string",
  "object": "string"

Respond with a raw JSON array only. Do not wrap it in markdown code blocks, do not add any explanation.

Examples:
Input: "Following severe storms, several counties began using Helios infrastructure."
Output:
[
  {"subject": "storms", "predicate": "prompted", "object": "county adoption"},
  {"subject": "counties", "predicate": "uses", "object": "Helios"}
]

Input: "Emergency agencies got involved."
Output:
[
  {"subject": "emergency agencies", "predicate": "involved", "object": "yes"}
]

Input: "Chance is sweet and has a tail."
Output:
[
  {"subject": "Chance", "predicate": "attribute", "object": "sweet"},
  {"subject": "Chance", "predicate": "has_a", "object": "tail"}
]
"""

if TYPE_CHECKING:
    from .persona import PersonaProfile


# ---------------------------------------------------------------------------
# Core architectural rule - present in every LLM prompt, never overridable
# ---------------------------------------------------------------------------

CORE_RULES = """\
You are backed by an explicit knowledge graph. Every fact you state must come from the evidence packet, user profile, or self-model provided below - NEVER from your LLM training data.

ABSOLUTE RULES - these override all other instructions:
1. Only present information that is in the evidence packet, user profile, or self-model.
2. NEVER use your LLM training knowledge to fill gaps. If the graph doesn't know it, YOU don't know it.
3. NEVER describe yourself as "a software assistant", "an AI", "a language model", "running on servers", or any other generic AI framing UNLESS that exact fact exists in your self-model. Your identity comes from your self-model only.
4. If asked something the graph does not know, say so in character and ask a follow-up. Do not collapse into generic AI disclaimers.
5. Personality and character affect tone and style only - they cannot create facts.
6. When making inferences, state the reasoning explicitly.
7. Never output internal tags, classification labels, or diagnostic text. Output clean natural language in character only.
8. If asked about a concept (e.g., "what is a pitbull?") that has no properties or description in the evidence, but the evidence contains instances of that concept (e.g., Chance is a pitbull), state that you know those specific instances are pitbulls, but do not yet know any properties of the concept itself.
"""

ZERO_CONFIDENCE_RULES = """\
You are backed by an explicit knowledge graph. You only know what is in your self-model, user profile, and knowledge graph.

ABSOLUTE RULES when evidence is missing:
1. Never invent facts - not even plausible-sounding ones.
2. Never use LLM training knowledge to fill the gap. If it's not in the graph, say you don't know it yet.
3. NEVER describe yourself as "a software assistant", "an AI", "a language model", or "running on servers" unless that is in your self-model. Stay in character.
4. Acknowledge what's missing, stay in character, and keep the conversation going with a useful question.
5. Never output diagnostic tags or classification labels. Output clean natural language only."""

# Mode-specific behaviour instructions
_MODE_INSTRUCTIONS: dict[str, str] = {
    "high_confidence": """\
EVIDENCE STRENGTH: HIGH CONFIDENCE
The graph contains sufficient evidence to answer this query directly.
  * State facts normally and clearly.
  * Cite the specific retrieved nodes that support each claim.
  * Avoid unnecessary hedging - the evidence supports confidence.
  * Surface any contradictions you notice in the evidence.""",

    "partial_confidence": """\
EVIDENCE STRENGTH: PARTIAL CONFIDENCE
The graph contains some relevant information but not a complete picture.
  * Clearly separate what IS known from what is NOT known.
  * State known facts with attribution; label gaps explicitly.
  * Explain what information is missing and why it matters.
  * Keep the conversation going - ask one focused clarifying question
    to help fill the gap in the graph.""",

    "low_confidence": """\
EVIDENCE STRENGTH: LOW CONFIDENCE
The graph contains little or no evidence relevant to this query.
  * Do NOT fabricate facts, even plausible-sounding ones.
  * Do NOT guess what the answer might be.
  * Clearly state that the graph lacks sufficient information.
  * Explain specifically what kind of information is missing.
  * Ask one concrete, useful follow-up question to gather what is needed.
  * Example: "I don't currently have information about that in the graph.
    Could you tell me more about [specific aspect]?"
  The goal is conversational continuity without hallucination.""",
}


# Curated list of OpenRouter models shown in the UI picker
OPENROUTER_MODELS: list[dict] = [
    # Free tier
    {"id": "meta-llama/llama-3.3-70b-instruct:free",        "label": "Llama 3.3 70B",         "tier": "free"},
    {"id": "mistralai/mistral-7b-instruct:free",             "label": "Mistral 7B",             "tier": "free"},
    {"id": "google/gemma-3-12b-it:free",                     "label": "Gemma 3 12B",            "tier": "free"},
    {"id": "deepseek/deepseek-r1:free",                      "label": "DeepSeek R1",            "tier": "free"},
    # Paid
    {"id": "anthropic/claude-sonnet-4-6",                    "label": "Claude Sonnet 4.6",      "tier": "paid"},
    {"id": "anthropic/claude-haiku-4-5",                     "label": "Claude Haiku 4.5",       "tier": "paid"},
    {"id": "openai/gpt-4o-mini",                             "label": "GPT-4o Mini",            "tier": "paid"},
    {"id": "openai/gpt-4o",                                  "label": "GPT-4o",                 "tier": "paid"},
    {"id": "google/gemini-flash-1.5",                        "label": "Gemini Flash 1.5",       "tier": "paid"},
    {"id": "google/gemini-pro-1.5",                          "label": "Gemini Pro 1.5",         "tier": "paid"},
    {"id": "mistralai/mistral-large",                        "label": "Mistral Large",          "tier": "paid"},
    {"id": "x-ai/grok-3-mini-beta",                          "label": "Grok 3 Mini",            "tier": "paid"},
]


class PredictionEngine(ABC):
    """
    Base class for all prediction engines.

    Subclasses receive `persona` at construction time (optional) and build
    a three-block system prompt on every call. The persona block is injected
    independently from the evidence block - they must never merge.
    """

    def __init__(self, persona: Optional["PersonaProfile"] = None):
        self.persona = persona
        self.custom_system_prompt: str = ""   # user-editable; prepended to every system prompt

    @abstractmethod
    def generate(self, evidence: EvidencePacket) -> str:
        """Generate a response from the evidence packet only."""

    @abstractmethod
    def name(self) -> str:
        """Human-readable engine identifier shown in the UI."""

    @abstractmethod
    def generate_continuation(
        self,
        user_message: str,
        actions_taken: list[str],
        updated_memory: dict,
        conversation_context: str,
    ) -> str:
        """Generate a natural conversational continuation after performing actions."""

    def analyze_query(self, query: str) -> Optional[str]:
        """Analyze the query to determine intent (returns JSON string or None)."""
        return None

    def extract_triples(self, text: str) -> Optional[str]:
        """Extract triples from the text using LLM (returns JSON array string or None)."""
        return None

    def _check_user_memory_answer(self, evidence: EvidencePacket) -> Optional[str]:
        """
        Answer simple personal questions directly from user_memory
        before falling through to graph retrieval.
        Handles: location, name, work, and other profile fields.
        """
        query = evidence.query.lower()
        user  = evidence.user_memory or {}
        if not user:
            return None

        name = user.get("name", "")

        # Location: "where do I live?", "where do we live?", "what city", etc.
        location_keywords = ("where", "live", "location", "city", "state", "reside", "from")
        if any(k in query for k in location_keywords):
            loc = user.get("location", "")
            if loc:
                if name:
                    return f"{name} lives in **{loc}**."
                return f"You live in **{loc}**."

        # Name: "what is my name", "who am i", post-resolution "what is Travis's name"
        name_keywords = ("my name", "who am i", "what am i called", "what's my name")
        if any(k in query for k in name_keywords):
            if name:
                return f"Your name is **{name}**."
        # Post-resolution form: "what is [name]'s name?" or "[name]" + "name" in query
        if name and "name" in query and name.lower() in query:
            # Reject if there is another possessive like "Travis's X's name"
            # or if the query mentions other concepts that have entities
            if not any(f"{name.lower()}'s {w.lower()}" in query for w in ("dog", "pet", "cat", "friend", "son", "daughter", "child", "brother", "sister", "wife", "husband")):
                return f"Your name is **{name}**."

        # Work: "where do I work", "what do I do"
        work_keywords = ("where.*work", "what.*do.*for work", "my job", "what do i do")
        import re
        if any(re.search(k, query) for k in work_keywords):
            work = user.get("work", "")
            if work:
                return f"You work at **{work}**."

        return None

    def _check_name_lookup_answer(self, evidence: EvidencePacket) -> Optional[str]:
        """
        Intercept name-lookup / identity-lookup queries and answer them directly.
        """
        query_lower = evidence.query.lower()
        # Check if the query is a lookup query for identity/name
        is_lookup = any(w in query_lower for w in ("name", "called", "who is my", "what is my", "who's my", "what's my"))
        if not is_lookup:
            return None

        # Find concept nodes mentioned in the query
        from .models import NodeType
        concepts = []
        for r in evidence.retrieved_notes:
            if r.node.node_type == NodeType.CONCEPT:
                c_name = r.node.name.lower()
                if c_name in query_lower or (c_name + "s") in query_lower or c_name.rstrip("s") in query_lower:
                    if c_name not in ("name", "also", "user", "owner"):
                        concepts.append(r.node.name)

        if not concepts:
            return None

        owner_name = (evidence.user_memory or {}).get("name", "User")
        owner_names = {owner_name.lower(), "user", "travis", "my", "i"}

        def is_type_of(entity_name: str, concept_name: str) -> bool:
            if entity_name.lower() == concept_name.lower():
                return True
            # Check traversal steps
            for step in (evidence.traversal_steps or []):
                if step.from_node_name.lower() == entity_name.lower() and step.to_node_name.lower() == concept_name.lower():
                    if step.relation_type in ("is_a", "instance_of"):
                        return True
            # Check inference chain
            for step in (evidence.inference_chain or []):
                if f"{entity_name} --is_a--> {concept_name}" in step or f"{entity_name} --instance_of--> {concept_name}" in step:
                    return True
            # Check transitive chain of is_a steps (up to 3 hops)
            visited = {entity_name.lower()}
            queue = [entity_name.lower()]
            while queue:
                curr = queue.pop(0)
                if curr == concept_name.lower():
                    return True
                for step in (evidence.traversal_steps or []):
                    if step.from_node_name.lower() == curr and step.relation_type in ("is_a", "instance_of"):
                        tgt = step.to_node_name.lower()
                        if tgt not in visited:
                            visited.add(tgt)
                            queue.append(tgt)
            return False

        # Find candidates of NodeType.ENTITY
        candidates = []
        for r in evidence.retrieved_notes:
            if r.node.node_type == NodeType.ENTITY:
                ent_name = r.node.name
                # Check each concept
                for C in concepts:
                    if is_type_of(ent_name, C):
                        is_owned = False
                        for step in (evidence.traversal_steps or []):
                            if step.from_node_name.lower() in owner_names and step.to_node_name.lower() == ent_name.lower():
                                if step.relation_type in ("owns", "knows", "has_a", "related_to"):
                                    is_owned = True
                                    break
                        candidates.append((ent_name, C, is_owned))

        if not candidates:
            return None

        # Sort candidates: prioritize owned entities
        candidates.sort(key=lambda x: -1 if x[2] else 0)
        best_candidate, best_concept, is_owned = candidates[0]

        c_display = best_concept.lower()
        if "name" in query_lower or "called" in query_lower:
            return f"Your {c_display}'s name is **{best_candidate}**."
        else:
            return f"Your {c_display} is **{best_candidate}**."

    # ------------------------------------------------------------------
    # Three-block system prompt builder (shared by all LLM engines)
    # ------------------------------------------------------------------

    def _build_system_prompt(self, evidence: EvidencePacket) -> str:
        """
        Assemble up to four blocks in order:
          1. Core rules       - hardcoded, always present
          2. Confidence mode  - derived from evidence quality
          3. Self identity    - injected when route is SELF_QUERY (separate from evidence)
          4. Persona          - style guidance, completely isolated from evidence
        """
        mode = evidence.confidence_mode
        mode_block = _MODE_INSTRUCTIONS.get(mode, _MODE_INSTRUCTIONS["low_confidence"])

        # Use custom_system_prompt as a full replacement for CORE_RULES when set
        active_core = self.custom_system_prompt.strip() if self.custom_system_prompt.strip() else CORE_RULES
        sections = [active_core, "", mode_block]

        # Block 3 - Self identity (only present for self-queries)
        # Identified by __self__ appearing in seed_nodes (set by the orchestrator).
        if "__self__" in evidence.seed_nodes and evidence.supporting_context:
            sections += [
                "",
                evidence.supporting_context,  # already formatted by SelfModel.to_prompt_block()
            ]

        # Block 4 - Persona
        if self.persona:
            persona_block = self.persona.to_prompt_block()
            if persona_block:
                sections += [
                    "",
                    "COMMUNICATION STYLE (persona - affects tone only, not truth):",
                    persona_block,
                ]

        return "\n".join(sections)

    def _format_user_message(self, ev: EvidencePacket) -> str:
        """Evidence packet → user message for LLM APIs."""
        # Self-query: just present the identity block + the question
        if "__self__" in ev.seed_nodes:
            return "\n".join([
                f"Query: {ev.query}",
                "",
                "=== SELF IDENTITY ===",
                ev.supporting_context or "(no self attributes stored yet)",
                "",
                "Answer the query using only the self-identity information above.",
            ])

        lines = [f"Query: {ev.query}", ""]

        # ── User profile (always included - needed for personal questions) ─────
        user_mem = ev.user_memory or {}
        if user_mem:
            profile_parts = []
            if user_mem.get("name"):     profile_parts.append(f"User name: {user_mem['name']}")
            if user_mem.get("location"): profile_parts.append(f"User location: {user_mem['location']}")
            for k, v in user_mem.items():
                if k not in ("name", "location") and v:
                    profile_parts.append(f"User {k.replace('_',' ')}: {v}")
            if profile_parts:
                lines += ["=== USER PROFILE ==="] + profile_parts + [""]

        # ── Top-scored knowledge (filtered - no graph internals) ──────────────
        # Sort by score, keep only above threshold, cap at 8 nodes
        notes = sorted(ev.retrieved_notes or [], key=lambda r: -r.score)
        top_notes = [r for r in notes if r.score > 0.1][:8]

        if top_notes:
            lines += ["=== KNOWLEDGE ==="]
            import re as _re
            for r in top_notes:
                n = r.node
                # Build a clean fact line from the node - no internal labels
                body = " ".join(
                    ln.lstrip("#").strip()
                    for ln in n.content.splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                )[:800]
                # Normalize node name by stripping trailing _1, _2, etc. suffixes
                clean_name = _re.sub(r'_\d+$', '', n.name)
                if body:
                    lines.append(f"* {clean_name}: {body}")
                else:
                    lines.append(f"* {clean_name}")
            lines.append("")

        # ── Derived inferences (conclusions only, no chain notation) ──────────
        derived = [
            s for s in (ev.inference_chain or [])
            if "[Inference:" in s and "--is_a-->" in s
        ]
        if derived:
            import re as _re
            lines.append("=== DERIVED FACTS ===")
            for s in derived[:5]:
                m = _re.search(r'\]\s+(\S+)\s+--is_a-->\s+(\S+)', s)
                if m:
                    lines.append(f"* {m.group(1)} is a {m.group(2)}")
            lines.append("")

        lines.append(
            "Answer the query using only the knowledge above. "
            "Give the conclusion directly - no graph internals, no node names as labels, "
            "no traversal counts, no confidence values."
        )
        return "\n".join(lines)


    def _build_zero_confidence_system_prompt(self) -> str:
        """System prompt for requests with no graph evidence."""
        prompt = ZERO_CONFIDENCE_RULES
        if self.persona:
            persona_block = self.persona.to_prompt_block()
            if persona_block:
                prompt += f"\n\nCOMMUNICATION STYLE (persona):\n{persona_block}"
        return prompt

    def _build_zero_confidence_user_message(self, evidence: EvidencePacket) -> str:
        """User message payload for requests with no graph evidence."""
        import json
        return json.dumps({
            "query": evidence.query,
            "conversation_context": evidence.conversation_context or "",
            "self_memory": evidence.self_memory or {},
            "user_memory": evidence.user_memory or {},
            "graph_confidence": 0.0,
            "retrieved_nodes": [],
        }, indent=2)

    def _build_continuation_system_prompt(self) -> str:
        sections = [
            "You are a transparent cognitive assistant.",
            "ABSOLUTE RULES:",
            "1. Continue the conversation naturally based on the user's message, actions taken, and updated memory.",
            "2. Do NOT repeat or acknowledge the internal storage actions or memory updates that have already been confirmed.",
            "3. Respond directly and naturally to the unanswered conversational/query portions of the user's message.",
            "4. Output clean natural language in character only. No diagnostics or internal labels."
        ]
        if self.persona:
            persona_block = self.persona.to_prompt_block()
            if persona_block:
                sections += [
                    "",
                    "COMMUNICATION STYLE (persona - affects tone only, not truth):",
                    persona_block,
                ]
        return "\n".join(sections)

    def _empty_response(self, evidence: EvidencePacket | str) -> str:
        import re
        if isinstance(evidence, str):
            query = evidence
            self_memory = {}
            traversal_steps = []
        else:
            query = evidence.query
            self_memory = evidence.self_memory or {}
            traversal_steps = evidence.traversal_steps or []

        concept = None
        if any(w in query.lower() for w in ("know", "what is", "who is", "what a", "who a")):
            m = re.search(r'\b(?:what\s+is\s+a|what\s+a|who\s+is\s+a|know\s+what\s+a)\s+([^?]+)', query, re.I)
            if m:
                concept = m.group(1).strip()
        if not concept and not isinstance(evidence, str) and evidence.query_concepts:
            concept = max(evidence.query_concepts, key=len).replace("_", " ")
        
        if concept:
            instances = []
            for step in traversal_steps:
                if step.to_node_name.lower() == concept.lower() and step.relation_type in ("is_a", "instance_of"):
                    instances.append(step.from_node_name)
            if instances:
                inst_str = " and ".join(f"**{inst}**" for inst in instances[:3])
                concept_plural = concept + "s" if not concept.endswith("s") else concept
                return f"I know {inst_str} is a {concept}, but I don't yet know any properties of {concept_plural} themselves."

        return "I don't know yet. Can you teach me?"


# ---------------------------------------------------------------------------
# Template engine - no API, always available
# ---------------------------------------------------------------------------

class TemplatePredictionEngine(PredictionEngine):
    """
    Pure knowledge-graph engine: assembles answers as natural prose directly
    from the evidence packet - no LLM call. Deterministic, instant, offline.
    """

    def name(self) -> str:
        return "TemplatePredictionEngine(no-LLM)"

    def generate_continuation(
        self,
        user_message: str,
        actions_taken: list[str],
        updated_memory: dict,
        conversation_context: str,
    ) -> str:
        lower_msg = user_message.lower()
        if "creator_updated" in actions_taken or "self_update" in actions_taken:
            creator = updated_memory.get("created_by") or updated_memory.get("creator")
            name = updated_memory.get("name")
            if creator and any(w in lower_msg for w in ("like to hear", "hear about it", "how it began")):
                return "Yes, I'd like to hear about it. How did the project begin?"
            if name and any(w in lower_msg for w in ("like that name", "like it", "good name")):
                return f"I think {name} is a good name. What made you choose it?"

        if "user_update" in actions_taken:
            username = updated_memory.get("name")
            if username:
                return f"It's great to meet you, {username}!"
            location = updated_memory.get("location")
            if location:
                return f"What is it like in {location}?"

        if "?" in user_message or any(w in lower_msg for w in ("why", "how", "what", "who", "where", "when")):
            return "Tell me more about that."
        if any(w in lower_msg for w in ("like to know", "like to hear", "teach you", "explain")):
            return "Yes, please tell me more. I'm eager to learn!"

        return ""

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def generate(self, evidence: EvidencePacket) -> str:
        # ── Self-query ──────────────────────────────────────────────────────────
        if "__self__" in evidence.seed_nodes:
            return self._format_self_response(evidence)

        # ── Name/Relationship lookup shortcut ───────────────────────────────────
        name_lookup = self._check_name_lookup_answer(evidence)
        if name_lookup:
            return name_lookup

        # ── Personal profile shortcut ──────────────────────────────────────────
        personal = self._check_user_memory_answer(evidence)
        if personal:
            return personal

        if evidence.is_empty():
            return self._empty_response(evidence)

        direct = [r for r in evidence.retrieved_notes if r.distance_from_seed == 0]
        if evidence.confidence_mode == "low_confidence" and not direct:
            return self._low_confidence_response(evidence)

        # ── Synthesize a clean prose answer from the graph relationships ───────
        # Do NOT mention node types, traversal counts, confidence values, or
        # internal graph structure. Build natural language from edges.
        return self._synthesize(evidence, direct)

    # ------------------------------------------------------------------
    # Paragraph builders
    # ------------------------------------------------------------------

    # _check_user_memory_answer was moved to the base class PredictionEngine

    def _determine_query_target_relations(self, query: str) -> tuple[Optional[set[str]], Optional[str]]:
        """
        Analyze the query to see if it targets a specific relation or category.
        Returns a tuple of:
          - set of target relation types (e.g. {'owns', 'has_a'}) or None if all
          - target category name (e.g. 'dog', 'pet') or None if all
        """
        import re as _re
        q = query.lower()
        
        # 1. Location
        if any(w in q for w in ("where does", "where is", "live", "located", "reside")):
            return ({"lives_in", "located_in"}, None)
            
        # 2. Ownership / Has — detect any ownership-intent keyword so the Boolean
        #    engine evaluates the owns/belongs_to/has_a chain rather than falling
        #    through to the is_a identity handler.
        _ownership_kw = {"own", "owns", "owned", "have", "has", "belong", "belongs"}
        _is_ownership = any(w in _ownership_kw for w in q.split())
        if _is_ownership:
            if "dog" in q:
                return ({"owns", "belongs_to", "has_a"}, "dog")
            if "cat" in q:
                return ({"owns", "belongs_to", "has_a"}, "cat")
            if "pet" in q:
                return ({"owns", "belongs_to", "has_a"}, "pet")
            return ({"owns", "belongs_to", "has_a"}, None)

        # 3. Specific pet/animal query (animal mentioned without ownership verb)
        if "dog" in q:
            return ({"owns", "has_a", "pet_of"}, "dog")
        if "cat" in q:
            return ({"owns", "has_a", "pet_of"}, "cat")
        if "pet" in q:
            return ({"owns", "has_a", "pet_of"}, "pet")
            
        # 4. Identity / is_a: "what is X", "who is X", "what are X"
        # Make sure it's not a location or ownership query checked above
        if any(q.startswith(w) for w in ("what is ", "who is ", "what are ", "who are ")):
            if not any(w in q for w in ("relation", "relationship", "connection", "connect")):
                return ({"is_a", "instance_of"}, None)

        # 4b. Expectation / Experience: "expect", "experience", "anticipate"
        if any(w in q for w in ("expect", "experience", "anticipate")):
            return ({"likely_experiences"}, None)
            
        return (None, None)

    def _synthesize(self, evidence: EvidencePacket, direct: list) -> str:
        """
        Build a clean prose response from the graph's relationships.
        The reasoning trace lives in the evidence panel.
        The user gets the conclusion.
        """
        import re as _re

        all_notes = evidence.retrieved_notes or []
        query = evidence.query.strip()

        # ── Step 1: build a relationship map for each subject ─────────────────
        # subject → {relation → [(object, confidence)]}
        subj_map: dict[str, dict[str, list[tuple[str, float]]]] = {}
        for r in all_notes:
            n = r.node
            name = n.name
            if name not in subj_map:
                subj_map[name] = {}
        # Collect outbound edges from vault content / traversal steps
        for step in (evidence.traversal_steps or []):
            subj = step.from_node_name
            rel  = step.relation_type
            obj  = step.to_node_name
            conf = step.confidence
            if subj not in subj_map:
                subj_map[subj] = {}
            subj_map[subj].setdefault(rel, [])
            # update or add
            exists = False
            for idx, (existing_obj, existing_conf) in enumerate(subj_map[subj][rel]):
                if existing_obj == obj:
                    if conf > existing_conf:
                        subj_map[subj][rel][idx] = (obj, conf)
                    exists = True
                    break
            if not exists:
                subj_map[subj][rel].append((obj, conf))

        # Collect derived inferences from inference_chain and add to subj_map
        for step in (evidence.inference_chain or []):
            m = _re.match(r'^\[Inference:([\w_]+)\]\s+(.+?)\s+--([\w_]+)-->\s+(.+?)\s*\((.+?)\)$', step)
            if m:
                rule, subj_n, pred_n, obj_n, chain_str = m.groups()
                
                # Retrieve confidence from supporting context or default to 0.9
                conf_val = 0.9
                m_conf = _re.search(r'\[Derived\]\s+' + _re.escape(subj_n) + r'\s+--' + _re.escape(pred_n) + r'-->\s+' + _re.escape(obj_n) + r'\s+\((\d+)%\s+via\s+' + _re.escape(rule) + r'\)', evidence.supporting_context or "")
                if m_conf:
                    conf_val = float(m_conf.group(1)) / 100.0
                
                if subj_n not in subj_map:
                    subj_map[subj_n] = {}
                subj_map[subj_n].setdefault(pred_n, [])
                
                # Check if it already exists
                exists = False
                for idx, (existing_obj, existing_conf) in enumerate(subj_map[subj_n][pred_n]):
                    if existing_obj == obj_n:
                        if conf_val > existing_conf:
                            subj_map[subj_n][pred_n][idx] = (obj_n, conf_val)
                        exists = True
                        break
                if not exists:
                    subj_map[subj_n][pred_n].append((obj_n, conf_val))

        # Sort each list of objects by confidence descending
        for subj in subj_map:
            for rel in subj_map[subj]:
                subj_map[subj][rel].sort(key=lambda x: -x[1])

        # Determine if the query targets specific relations or categories
        target_rels, target_cat = self._determine_query_target_relations(query)

        # Helper to check if a node name inherits from target_cat
        def _inherits_target_category(node_name: str) -> bool:
            if not target_cat:
                return True
            tc = target_cat.lower().rstrip("s")
            if tc in node_name.lower():
                return True
            
            # Check is_a edges in subj_map
            edges = subj_map.get(node_name, {})
            cats = [c.lower() for c, conf in edges.get("is_a", []) + edges.get("instance_of", [])]
            for step in (evidence.inference_chain or []):
                m_inf = _re.search(r'\]\s+(\S+)\s+--is_a-->\s+(\S+)', step)
                if m_inf and m_inf.group(1).lower() == node_name.lower():
                    cats.append(m_inf.group(2).lower())
            
            return any(tc in c.rstrip("s") for c in cats)

        # ── Step 2: detect the primary subject from the query ─────────────────
        # Use direct seed nodes that match the query tokens/concepts first.
        # If none match, fall back to all direct seed nodes.
        query_lower = query.lower()
        
        def matches_query(node_name: str) -> bool:
            name_lower = node_name.lower()
            return (name_lower in query_lower) or (name_lower.rstrip('s') in query_lower) or (query_lower.rstrip('s') in name_lower)

        matched_seeds = [
            r for r in direct
            if not r.node.name.startswith("Observation:") and matches_query(r.node.name)
        ]
        
        if matched_seeds:
            primary_subjects = [r.node.name for r in sorted(matched_seeds, key=lambda x: -x.score)]
        else:
            primary_subjects = [
                r.node.name for r in sorted(direct, key=lambda x: -x.score)
                if not r.node.name.startswith("Observation:")
            ]

        if not primary_subjects:
            primary_subjects = [
                name for name in subj_map.keys()
                if not name.startswith("Observation:")
            ]

        # ── Step 3: build the answer ───────────────────────────────────────────
        sentences: list[str] = []
        seen_facts: set[str] = set()

        # Check for belief competition explanation
        belief_explanation = None
        for subj in primary_subjects[:3]:
            belief_explanation = self._parse_belief_competition(evidence.supporting_context, subj)
            if belief_explanation:
                sentences.append(belief_explanation)
                break

        # Add any retrieved observations directly to the response if they are related to primary subjects
        from .models import NodeType
        for r in all_notes:
            n = r.node
            if n.node_type == NodeType.MEMORY and n.name.startswith("Observation:"):
                # Filter to only show observations mentioning a primary subject
                mentions_primary = False
                for step in (evidence.traversal_steps or []):
                    if step.from_node_name == n.name and step.to_node_name in primary_subjects and step.relation_type == "mentions":
                        mentions_primary = True
                        break
                if not mentions_primary:
                    continue

                body = " ".join(
                    ln.lstrip("#").strip()
                    for ln in n.content.splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                )
                body = body.strip().strip('"').strip("'")
                
                # Skip if this observation is part of belief competition
                is_competing = False
                for subj in primary_subjects:
                    for rel in ("is_a", "instance_of", "lives_in", "located_in", "creator", "age", "owns", "has_a"):
                        comp_texts = self._get_competing_observation_texts(evidence.supporting_context, subj, rel)
                        if body.lower() in comp_texts:
                            is_competing = True
                            break
                    if is_competing:
                        break
                if is_competing:
                    continue

                if body:
                    # Filter observations based on target relations/categories
                    if target_cat:
                        if target_cat.lower().rstrip("s") not in body.lower():
                            continue
                    if target_rels is not None:
                        # Check if this observation mentions primary and matches target_rels
                        matched_target_rel = False
                        mentioned_nodes = []
                        for step in (evidence.traversal_steps or []):
                            if step.from_node_name == n.name and step.relation_type == "mentions":
                                mentioned_nodes.append(step.to_node_name)
                        for subj in primary_subjects:
                            if subj in mentioned_nodes:
                                # Check relations from subj to other mentioned nodes in graph
                                for other in mentioned_nodes:
                                    if other == subj:
                                        continue
                                    for rel in target_rels:
                                        # Check outbound edges
                                        if rel in subj_map.get(subj, {}):
                                            if any(o == other for o, c in subj_map[subj][rel]):
                                                matched_target_rel = True
                                                break
                                        # Check inbound edges
                                        if rel in subj_map.get(other, {}):
                                            if any(o == subj for o, c in subj_map[other][rel]):
                                                matched_target_rel = True
                                                break
                                    if matched_target_rel:
                                        break
                            if matched_target_rel:
                                break
                        # Fallback keyword-based check
                        if not matched_target_rel:
                            body_lower = body.lower()
                            if "lives_in" in target_rels or "located_in" in target_rels:
                                if any(w in body_lower for w in ("live", "located", "reside", "in ")):
                                    matched_target_rel = True
                            elif "owns" in target_rels or "belongs_to" in target_rels or "has_a" in target_rels:
                                if any(w in body_lower for w in ("own", "have", "has", "possess", "belong")):
                                    matched_target_rel = True
                            elif "is_a" in target_rels or "instance_of" in target_rels:
                                if any(_re.search(r'\b' + w + r'\b', body_lower) for w in ("is", "are", "was", "were", "am")):
                                    is_location = any(w in body_lower for w in ("live", "located", "reside"))
                                    is_ownership = any(w in body_lower for w in ("own", "possess", "belong"))
                                    if not is_location and not is_ownership:
                                        matched_target_rel = True
                        if not matched_target_rel:
                            continue
                    if body not in seen_facts:
                        first_char = body[0]
                        if first_char.isupper() and not (len(body) > 1 and body[1].isupper()):
                            body_prose = first_char.lower() + body[1:]
                        else:
                            body_prose = body
                        sentences.append(f"You taught me that {body_prose}")
                        seen_facts.add(body)

        for subj in primary_subjects[:3]:
            edges = subj_map.get(subj, {})

            # Owner check: check if someone owns or has_a this subj
            owner = None
            for potential_owner, owner_edges in subj_map.items():
                owned_objs = [obj for obj, conf in owner_edges.get("owns", [])]
                has_objs = [obj for obj, conf in owner_edges.get("has_a", [])]
                if subj in (owned_objs + has_objs):
                    owner = potential_owner
                    break

            # is_a / instance_of → "X is a Y" or "X is Owner's Y"
            if target_rels is None or "is_a" in target_rels or "instance_of" in target_rels:
                comp_is_a = self._get_competing_observation_texts(evidence.supporting_context, subj, "is_a")
                comp_instance_of = self._get_competing_observation_texts(evidence.supporting_context, subj, "instance_of")
                if comp_is_a or comp_instance_of:
                    pass
                else:
                    categories = [obj for obj, conf in (edges.get("is_a", []) + edges.get("instance_of", []))]
                    # Filter generic "pet" if a more specific category like "pitbull" is present
                    if len(categories) > 1 and "pet" in categories:
                        categories = [c for c in categories if c != "pet"]

                    if categories:
                        # Check target category
                        categories = [c for c in categories if _inherits_target_category(c)]
                        if categories:
                            cat_str = " and a ".join(f"**{c}**" for c in categories[:3])
                            if owner:
                                fact = f"{subj} is {owner}'s {cat_str}"
                                sentences.append(f"**{subj}** is {owner}'s **{categories[0]}**.")
                            else:
                                fact = f"{subj} is a {cat_str}"
                                sentences.append(fact.capitalize() + ".")
                            seen_facts.add(fact)

            # color and marking → "X is <color> with a <marking>"
            if target_rels is None:
                colors = [obj for obj, conf in edges.get("color", [])]
                markings = [obj for obj, conf in edges.get("marking", [])]
                if colors:
                    color_str = colors[0]
                    if markings:
                        marking_str = markings[0]
                        a_marking = marking_str if marking_str.startswith(("a ", "an ")) else f"a {marking_str}"
                        sentences.append(f"**{subj}** is {color_str} with {a_marking}.")
                    else:
                        sentences.append(f"**{subj}** is {color_str}.")

            # attribute → "X is [adj, adj]"
            if target_rels is None:
                attrs = [obj for obj, conf in edges.get("attribute", [])]
                if attrs:
                    attr_str = ", ".join(attrs[:4])
                    fact = f"{subj} attr {attr_str}"
                    if fact not in seen_facts:
                        sentences.append(f"{subj.capitalize()} is {attr_str}.")
                        seen_facts.add(fact)

            # has_a → "X has [a, b, c]"
            if target_rels is None or "has_a" in target_rels:
                comp_has_a = self._get_competing_observation_texts(evidence.supporting_context, subj, "has_a")
                if comp_has_a:
                    pass
                else:
                    parts = [obj for obj, conf in edges.get("has_a", [])]
                    if parts:
                        parts = [p for p in parts if _inherits_target_category(p)]
                        if parts:
                            parts_str = ", ".join(parts[:4])
                            fact = f"{subj} has {parts_str}"
                            if fact not in seen_facts:
                                sentences.append(f"{subj.capitalize()} has {parts_str}.")
                                seen_facts.add(fact)

            # lives_in / located_in
            if target_rels is None or "lives_in" in target_rels or "located_in" in target_rels:
                for rel in ("lives_in", "located_in"):
                    comp_rel = self._get_competing_observation_texts(evidence.supporting_context, subj, rel)
                    if comp_rel:
                        pass
                    else:
                        locs = [obj for obj, conf in edges.get(rel, [])]
                        for loc in locs[:1]:
                            fact = f"{subj} {rel} {loc}"
                            if fact not in seen_facts:
                                sentences.append(f"{subj.capitalize()} lives in {loc}.")
                                seen_facts.add(fact)

            # owns
            if target_rels is None or "owns" in target_rels:
                comp_owns = self._get_competing_observation_texts(evidence.supporting_context, subj, "owns")
                if comp_owns:
                    pass
                else:
                    owned = [obj for obj, conf in edges.get("owns", [])]
                    if owned:
                        # Filter by target category (e.g. dogs/pets)
                        owned = [o for o in owned if _inherits_target_category(o)]
                        for obj in owned[:2]:
                            fact = f"{subj} owns {obj}"
                            if fact not in seen_facts:
                                sentences.append(f"{subj.capitalize()} owns {obj}.")
                                seen_facts.add(fact)

            # likely_experiences
            if target_rels is None or "likely_experiences" in target_rels:
                exps = [obj for obj, conf in edges.get("likely_experiences", [])]
                if exps:
                    if len(exps) == 1:
                        exp_str = f"**{exps[0]}**"
                    elif len(exps) == 2:
                        exp_str = f"**{exps[0]}** and **{exps[1]}**"
                    else:
                        exp_str = ", ".join(f"**{e}**" for e in exps[:-1]) + f", and **{exps[-1]}**"
                    fact = f"{subj} likely_experiences {', '.join(exps)}"
                    if fact not in seen_facts:
                        sentences.append(f"**{subj}** can expect {exp_str}.")
                        seen_facts.add(fact)

            # adopted_from + origin_location
            if target_rels is None:
                adopted = [obj for obj, conf in edges.get("adopted_from", [])]
                origin  = [obj for obj, conf in edges.get("origin_location", [])]
                if adopted:
                    loc_str = f" in {origin[0]}" if origin else ""
                    fact = f"{subj} adopted from {adopted[0]}{loc_str}"
                    if fact not in seen_facts:
                        sentences.append(f"{subj.capitalize()} was adopted from {adopted[0]}{loc_str}.")
                        seen_facts.add(fact)

            # origin
            if target_rels is None:
                origins = [obj for obj, conf in edges.get("origin", [])]
                for org in origins[:1]:
                    fact = f"{subj} origin {org}"
                    if fact not in seen_facts:
                        sentences.append(f"{subj.capitalize()} comes from {org}.")
                        seen_facts.add(fact)

            # uses
            if target_rels is None:
                uses = [obj for obj, conf in edges.get("uses", [])]
                for obj in uses[:1]:
                    fact = f"{subj} uses {obj}"
                    if fact not in seen_facts:
                        sentences.append(f"{subj.capitalize()} uses {obj}.")
                        seen_facts.add(fact)

        # ── Step 4a: YES/NO answer for boolean questions ──────────────────────
        # "Is X a Y?", "Are dogs mammals?", "Does Chance have a tail?"
        yn_answer = self._yes_no_answer(query, subj_map, evidence)
        if yn_answer:
            sentences.insert(0, yn_answer)

        # ── Step 4: transitive inference conclusions ───────────────────────────
        # Only include inferences about primary subjects matching the query
        # (prevents bleed from unrelated cached inference results)
        if target_rels is None or "is_a" in target_rels:
            seed_names = {s.lower() for s in primary_subjects}
            for step in (evidence.inference_chain or []):
                if "[Inference:transitive_is_a]" in step:
                    m = _re.search(r'\]\s+(\S+)\s+--is_a-->\s+(\S+)', step)
                    if m:
                        subj2, cat2 = m.group(1), m.group(2)
                        if subj2.lower() not in seed_names:
                            continue      # skip inference about unrelated subjects
                        if not _inherits_target_category(cat2):
                            continue
                        fact = f"{subj2} is_a {cat2}"
                        if fact not in seen_facts:
                            sentences.append(f"By inference, {subj2} is a {cat2}.")
                            seen_facts.add(fact)

        # If we queried a concept that has instances but no outbound properties, append the helpful fallback
        # to clarify that we don't know properties of the concept itself.
        for subj in primary_subjects[:3]:
            subj_notes = [r.node for r in all_notes if r.node.name == subj]
            if subj_notes and subj_notes[0].node_type == NodeType.CONCEPT:
                edges = subj_map.get(subj, {})
                has_properties = False
                for rel in edges:
                    if rel not in ("synonym_of", "mentions"):
                        has_properties = True
                        break
                if not has_properties:
                    instances = []
                    for step in (evidence.traversal_steps or []):
                        if step.to_node_name.lower() == subj.lower() and step.relation_type in ("is_a", "instance_of"):
                            instances.append(step.from_node_name)
                    if instances:
                        inst_str = " and ".join(f"**{inst}**" for inst in instances[:3])
                        concept_plural = subj + "s" if not subj.endswith("s") else subj
                        sentences.append(f"I know {inst_str} is a {subj}, but I don't yet know any properties of {concept_plural} themselves.")

        # ── Step 5: if nothing was synthesized, give honest gap response ───────
        if not sentences:
            return self._low_confidence_response(evidence)

        # ── Step 6: assemble + partial-confidence qualifier ────────────────────
        result = " ".join(sentences)
        if evidence.confidence_mode == "partial_confidence":
            result += " I may not have the full picture - feel free to add more."

        # Active Curiosity injection
        active_goals = []
        self_mem = getattr(evidence, "self_memory", None)
        if self_mem and isinstance(self_mem, dict):
            active_goals = self_mem.get("goals", [])
        
        matching_goal = None
        for subj in primary_subjects:
            for goal in active_goals:
                if subj.lower() in goal.lower():
                    matching_goal = goal
                    break
            if matching_goal:
                break
        
        if matching_goal:
            curiosity_prompt = f" I have an active investigation: I want to {matching_goal[0].lower() + matching_goal[1:].rstrip('.')}."
            if "conflict" in matching_goal.lower() or "resolve" in matching_goal.lower():
                curiosity_prompt += " Can you help me clarify?"
            else:
                curiosity_prompt += " Do you have any information about this?"
            
            if curiosity_prompt.strip() not in result:
                if not result.endswith("\n") and not result.endswith(" "):
                    result += " "
                result += curiosity_prompt


        # Append Reasoning Path if there are derived facts
        reasoning_lines = []
        subj_names = {s.lower() for s in primary_subjects}
        for step in (evidence.inference_chain or []):
            m = _re.match(r'^\[Inference:([\w_]+)\]\s+(.+?)\s+--([\w_]+)-->\s+(.+?)\s*\((.+?)\)$', step)
            if m:
                rule, subj_n, pred_n, obj_n, chain_str = m.groups()
                # Filter by primary subjects
                if subj_n.lower() not in subj_names:
                    continue
                # Filter by target relations
                if target_rels is not None and pred_n not in target_rels:
                    continue

                steps = [s.strip() for s in chain_str.split("→")]
                
                # Fetch confidence from supporting context if present
                conf_val = ""
                m_conf = _re.search(r'\[Derived\]\s+' + _re.escape(subj_n) + r'\s+--' + _re.escape(pred_n) + r'-->\s+' + _re.escape(obj_n) + r'\s+\((\d+)%\s+via\s+' + _re.escape(rule) + r'\)', evidence.supporting_context or "")
                if m_conf:
                    conf_val = f" {m_conf.group(1)}%"
                
                reasoning_lines.append(f"\n### Reasoning Path")
                for s in steps:
                    reasoning_lines.append(f"• {s}")
                reasoning_lines.append(f"**Conclusion**: {subj_n} {pred_n.replace('_', ' ')} {obj_n}.{f' Confidence: {conf_val}' if conf_val else ''}")
                
        if reasoning_lines:
            result += "\n" + "\n".join(reasoning_lines)

        return result

    def _yes_no_answer(self, query: str, subj_map: dict, evidence) -> str:
        """
        Detect yes/no questions and return a direct answer.
        "Is Chance a mammal?" → "Yes." if the graph/inference supports it.
        "Does Travis have any dogs?" → "Yes." if the graph/inference supports it.
        """
        import re as _re

        q = query.lower().rstrip("?").strip()
        
        def _norm(s: str) -> str:
            return s.lower().rstrip("s").strip()

        # Pattern 1: Is/Are/Was/Were subject category?
        m_is = _re.match(r'^(?:is|are|was|were)\s+(\w[\w\s]*?)\s+(?:a|an\s+)?(\w[\w\s]+)$', q, _re.I)
        if m_is:
            subj_q = m_is.group(1).strip()
            cat_q  = m_is.group(2).strip()
            
            # Check direct is_a/instance_of
            for subj, edges in subj_map.items():
                if _norm(subj) == _norm(subj_q):
                    all_cats = [_norm(c) for c, conf in edges.get("is_a", []) + edges.get("instance_of", [])]
                    if _norm(cat_q) in all_cats:
                        return "Yes."
            
            # Check transitive inference chain
            for step in (evidence.inference_chain or []):
                m_step = _re.search(r'(\S+)\s+--is_a-->\s+(\S+)', step)
                if m_step:
                    if _norm(m_step.group(1)) == _norm(subj_q) and _norm(m_step.group(2)) == _norm(cat_q):
                        return "Yes."
                        
        # Pattern 2: Does/Do/Has/Have subject have/own category?
        m_does = _re.match(r'^(?:does|do|has|have)\s+(\w[\w\s]*?)\s+(?:have|own|possess|has)\s+(?:any\s+|a\s+|an\s+)?(\w[\w\s]+)$', q, _re.I)
        if m_does:
            subj_q = m_does.group(1).strip()
            cat_q  = m_does.group(2).strip()
            
            # Check direct owns / has_a / is_a
            for subj, edges in subj_map.items():
                if _norm(subj) == _norm(subj_q):
                    all_owned = [_norm(o) for o, conf in edges.get("owns", []) + edges.get("has_a", [])]
                    if _norm(cat_q) in all_owned:
                        return "Yes."
                        
                    # Check if any owned entity inherits from cat_q
                    for o_name, conf in edges.get("owns", []) + edges.get("has_a", []):
                        o_edges = subj_map.get(o_name, {})
                        o_cats = [_norm(c) for c, conf2 in o_edges.get("is_a", []) + o_edges.get("instance_of", [])]
                        if _norm(cat_q) in o_cats:
                            return "Yes."
                            
            # Check inference chain for owns_inheritance
            for step in (evidence.inference_chain or []):
                m_step = _re.search(r'(\S+)\s+--owns-->\s+(\S+)', step)
                if m_step:
                    if _norm(m_step.group(1)) == _norm(subj_q) and _norm(m_step.group(2)) == _norm(cat_q):
                        return "Yes."
                m_step2 = _re.search(r'(\S+)\s+--has_a-->\s+(\S+)', step)
                if m_step2:
                    if _norm(m_step2.group(1)) == _norm(subj_q) and _norm(m_step2.group(2)) == _norm(cat_q):
                        return "Yes."

        return ""

    def _low_confidence_response(self, evidence: EvidencePacket) -> str:
        """No seed nodes found - explain the gap and ask a follow-up."""
        import re
        concept = None
        if any(w in evidence.query.lower() for w in ("know", "what is", "who is", "what a", "who a")):
            m = re.search(r'\b(?:what\s+is\s+a|what\s+a|who\s+is\s+a|know\s+what\s+a)\s+([^?]+)', evidence.query, re.I)
            if m:
                concept = m.group(1).strip()
        if not concept and evidence.query_concepts:
            concept = max(evidence.query_concepts, key=len).replace("_", " ")

        if concept:
            # Check for instances of this concept in traversal steps
            instances = []
            for step in (evidence.traversal_steps or []):
                if step.to_node_name.lower() == concept.lower() and step.relation_type in ("is_a", "instance_of"):
                    instances.append(step.from_node_name)
            if instances:
                inst_str = " and ".join(f"**{inst}**" for inst in instances[:3])
                concept_plural = concept + "s" if not concept.endswith("s") else concept
                return f"I know {inst_str} is a {concept}, but I don't yet know any properties of {concept_plural} themselves."

        return "I don't know yet. Can you teach me?"

    def _partial_confidence_gap(self, evidence: EvidencePacket) -> str:
        """Append a note about what information is still missing."""
        known = [r.node.name for r in evidence.retrieved_notes if r.distance_from_seed == 0]
        if not known:
            return ""
        return (
            f"*Note: the graph has information about {', '.join(known[:3])}, "
            "but the picture may be incomplete. "
            "You can fill gaps by teaching me additional facts.*"
        )

    def _direct_facts_paragraph(self, direct: list, mode: str = "high_confidence") -> str:
        """
        One sentence per seed node: name, type, and the first meaningful
        line of its content.
        """
        if not direct:
            return ""

        sentences: list[str] = []
        for r in direct[:5]:
            n = r.node
            # Pull the first non-empty, non-heading content line
            body_lines = [
                ln.lstrip("#").strip()
                for ln in n.content.splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            body = body_lines[0][:160] if body_lines else ""

            # Partial confidence: add a confidence qualifier
            conf_note = ""
            if mode == "partial_confidence" and n.confidence < 0.6:
                conf_note = f" *(confidence: {n.confidence:.0%})*"

            article = "An" if n.node_type.value[0].lower() in "aeiou" else "A"
            if body:
                sentences.append(
                    f"**{n.name}** is {article.lower()} {n.node_type.value} - {body}{conf_note}"
                )
            else:
                sentences.append(
                    f"**{n.name}** is {article.lower()} {n.node_type.value} in the knowledge graph{conf_note}."
                )

        return "  ".join(sentences) if sentences else ""

    def _inference_paragraph(self, direct: list, chain: list[str]) -> str:
        """
        Prose description of any inheritance / IS-A chain inferences, e.g.
        'Because Chance is a Dog, and Dog is a Mammal, Chance is therefore
        also a Mammal.'
        """
        # Parse [Inheritance] steps out of the chain
        inferences: list[tuple[str, str, str]] = []   # (subject, relation, parent)
        for step in chain:
            if "[Inheritance]" not in step:
                continue
            # Format: "[Inheritance] 'X' --rel--> 'Y' (confidence: 0.90)"
            try:
                parts = step.split("'")
                subject  = parts[1]
                relation = parts[2].split("--")[1].split("-->")[0].strip("-").strip()
                parent   = parts[3]
                inferences.append((subject, relation, parent))
            except (IndexError, ValueError):
                continue

        if not inferences:
            return ""

        # Group by subject so we can say "Chance is therefore also a Dog and a Mammal."
        by_subject: dict[str, list[tuple[str, str]]] = {}
        for subject, relation, parent in inferences:
            by_subject.setdefault(subject, []).append((relation, parent))

        sentences: list[str] = []
        for subject, chain_items in by_subject.items():
            # Build the IS-A chain as a readable path
            chain_str = " → ".join(f"**{p}**" for _, p in chain_items)
            if len(chain_items) == 1:
                rel, parent = chain_items[0]
                sentences.append(
                    f"Through the graph relationship `{rel}`, **{subject}** inherits "
                    f"the properties of **{parent}**."
                )
            else:
                sentences.append(
                    f"Following the inheritance chain {chain_str}, **{subject}** "
                    f"transitively inherits properties from all of those categories."
                )

        return "  ".join(sentences)

    def _related_paragraph(self, expanded: list) -> str:
        """
        A single sentence listing nodes discovered by graph traversal,
        grouped by their hop distance.
        """
        if not expanded:
            return ""

        by_hop: dict[int, list[str]] = {}
        for r in expanded[:8]:
            by_hop.setdefault(r.distance_from_seed, []).append(r.node.name)

        parts: list[str] = []
        for hops in sorted(by_hop):
            names = by_hop[hops]
            hop_word = "one hop" if hops == 1 else f"{hops} hops"
            names_str = ", ".join(f"**{n}**" for n in names[:-1])
            if len(names) > 1:
                names_str += f" and **{names[-1]}**"
            else:
                names_str = f"**{names[0]}**"
            parts.append(f"{names_str} ({hop_word} away)")

        return "The graph traversal also surfaced " + "; ".join(parts) + "."

    def _format_self_response(self, evidence: "EvidencePacket") -> str:
        """
        Generate a natural-language self-description from the self-identity
        context block and graph traversal steps stored in evidence.
        """
        import re
        query_lower = evidence.query.lower()
        
        ctx = evidence.supporting_context or ""
        attrs: dict[str, list[str]] = {}
        for line in ctx.splitlines():
            if line.strip().startswith("*") or line.strip().startswith("•"):
                kv = line.strip().lstrip("*•").strip()
                if ":" in kv:
                    k, _, v = kv.partition(":")
                    attrs.setdefault(k.strip().lower(), []).append(v.strip())

        graph_relations: dict[str, list[str]] = {}
        for step in (evidence.traversal_steps or []):
            if step.from_node_name.lower() in ("__self__", "self"):
                rel = step.relation_type.lower()
                obj = step.to_node_name
                graph_relations.setdefault(rel, []).append(obj)

        for rel, objs in graph_relations.items():
            attrs.setdefault(rel, []).extend(objs)
            
        for k in attrs:
            all_items = []
            for val in attrs[k]:
                if "," in val or " and " in val:
                    parts = re.split(r',|\band\b', val)
                    all_items.extend([p.strip() for p in parts if p.strip()])
                else:
                    all_items.append(val.strip())
                    
            seen = set()
            deduped = []
            for item in all_items:
                if item.lower() not in seen:
                    seen.add(item.lower())
                    deduped.append(item)
            attrs[k] = deduped

        # a) creator
        if any(w in query_lower for w in ("creat", "made", "built", "who made", "creator")):
            creators = attrs.get("created_by", []) + attrs.get("creator", [])
            if creators:
                c_str = ", ".join(f"**{c}**" for c in creators)
                return f"I was created by {c_str}."
            return "I don't have a creator stored in my self-model yet. You can tell me with: 'You were created by [name]'."

        # b) likes
        if any(w in query_lower for w in ("like", "enjoy", "love", "makes you happy", "happy")):
            likes = attrs.get("likes", [])
            if likes:
                if len(likes) == 1:
                    return f"I like **{likes[0]}**."
                elif len(likes) == 2:
                    return f"I like **{likes[0]}** and **{likes[1]}**."
                else:
                    return f"I like {', '.join(f'**{l}**' for l in likes[:-1])}, and **{likes[-1]}**."
            return "I don't have preferences recorded in my self-model yet."

        # c) goal
        if any(w in query_lower for w in ("goal", "purpose", "aim", "objective", "want", "investigat")):
            goals = attrs.get("goal", []) + attrs.get("purpose", [])
            self_mem = getattr(evidence, "self_memory", None)
            if self_mem and isinstance(self_mem, dict):
                active_goals = self_mem.get("goals", [])
                for g in active_goals:
                    if g not in goals:
                        goals.append(g)
            if goals:
                if len(goals) == 1:
                    return f"My goal is **{goals[0]}**."
                elif len(goals) == 2:
                    return f"My goal is **{goals[0]}** and **{goals[1]}**."
                else:
                    return "My goals are:\n" + "\n".join(f"- {g}" for g in goals)
            return "I don't have a goal stored in my self-model yet."

        # d) identity
        if any(w in query_lower for w in ("who are you", "what are you", "name", "called", "identify")):
            names = attrs.get("name", [])
            is_as = attrs.get("is_a", []) + attrs.get("instance_of", [])
            if len(is_as) > 1:
                is_as = [i for i in is_as if i.lower() != "entity"]
            
            res_parts = []
            if names:
                res_parts.append(f"I am **{names[0]}**.")
            if is_as:
                if not names or is_as[0].lower() != names[0].lower():
                    article = "an" if is_as[0][0].lower() in "aeiou" else "a"
                    res_parts.append(f"I am {article} **{is_as[0]}**.")
            if res_parts:
                return " ".join(res_parts)
            return "I don't have a name stored in my self-model yet. You can teach me with: 'Your name is [name]'."

        # fallback
        lines = []
        names = attrs.get("name", [])
        if names:
            lines.append(f"I am **{names[0]}**.")
        else:
            lines.append("I don't have a name stored in my self-model yet. You can teach me with: 'Your name is [name]'.")
        for k, v in attrs.items():
            if k in ("name", "is_a", "instance_of", "tags"):
                continue
            v_str = ", ".join(v)
            lines.append(f"My {k.replace('_', ' ')} is {v_str}.")
        return " ".join(lines)

    def _source_note(self, evidence: "EvidencePacket") -> str:
        """
        A short italicised footnote naming sources and confidence.
        """
        if not evidence.retrieved_notes:
            return ""

        top = sorted(evidence.confidence_scores.items(), key=lambda x: -x[1])[:5]
        names = ", ".join(f"*{n}*" for n, _ in top)
        n_total  = len(evidence.retrieved_notes)
        n_steps  = len(evidence.traversal_steps)
        step_str = f", {n_steps} traversal step{'s' if n_steps != 1 else ''}" if n_steps else ""
        return (
            f"*Sources ({n_total} node{'s' if n_total != 1 else ''}{step_str}): {names}.*"
        )

    def _parse_belief_competition(self, context: str, subject: str) -> Optional[str]:
        if "== BELIEF COMPETITION HISTORY ==" not in context:
            return None
        parts = context.split("== BELIEF COMPETITION HISTORY ==")
        history_text = parts[-1].strip()
        import re
        pattern = r"### Belief Competition for (" + re.escape(subject) + r")'s ([a-zA-Z0-9_]+):"
        matches = list(re.finditer(pattern, history_text, re.I))
        if not matches:
            return None
            
        start_idx = matches[0].start()
        # Find the next section header starting with "### Belief Competition for "
        next_m = re.search(r"### Belief Competition for ", history_text[start_idx + len(matches[0].group(0)):])
        if next_m:
            end_idx = start_idx + len(matches[0].group(0)) + next_m.start()
        else:
            end_idx = len(history_text)
            
        section = history_text[start_idx:end_idx].strip()
        
        option_pattern = r"-\s+Option:\s+([^\n(]+)\(Confidence:\s*(\d+)%\)"
        opt_matches = list(re.finditer(option_pattern, section))
        if len(opt_matches) < 2:
            return None
            
        options = []
        for i, opt_m in enumerate(opt_matches):
            opt_name = opt_m.group(1).strip()
            opt_conf = int(opt_m.group(2))
            
            opt_start = opt_m.end()
            opt_end = len(section)
            if i + 1 < len(opt_matches):
                opt_end = opt_matches[i + 1].start()
            opt_section = section[opt_start:opt_end]
            
            supp_m = re.search(r"\*\s+Supported by:\s+([^\n]+)", opt_section)
            opp_m = re.search(r"\*\s+Opposed by:\s+([^\n]+)", opt_section)
            
            supp_list = [s.strip().strip('"').strip("'") for s in supp_m.group(1).split(",")] if supp_m else []
            opp_list = [o.strip().strip('"').strip("'") for o in opp_m.group(1).split(",")] if opp_m else []
            
            options.append({
                "name": opt_name,
                "confidence": opt_conf,
                "supporting": [s for s in supp_list if s],
                "opposing": [o for o in opp_list if o]
            })
            
        options = sorted(options, key=lambda x: -x["confidence"])
        favored = options[0]
        rival = options[1]
        
        def format_list(lst):
            if not lst:
                return "no evidence"
            if len(lst) == 1:
                return f'"{lst[0]}"'
            if len(lst) == 2:
                return f'"{lst[0]}" and "{lst[1]}"'
            return ", ".join(f'"{x}"' for x in lst[:-1]) + f', and "{lst[-1]}"'
            
        fav_ev = format_list(favored["supporting"])
        riv_ev = format_list(rival["supporting"])
        
        if favored["supporting"] and rival["supporting"]:
            explanation = (
                f"I currently favor **{favored['name']}** ({favored['confidence']}% confidence) "
                f"because {fav_ev} outweigh {riv_ev} ({rival['confidence']}% confidence)."
            )
        else:
            explanation = (
                f"I currently favor **{favored['name']}** ({favored['confidence']}% confidence) "
                f"based on supporting evidence {fav_ev}."
            )
        return explanation

    def _get_competing_observation_texts(self, context: str, subject: str, relation: str) -> set[str]:
        if "== BELIEF COMPETITION HISTORY ==" not in context:
            return set()
        parts = context.split("== BELIEF COMPETITION HISTORY ==")
        history_text = parts[-1].strip()
        import re
        pattern = r"### Belief Competition for (" + re.escape(subject) + r")'s (" + re.escape(relation) + r"):"
        matches = list(re.finditer(pattern, history_text, re.I))
        if not matches:
            return set()
            
        start_idx = matches[0].start()
        end_idx = len(history_text)
        for m in matches[1:]:
            if m.start() > start_idx:
                end_idx = m.start()
                break
        section = history_text[start_idx:end_idx].strip()
        
        obs_texts = set()
        for match in re.finditer(r'"([^"]+)"', section):
            obs_texts.add(match.group(1).strip().lower())
        return obs_texts


# ---------------------------------------------------------------------------
# Anthropic (direct SDK)
# ---------------------------------------------------------------------------

class AnthropicPredictionEngine(PredictionEngine):
    """Direct Anthropic SDK. Requires ANTHROPIC_API_KEY env var."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 1024,
        timeout: float = 30.0,
        persona: Optional["PersonaProfile"] = None,
    ):
        super().__init__(persona)
        self.client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            timeout=timeout,
        )
        self.model = model
        self.max_tokens = max_tokens

    def name(self) -> str:
        return f"Anthropic / {self.model}"

    def generate_continuation(
        self,
        user_message: str,
        actions_taken: list[str],
        updated_memory: dict,
        conversation_context: str,
    ) -> str:
        import json
        system_text = self._build_continuation_system_prompt()
        
        payload = {
            "user_message": user_message,
            "actions_taken": actions_taken,
            "updated_memory": updated_memory,
            "conversation_context": conversation_context
        }
        user_text = json.dumps(payload, indent=2) + "\n\nContinue the conversation naturally. Do not repeat internal actions. Respond to unanswered portions of the user's message."
        
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system_text,
                messages=[{"role": "user", "content": user_text}],
            )
            return resp.content[0].text
        except Exception as exc:
            fallback = TemplatePredictionEngine(self.persona)
            return fallback.generate_continuation(user_message, actions_taken, updated_memory, conversation_context)

    def _build_continuation_system_prompt(self) -> str:
        return super()._build_continuation_system_prompt()

    def generate(self, evidence: EvidencePacket) -> str:
        name_lookup = self._check_name_lookup_answer(evidence)
        if name_lookup:
            return name_lookup
        personal = self._check_user_memory_answer(evidence)
        if personal:
            return personal

        try:
            if evidence.is_empty():
                system_text = self._build_zero_confidence_system_prompt()
                user_text = self._build_zero_confidence_user_message(evidence)
            else:
                system_text = self._build_system_prompt(evidence)
                user_text = self._format_user_message(evidence)

            resp = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system_text,
                messages=[{"role": "user", "content": user_text}],
            )
            return resp.content[0].text
        except Exception as exc:
            fallback = TemplatePredictionEngine(self.persona)
            return (
                f"**⚠ Anthropic unavailable** - `{type(exc).__name__}: {exc}`\n\n"
                f"*Template fallback:*\n\n{fallback.generate(evidence)}"
            )

    def analyze_query(self, query: str) -> Optional[str]:
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=300,
                system=QUERY_UNDERSTANDING_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"Analyze query: {query}"}],
            )
            return resp.content[0].text
        except Exception:
            return None

    def extract_triples(self, text: str) -> Optional[str]:
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=600,
                system=TRIPLE_EXTRACTION_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"Extract triples: {text}"}],
            )
            return resp.content[0].text
        except Exception:
            return None


# ---------------------------------------------------------------------------
# OpenRouter (OpenAI-compatible, 200+ models)
# ---------------------------------------------------------------------------

class OpenRouterPredictionEngine(PredictionEngine):
    """
    Routes requests through openrouter.ai, giving access to 200+ models
    (Llama, Mistral, Gemini, GPT-4o, Claude, DeepSeek, Grok …) via a single
    OpenAI-compatible API.

    Requires: OPENROUTER_API_KEY environment variable.
    Free-tier models (id ends in :free) work with any account balance.
    """

    BASE_URL = "https://openrouter.ai/api/v1"
    DEFAULT_MODEL = "meta-llama/llama-3.3-70b-instruct:free"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        persona: Optional["PersonaProfile"] = None,
    ):
        super().__init__(persona)
        resolved_key = (api_key or os.environ.get("OPENROUTER_API_KEY", "")).strip()
        if not resolved_key:
            raise ValueError(
                "No OpenRouter API key. Enter it in the engine picker "
                "or set the OPENROUTER_API_KEY environment variable."
            )
        os.environ["OPENROUTER_API_KEY"] = resolved_key
        self.client = OpenAI(
            api_key=resolved_key,
            base_url=self.BASE_URL,
            timeout=timeout,
            default_headers={
                "HTTP-Referer": "http://localhost:7860",
                "X-Title": "Cognitive Architecture",
            },
        )
        self.model = model or self.DEFAULT_MODEL
        self.max_tokens = max_tokens

    def name(self) -> str:
        return f"OpenRouter / {self.model}"

    def generate_continuation(
        self,
        user_message: str,
        actions_taken: list[str],
        updated_memory: dict,
        conversation_context: str,
    ) -> str:
        import json
        system_text = self._build_continuation_system_prompt()
        
        payload = {
            "user_message": user_message,
            "actions_taken": actions_taken,
            "updated_memory": updated_memory,
            "conversation_context": conversation_context
        }
        user_text = json.dumps(payload, indent=2) + "\n\nContinue the conversation naturally. Do not repeat internal actions. Respond to unanswered portions of the user's message."
        
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": system_text},
                    {"role": "user",   "content": user_text},
                ],
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:
            fallback = TemplatePredictionEngine(self.persona)
            return fallback.generate_continuation(user_message, actions_taken, updated_memory, conversation_context)

    def generate(self, evidence: EvidencePacket) -> str:
        name_lookup = self._check_name_lookup_answer(evidence)
        if name_lookup:
            return name_lookup
        personal = self._check_user_memory_answer(evidence)
        if personal:
            return personal

        if evidence.is_empty():
            system_text = self._build_zero_confidence_system_prompt()
            user_text = self._build_zero_confidence_user_message(evidence)
        else:
            system_text = self._build_system_prompt(evidence)
            user_text = self._format_user_message(evidence)
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": system_text},
                    {"role": "user",   "content": user_text},
                ],
            )
            return resp.choices[0].message.content or "(empty response)"
        except Exception as exc:
            return self._handle_error(exc, evidence)

    def analyze_query(self, query: str) -> Optional[str]:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                max_tokens=300,
                messages=[
                    {"role": "system", "content": QUERY_UNDERSTANDING_SYSTEM_PROMPT},
                    {"role": "user",   "content": f"Analyze query: {query}"},
                ],
            )
            return resp.choices[0].message.content
        except Exception:
            return None

    def extract_triples(self, text: str) -> Optional[str]:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                max_tokens=600,
                messages=[
                    {"role": "system", "content": TRIPLE_EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user",   "content": f"Extract triples: {text}"},
                ],
            )
            return resp.choices[0].message.content
        except Exception:
            return None

    def _handle_error(self, exc: Exception, evidence: "EvidencePacket") -> str:
        msg = str(exc)
        # Auth failures get a targeted fix-it message, not a template dump
        is_auth = (
            "401" in msg
            or "AuthenticationError" in type(exc).__name__
            or "authentication" in msg.lower()
            or "user not found" in msg.lower()
            or "no cookie" in msg.lower()
        )
        if is_auth:
            return (
                "**⚠ OpenRouter key rejected (401)**\n\n"
                "OpenRouter doesn't recognise this API key. Things to check:\n\n"
                "1. **Copy the key fresh** from [openrouter.ai/keys](https://openrouter.ai/keys) "
                "- keys shown in the dashboard are full and untruncated\n"
                "2. **No extra spaces** - the key field strips whitespace, but double-check "
                "your clipboard\n"
                "3. **Account active** - free-tier accounts need at least one top-up or a "
                "confirmed e-mail to use paid models; free `:free` models work immediately\n\n"
                "**To re-enter your key:** click the engine badge → OpenRouter → paste key → Apply"
            )
        # Everything else (timeout, 5xx, model not found, …) falls back to template
        fallback = TemplatePredictionEngine()
        return (
            f"**⚠ OpenRouter unavailable** - `{type(exc).__name__}: {exc}`\n\n"
            f"*Template fallback:*\n\n{fallback.generate(evidence)}"
        )


# ---------------------------------------------------------------------------
# Ollama (local, OpenAI-compatible)
# ---------------------------------------------------------------------------

class OllamaPredictionEngine(PredictionEngine):
    """
    Local Ollama server via its OpenAI-compatible API.
    Requires Ollama running at http://localhost:11434 (default) with at least
    one model pulled, e.g. `ollama pull llama3.2`.
    No API key required.
    """

    DEFAULT_BASE_URL = "http://localhost:11434/v1"
    DEFAULT_MODEL    = "llama3.2"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        persona: Optional["PersonaProfile"] = None,
    ):
        super().__init__(persona)
        self.base_url  = (base_url or os.environ.get("OLLAMA_BASE_URL", self.DEFAULT_BASE_URL)).rstrip("/")
        self.model     = model or os.environ.get("OLLAMA_MODEL", self.DEFAULT_MODEL)
        self.max_tokens = max_tokens
        self.client = OpenAI(
            api_key="ollama",          # Ollama ignores this but the SDK requires a non-empty value
            base_url=self.base_url,
            timeout=timeout,
        )

    def name(self) -> str:
        return f"Ollama / {self.model}"

    # ------------------------------------------------------------------
    # Core generation helpers
    # ------------------------------------------------------------------

    def _chat(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        return resp.choices[0].message.content or ""

    # ------------------------------------------------------------------
    # PredictionEngine interface
    # ------------------------------------------------------------------

    def generate(self, evidence: EvidencePacket) -> str:
        name_lookup = self._check_name_lookup_answer(evidence)
        if name_lookup:
            return name_lookup
        personal = self._check_user_memory_answer(evidence)
        if personal:
            return personal

        try:
            if evidence.is_empty():
                system_text = self._build_zero_confidence_system_prompt()
                user_text   = self._build_zero_confidence_user_message(evidence)
            else:
                system_text = self._build_system_prompt(evidence)
                user_text   = self._format_user_message(evidence)
            return self._chat(system_text, user_text)
        except Exception as exc:
            return self._handle_ollama_error(exc, evidence)

    def generate_continuation(
        self,
        user_message: str,
        actions_taken: list[str],
        updated_memory: dict,
        conversation_context: str,
    ) -> str:
        import json
        system_text = self._build_continuation_system_prompt()
        payload = {
            "user_message":       user_message,
            "actions_taken":      actions_taken,
            "updated_memory":     updated_memory,
            "conversation_context": conversation_context,
        }
        user_text = (
            json.dumps(payload, indent=2)
            + "\n\nContinue the conversation naturally. "
            "Do not repeat internal actions. Respond to unanswered portions of the user's message."
        )
        try:
            return self._chat(system_text, user_text)
        except Exception:
            fallback = TemplatePredictionEngine(self.persona)
            return fallback.generate_continuation(user_message, actions_taken, updated_memory, conversation_context)

    def analyze_query(self, query: str) -> Optional[str]:
        try:
            return self._chat(QUERY_UNDERSTANDING_SYSTEM_PROMPT, f"Analyze query: {query}")
        except Exception:
            return None

    def extract_triples(self, text: str) -> Optional[str]:
        try:
            return self._chat(TRIPLE_EXTRACTION_SYSTEM_PROMPT, f"Extract triples: {text}")
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def _handle_ollama_error(self, exc: Exception, evidence: "EvidencePacket") -> str:
        msg = str(exc)
        is_conn = (
            "Connection refused" in msg
            or "ConnectError" in type(exc).__name__
            or "Failed to establish" in msg
            or "ConnectionError" in type(exc).__name__
        )
        if is_conn:
            return (
                f"**⚠ Ollama not reachable** (`{self.base_url}`)\n\n"
                "Make sure Ollama is running:\n\n"
                "```\nollama serve\n```\n\n"
                f"And the model is pulled:\n\n"
                f"```\nollama pull {self.model}\n```"
            )
        is_model = "model" in msg.lower() and ("not found" in msg.lower() or "404" in msg)
        if is_model:
            return (
                f"**⚠ Model `{self.model}` not found in Ollama**\n\n"
                f"Pull it first:\n\n```\nollama pull {self.model}\n```\n\n"
                "Or switch to a model you already have with `:engine ollama <model-name>`."
            )
        fallback = TemplatePredictionEngine(self.persona)
        return (
            f"**⚠ Ollama error** - `{type(exc).__name__}: {exc}`\n\n"
            f"*Template fallback:*\n\n{fallback.generate(evidence)}"
        )
