"""
Orchestrator - the top-level coordinator of the cognitive pipeline.

Processing flow for a query:
  User Input
    → PersonaEvolver       (detect interaction signals, tick)
    → SocialDetector       (route: SOCIAL - greetings, farewells, introductions)
    → IdentityResolver     (route: SELF_TEACH / SELF_QUERY)
    ┌─ SOCIAL branch    → SocialResponder (self_model + user_model + conversation_state)
    ├─ SELF_TEACH branch → SelfModel.set()        (isolated from graph)
    ├─ SELF_QUERY branch → SelfModel.query()      → PredictionEngine
    ├─ GRAPH_TEACH branch → LearningEngine
    └─ GRAPH_QUERY branch →
         RetrievalEngine → ContextExpander → EvidenceBuilder → PredictionEngine
    → ProcessingTrace  (full audit log returned to caller)

FOUR MEMORY DOMAINS (strictly separated):
  1. Knowledge graph    → facts about concepts (KnowledgeGraph / vault nodes)
  2. Self model         → who is the assistant? (vault/meta/self_model.json)
  3. User model         → who is the user? (vault/meta/user_model.json)
  4. Conversation state → what is happening right now? (in-memory, per session)
  + Persona             → communication style (vault/meta/persona.json)
"""
from __future__ import annotations
import time
from pathlib import Path

from .models import EvidencePacket, ProcessingTrace, QueryRoute, ConversationMode, QueryIntent, ExecutionTrace
from .vault_manager import VaultManager
from .knowledge_graph import KnowledgeGraph
from .retrieval_engine import RetrievalEngine
from .context_expander import ContextExpander
from .evidence_builder import EvidenceBuilder
from .prediction_engine import PredictionEngine, TemplatePredictionEngine
from .learning_engine import LearningEngine
from .consolidation import ConsolidationEngine
from .persona import PersonaEvolver
from .self_model import SelfModel, IdentityResolver
from .social_model import (
    SocialDetector, SocialResponder, UserModel,
    ConversationState, SocialDetectionResult, SocialType,
)
from .behavior_model import BehaviorModel
from .routing import classify_input, split_statements, determine_conversation_mode
from .preference_model import PreferenceModel
from .curiosity_engine import CuriosityEngine
from .inference_engine import InferenceEngine

import re as _re

# ── Greeting multi-intent helpers ─────────────────────────────────────────────

GREETING_COOLDOWN_TURNS: int = 5   # turns before a repeated greeting is treated normally

# Strips a leading greeting phrase so the substantive remainder can be re-routed.
_GREETING_STRIP_RE = _re.compile(
    r'^(?:hey|hi|hello|howdy|greetings|hiya|yo|sup)\b'
    r'(?:\s+(?:dude|man|there|friend|buddy|guys?|all|again|bro))?'
    r'\s*[,!.]?\s*',
    _re.I,
)

def _strip_greeting(text: str) -> str:
    """Remove a leading greeting phrase and return the substantive remainder."""
    return _GREETING_STRIP_RE.sub("", text, count=1).strip()

def _brief_greeting_ack(repeated: bool = False) -> str:
    """One-sentence greeting acknowledgment prepended to substantive response."""
    return "Hey again." if repeated else "Hey."

# ── Internal tag filter ───────────────────────────────────────────────────────

# Patterns that indicate LLM internal reasoning / safety checks bleeding into output
_INTERNAL_TAG_RE = _re.compile(
    r'(?:^|\n)'                                           # start of line
    r'(?:User\s+Safety|Intent|Handler|Response\s+source'
    r'|Safety\s+check|Input\s+classification|Route'
    r'|Confidence\s+mode|Evidence\s+mode'
    r'|Processing\s+note|Internal\s+note'
    r')[\s:]+\S[^\n]*',
    _re.I | _re.MULTILINE,
)

def _strip_internal_tags(text: str) -> str:
    """Remove any LLM-leaked internal diagnostic lines from a response."""
    cleaned = _INTERNAL_TAG_RE.sub('', text)
    # Collapse multiple blank lines left by removals
    cleaned = _re.sub(r'\n{3,}', '\n\n', cleaned)
    return cleaned.strip()


class Orchestrator:
    def __init__(
        self,
        vault_path: str,
        prediction_engine: PredictionEngine | None = None,
        retrieval_top_k: int = 8,
        expansion_depth: int = 3,
        expansion_max: int = 15,
        min_retrieval_score: float = 0.01,
        min_expansion_confidence: float = 0.35,
    ):
        self.vault_path = vault_path
        self.vault = VaultManager(vault_path)
        self.graph = KnowledgeGraph()
        self.retrieval_top_k = retrieval_top_k
        self.expansion_depth = expansion_depth
        self.expansion_max = expansion_max
        self.min_retrieval_score = min_retrieval_score
        self.min_expansion_confidence = min_expansion_confidence

        # Initialize intent and response caches
        self._intent_cache = {}
        self._response_cache = {}

        # ── Isolated meta stores (never enter the KnowledgeGraph) ──────────────
        meta = Path(vault_path) / "meta"

        # 1. Persona: float traits for communication style
        self.evolver = PersonaEvolver.load(meta / "persona.json")

        # 2. Self-model: the assistant's own identity attributes
        self.self_model = SelfModel(meta / "self_model.json")
        self.identity_resolver = IdentityResolver(self.self_model)

        # 3. User model: what the assistant knows about the user
        self.user_model = UserModel(meta / "user_model.json")

        # 3b. Behavior model: conduct rules
        self.behavior_model = BehaviorModel(meta / "behavior_model.json")

        # 3c. Preference model: assistant personal choices/preferences
        self.preference_model = PreferenceModel(meta / "preference_profile.json")

        # 3d. Curiosity engine: tracks unknown concepts and questions
        self.curiosity_engine = CuriosityEngine(meta / "unknown_concepts.json")

        # 3e. Goal engine: tracks active investigations and learning goals
        from .goal_engine import GoalEngine
        self.goal_engine = GoalEngine(meta / "goals.json")

        # 4. Conversation state: ephemeral per-session context (not persisted)
        self.conversation_state = ConversationState()

        # Protected state guard — confirmation layer for identity/name changes
        from .protected_state import ProtectedStateGuard
        self.state_guard = ProtectedStateGuard()
        self._pending_change = None   # PendingChange awaiting user confirmation

        # Social detection + response generation
        self.social_detector = SocialDetector()
        self.social_responder = SocialResponder(
            self.self_model, self.user_model, self.conversation_state
        )

        self.reload_graph()

        # Default to Template engine; pass current persona
        self.prediction_engine: PredictionEngine = (
            prediction_engine or TemplatePredictionEngine(self.evolver.profile)
        )

        self.retrieval_engine = RetrievalEngine(self.graph)
        self.expander = ContextExpander(self.graph)
        self.evidence_builder = EvidenceBuilder(self.graph)
        self.learning_engine = LearningEngine(self.graph, self.vault, self.prediction_engine)
        self._bootstrap_self_in_graph()
        self.consolidation_engine = ConsolidationEngine(self.graph, self.vault, self.goal_engine)
        self.inference_engine = InferenceEngine()

    # ── Graph management ──────────────────────────────────────────────────────

    def reload_graph(self):
        self._intent_cache = {}
        self._response_cache = {}
        nodes, edges = self.vault.load_all_nodes()
        self.graph.load(nodes, edges)
        if hasattr(self, "learning_engine") and self.learning_engine:
            self._bootstrap_self_in_graph()

    def _bootstrap_self_in_graph(self):
        from .models import NodeType
        self_nodes = self.graph.get_node_by_name("__self__")
        if not self_nodes:
            self_node = self.learning_engine._get_or_create_node(
                "__self__",
                NodeType.ENTITY,
                source="bootstrap",
                report={"nodes_created": []}
            )
            self_node.content = "# __self__\n\n"
            self.learning_engine._save_node(self_node)
            self.retrieval_engine.rebuild_index()

    def get_graph_stats(self) -> dict:
        return self.graph.stats()

    # ── Persona management ────────────────────────────────────────────────────

    @property
    def persona(self):
        return self.evolver.profile

    def get_persona_snapshot(self) -> dict:
        return self.evolver.profile.snapshot()

    def update_persona_trait(self, trait: str, value: float):
        allowed = {"directness", "curiosity", "humor", "skepticism", "verbosity", "warmth"}
        if trait not in allowed:
            raise ValueError(f"Unknown trait '{trait}'. Allowed: {allowed}")
        value = max(0.05, min(0.95, value))
        setattr(self.evolver.profile, trait, value)
        self.evolver.profile.modified_at = __import__('datetime').datetime.now().isoformat()
        self.evolver.save()
        self.prediction_engine.persona = self.evolver.profile
        self._intent_cache.clear()
        self._response_cache.clear()

    # ── Self-model management ─────────────────────────────────────────────────

    def get_self_snapshot(self) -> dict:
        return self.self_model.snapshot()

    def update_self_attribute(self, key: str, value: str):
        self.self_model.set(key, value, source="manual_override")
        self._intent_cache.clear()
        self._response_cache.clear()

    # ── User model management ─────────────────────────────────────────────────

    def get_user_snapshot(self) -> dict:
        return self.user_model.snapshot()

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def process(self, user_input: str) -> ProcessingTrace:
        """
        Run the full cognitive pipeline and return a complete ProcessingTrace.

        Routing priority (checked in order, first match wins):
          1. COMMAND         - direct utility triggers (e.g. /consolidate)
          2. BEHAVIOR_UPDATE - instructions about conduct (e.g. "always...", "never...")
          3. USER_UPDATE     - user profile updates (e.g. "my name is...")
          4. SOCIAL          - greetings, farewells, thanks, compliments
          5. SELF_TEACH      - assistant updates (e.g. "your name is...")
          6. SELF_QUERY      - assistant queries (e.g. "what is your name?")
          7. KNOWLEDGE       - factual world updates (e.g. "Dog is a mammal")
          8. GRAPH_QUERY     - queries about concepts / facts
        """
        t0   = time.perf_counter()
        text = user_input.strip()

        # ── Token Bucket Classification (preprocessing — runs before routing) ──
        from .token_classifier import TokenBucketClassifier as _TBC
        _input_analysis = _TBC().classify(text)
        _input_analysis.set_greeting_metadata(
            last_greeting_turn=self.conversation_state.last_greeting_turn,
            current_turn=self.conversation_state.turn_count,
            cooldown_turns=GREETING_COOLDOWN_TURNS,
        )

        # ── Protected-state confirmation interception ─────────────────────────
        # If a change is pending confirmation, check this input for confirm/reject
        # BEFORE any routing occurs.  This takes priority over all other handling.
        if self._pending_change is not None:
            from .protected_state import detect_confirmation
            verdict = detect_confirmation(text)
            if verdict == "confirm":
                pending = self._pending_change
                self._pending_change = None
                pending.apply()
                resp = self.state_guard.confirmation_applied_message(pending)
                _confirm_trace = ProcessingTrace(
                    query=text,
                    parsed_concepts=[],
                    seed_note_names=[],
                    expanded_note_names=[],
                    evidence_packet=self._empty_evidence(text),
                    response=resp,
                    processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
                    engine_name="ProtectedStateGuard",
                    query_route="state_change_confirmed",
                    persona_snapshot=self.get_persona_snapshot(),
                    input_analysis=_input_analysis,
                )
                self.conversation_state.history.append({"role": "assistant", "content": resp})
                return _confirm_trace
            elif verdict == "reject":
                pending = self._pending_change
                self._pending_change = None
                resp = self.state_guard.rejection_message(pending)
                _reject_trace = ProcessingTrace(
                    query=text,
                    parsed_concepts=[],
                    seed_note_names=[],
                    expanded_note_names=[],
                    evidence_packet=self._empty_evidence(text),
                    response=resp,
                    processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
                    engine_name="ProtectedStateGuard",
                    query_route="state_change_rejected",
                    persona_snapshot=self.get_persona_snapshot(),
                    input_analysis=_input_analysis,
                )
                self.conversation_state.history.append({"role": "assistant", "content": resp})
                return _reject_trace
            # else: ambiguous — fall through to normal routing while keeping pending

        # Check goals on every turn
        self.goal_engine.check_resolutions(self.graph)

        cache_key = (text, len(self.conversation_state.history))
        if cache_key in self._response_cache:
            import dataclasses
            cached_trace = self._response_cache[cache_key]
            self.conversation_state.history.append({"role": "user", "content": text})
            self.conversation_state.history.append({"role": "assistant", "content": cached_trace.response})
            if len(self.conversation_state.history) > 20:
                self.conversation_state.history = self.conversation_state.history[-20:]
            self._detect_property_resolutions(text)
            return dataclasses.replace(cached_trace, processing_time_ms=0.0)

        # Record input to history
        self.conversation_state.history.append({"role": "user", "content": text})

        self._detect_property_resolutions(text)

        # ── Persona signal detection ──
        signals = self.evolver.detect_signals(text)
        for sig in signals:
            self.evolver.record(sig)

        statements = split_statements(text)
        if not statements:
            statements = [text]

        # Initialize Query Understanding Layer
        from .query_understanding import QueryUnderstandingLayer
        qu_layer = QueryUnderstandingLayer(self.prediction_engine, self.graph)
        
        # Analyze each statement
        statements_intents = {}
        for stmt in statements:
            if stmt in self._intent_cache:
                statements_intents[stmt] = self._intent_cache[stmt]
            else:
                intent_obj = qu_layer.analyze(stmt)
                self._intent_cache[stmt] = intent_obj
                statements_intents[stmt] = intent_obj

        # Check if any statement contains a write action (respecting Question Safety Gate)
        _WRITE_ROUTES = (QueryRoute.BEHAVIOR_UPDATE, QueryRoute.USER_UPDATE,
                         QueryRoute.SELF_TEACH, QueryRoute.KNOWLEDGE)
        has_write = False
        for stmt in statements:
            route, _ = self._classify_stmt_route(stmt, statements_intents.get(stmt))
            if route in _WRITE_ROUTES:
                has_write = True
                break

        if has_write:
            write_traces = []
            actions_taken = []
            updated_memory = {}
            action_acknowledgements = []
            has_conversational = False

            # Build context lines for history before appending the current assistant response
            context_lines = []
            for turn in self.conversation_state.history[:-1]:
                role = "User" if turn["role"] == "user" else "Assistant"
                context_lines.append(f"{role}: {turn['content']}")
            conversation_context = "\n".join(context_lines)

            for stmt in statements:
                route, processed_stmt = self._classify_stmt_route(
                    stmt, statements_intents.get(stmt)
                )
                is_write = route in _WRITE_ROUTES

                if not is_write or route == QueryRoute.COMMAND:
                    has_conversational = True
                else:
                    lower_stmt = processed_stmt.lower()
                    if "?" in processed_stmt:
                        has_conversational = True
                    else:
                        from .routing import _KNOWLEDGE_OFFER_RE, _PREFERENCE_QUERY_RE
                        if _KNOWLEDGE_OFFER_RE.search(processed_stmt) or _PREFERENCE_QUERY_RE.search(processed_stmt):
                            has_conversational = True
                        elif any(w in lower_stmt for w in ("would you", "do you", "can you", "will you", "could you", "should you")):
                            has_conversational = True

                if is_write:
                    if route == QueryRoute.BEHAVIOR_UPDATE:
                        trace = self._handle_behavior_update(processed_stmt, t0, signals)
                        actions_taken.append("behavior_update")
                        if trace.self_result:
                            updated_memory.update(trace.self_result)
                    elif route == QueryRoute.USER_UPDATE:
                        trace = self._handle_user_update(processed_stmt, t0, signals)
                        actions_taken.append("user_update")
                        if trace.self_result:
                            updated_memory.update(trace.self_result)
                            for key in ("name", "location", "work", "has", "likes", "role"):
                                if key in trace.self_result:
                                    updated_memory[key] = trace.self_result[key]
                    elif route == QueryRoute.SELF_TEACH:
                        trace = self._handle_self_teach(processed_stmt, t0, signals)
                        attr = ""
                        val = ""
                        if trace.self_result:
                            attr = trace.self_result.get("attribute", "")
                            val = trace.self_result.get("value", "")
                            updated_memory[attr] = val
                        if attr in ("created_by", "creator"):
                            actions_taken.append("creator_updated")
                        else:
                            actions_taken.append("self_update")
                    elif route == QueryRoute.KNOWLEDGE:
                        trace = self._handle_graph_teach(processed_stmt, t0, signals)
                        actions_taken.append("knowledge_update")
                        if trace.learning_result:
                            updated_memory.update(trace.learning_result)
                    
                    write_traces.append(trace)
                    action_acknowledgements.append(trace.response)

            if has_conversational:
                conv_reply = self.prediction_engine.generate_continuation(
                    user_message=text,
                    actions_taken=actions_taken,
                    updated_memory=updated_memory,
                    conversation_context=conversation_context
                )
                ack_text = "\n\n".join(action_acknowledgements)
                combined_response = f"{ack_text}\n\n{conv_reply}".strip()
            else:
                combined_response = "\n\n".join(action_acknowledgements)

            primary_trace = write_traces[0]
            final_trace = ProcessingTrace(
                query=text,
                parsed_concepts=primary_trace.parsed_concepts,
                seed_note_names=primary_trace.seed_note_names,
                expanded_note_names=primary_trace.expanded_note_names,
                evidence_packet=primary_trace.evidence_packet,
                response=combined_response,
                processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
                engine_name=self.prediction_engine.name(),
                query_route="post_action_continuation"
            )
            # Propagate pending_change and route from any blocked write trace
            for _wt in write_traces:
                if _wt.pending_change:
                    final_trace.pending_change = _wt.pending_change
                    final_trace.query_route = _wt.query_route
                    break
        else:
            # Original pure-read processing
            stmt_traces = []
            for stmt in statements:
                query_intent = statements_intents.get(stmt)
                route, processed_stmt = self._classify_stmt_route(stmt, query_intent)

                intent = ""
                handler = ""
                source = ""

                if route == QueryRoute.TASK_EXECUTION:
                    intent = "TASK_EXECUTION"
                    handler = "task_executor"
                    source = "procedure_graph"
                    trace = self._handle_task_execution(processed_stmt, t0, signals)
                elif route == QueryRoute.COMMAND:
                    intent = "COMMAND"
                    handler = "command_handler"
                    source = "command_processor"
                    trace = self._handle_command(processed_stmt, t0, signals)
                elif route == QueryRoute.BEHAVIOR_UPDATE:
                    intent = "BEHAVIOR_UPDATE"
                    handler = "behavior_update_handler"
                    source = "behavior_memory"
                    trace = self._handle_behavior_update(processed_stmt, t0, signals)
                elif route == QueryRoute.INTROSPECTION:
                    intent = "INTROSPECTION"
                    handler = "introspection_handler"
                    source = "curiosity_engine+goal_engine"
                    trace = self._handle_introspection(processed_stmt, t0, signals)
                elif route == QueryRoute.PREFERENCE_QUERY:
                    intent = "PREFERENCE_QUERY"
                    handler = "preference_query_handler"
                    source = "preference_layer"
                    trace = self._handle_preference_query(processed_stmt, t0, signals)
                elif route == QueryRoute.KNOWLEDGE_OFFER:
                    intent = "KNOWLEDGE_OFFER"
                    handler = "knowledge_offer_handler"
                    source = "curiosity_engine"
                    trace = self._handle_knowledge_offer(processed_stmt, t0, signals)
                elif route == QueryRoute.USER_UPDATE:
                    intent = "USER_UPDATE"
                    handler = "user_update_handler"
                    source = "user_memory"
                    trace = self._handle_user_update(processed_stmt, t0, signals)
                elif route == QueryRoute.SOCIAL:
                    intent = "SOCIAL"
                    handler = "social_handler"
                    source = "conversation_layer"
                    social_detection = self.social_detector.detect(processed_stmt)

                    # ── Multi-intent: greeting + substantive content ───────────
                    # A greeting must never suppress other detected intents.
                    # Rule: if substantive content exists beyond the greeting,
                    # acknowledge briefly and route the remainder normally.
                    has_greeting = SocialType.GREETING in social_detection.types
                    _is_recent = (
                        self.conversation_state.last_greeting_turn >= 0
                        and self.conversation_state.turn_count
                            - self.conversation_state.last_greeting_turn
                            < GREETING_COOLDOWN_TURNS
                    )
                    stripped = _strip_greeting(processed_stmt)
                    has_substance = bool(stripped) and stripped.lower() != processed_stmt.lower()

                    if has_greeting and has_substance:
                        # Route: brief ack + full graph query on stripped content
                        intent = "MULTI_INTENT"
                        handler = "multi_intent_handler"
                        source = "conversation_layer+knowledge_graph"
                        greeting_prefix = _brief_greeting_ack(repeated=_is_recent)
                        sub_qi = statements_intents.get(stripped)
                        sub_trace = self._handle_graph_query(
                            stripped, t0, signals,
                            QueryRoute.GRAPH_QUERY, query_intent=sub_qi,
                        )
                        sub_trace.response = f"{greeting_prefix} {sub_trace.response}".strip()
                        sub_trace.query_route = "multi_intent_greeting"
                        trace = sub_trace

                    elif has_greeting and _is_recent and not has_substance:
                        # Repeated standalone greeting within cooldown window
                        intent = "REPEATED_GREETING"
                        handler = "social_handler"
                        source = "conversation_layer"
                        response = (
                            "Hey again. Are you continuing our previous conversation "
                            "or starting something new?"
                        )
                        trace = ProcessingTrace(
                            query=processed_stmt,
                            parsed_concepts=[],
                            seed_note_names=[],
                            expanded_note_names=[],
                            evidence_packet=self._empty_evidence(processed_stmt),
                            response=response,
                            processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
                            engine_name="SocialResponder",
                            query_route="repeated_greeting",
                            persona_snapshot=self.get_persona_snapshot(),
                            detected_signals=[s.value for s in signals],
                        )

                    else:
                        # Normal standalone social interaction
                        trace = self._handle_social(processed_stmt, t0, signals, social_detection)

                    # Track greeting state for cooldown on next turn
                    if has_greeting:
                        self.conversation_state.last_greeting_turn = self.conversation_state.turn_count
                        self.conversation_state.last_greeting_timestamp = time.perf_counter()
                        self.conversation_state.greeted = True
                elif route == QueryRoute.SELF_TEACH:
                    intent = "SELF_UPDATE"
                    handler = "self_update_handler"
                    source = "self_memory"
                    trace = self._handle_self_teach(processed_stmt, t0, signals)
                elif route == QueryRoute.SELF_QUERY:
                    intent = "SELF_QUERY"
                    handler = "self_query_handler"
                    source = "self_memory"
                    trace = self._handle_self_query(processed_stmt, t0, signals)
                elif route == QueryRoute.KNOWLEDGE:
                    intent = "KNOWLEDGE"
                    handler = "graph_learning_handler"
                    source = "learning_engine"
                    trace = self._handle_graph_teach(processed_stmt, t0, signals)
                elif route == QueryRoute.CONVERSATIONAL_CONTEXT:
                    intent = "CONVERSATIONAL_CONTEXT"
                    handler = "conversational_context_handler"
                    source = "conversation_layer"
                    trace = self._handle_conversational_context(processed_stmt, t0, signals)
                else:
                    if processed_stmt.endswith("?") or any(w in processed_stmt.lower() for w in ("who", "what", "where", "when", "why", "how", "which")):
                        intent = "QUESTION"
                    else:
                        intent = "KNOWLEDGE"
                    handler = "retrieval_and_reasoning_handler"
                    source = "knowledge_graph"
                    trace = self._handle_graph_query(processed_stmt, t0, signals, route, query_intent=query_intent)

                stmt_traces.append(trace)

            if len(stmt_traces) == 1:
                final_trace = stmt_traces[0]
                final_trace.query = text
            else:
                combined_response = "\n".join(t.response for t in stmt_traces)
                merged_concepts = []
                merged_seeds = []
                merged_expanded = []
                
                combined_retrieved_notes = []
                combined_traversal_steps = []
                combined_inference_chain = []
                combined_confidence_scores = {}
                combined_supporting_context_parts = []
                
                seen_note_ids = set()
                seen_step_keys = set()
                
                for t in stmt_traces:
                    merged_concepts.extend(t.parsed_concepts)
                    merged_seeds.extend(t.seed_note_names)
                    merged_expanded.extend(t.expanded_note_names)
                    
                    ev = t.evidence_packet
                    if not ev:
                        continue
                        
                    for rn in (ev.retrieved_notes or []):
                        if rn.node.id not in seen_note_ids:
                            seen_note_ids.add(rn.node.id)
                            combined_retrieved_notes.append(rn)
                            
                    for step in (ev.traversal_steps or []):
                        step_key = (step.from_node_name, step.to_node_name, step.relation_type)
                        if step_key not in seen_step_keys:
                            seen_step_keys.add(step_key)
                            combined_traversal_steps.append(step)
                            
                    for inf in (ev.inference_chain or []):
                        if inf not in combined_inference_chain:
                            combined_inference_chain.append(inf)
                            
                    for nid, score in (ev.confidence_scores or {}).items():
                        combined_confidence_scores[nid] = max(combined_confidence_scores.get(nid, 0.0), score)
                        
                    if ev.supporting_context:
                        combined_supporting_context_parts.append(ev.supporting_context)
                
                from .models import EvidencePacket
                combined_evidence = EvidencePacket(
                    query=text,
                    query_concepts=merged_concepts,
                    seed_nodes=merged_seeds,
                    retrieved_notes=combined_retrieved_notes,
                    traversal_steps=combined_traversal_steps,
                    inference_chain=combined_inference_chain,
                    confidence_scores=combined_confidence_scores,
                    supporting_context="\n\n".join(combined_supporting_context_parts),
                    confidence_mode="high_confidence" if any(t.evidence_packet and t.evidence_packet.confidence_mode == "high_confidence" for t in stmt_traces) else "low_confidence",
                    evidence_confidence=max([t.evidence_packet.evidence_confidence for t in stmt_traces if t.evidence_packet] or [0.0])
                )
                self._populate_evidence_metadata(combined_evidence)
                
                final_trace = ProcessingTrace(
                    query=text,
                    parsed_concepts=merged_concepts,
                    seed_note_names=merged_seeds,
                    expanded_note_names=merged_expanded,
                    evidence_packet=combined_evidence,
                    response=combined_response,
                    processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
                    engine_name="OrchestratorDecomposer",
                    query_route="decomposed_query"
                )

        # Strip any internal diagnostic bleed from LLM responses
        final_trace.response = _strip_internal_tags(final_trace.response)

        # Attach token bucket classification result
        final_trace.input_analysis = _input_analysis

        # Record assistant response to history; keep last 20 turns total
        self.conversation_state.history.append({"role": "assistant", "content": final_trace.response})
        if len(self.conversation_state.history) > 20:
            self.conversation_state.history = self.conversation_state.history[-20:]

        if has_write:
            self.goal_engine.generate_goals(self.graph)
            self.goal_engine.check_resolutions(self.graph)
            self._intent_cache.clear()
            self._response_cache.clear()
        else:
            self._response_cache[cache_key] = final_trace

        return final_trace

    # ── Branch handlers ───────────────────────────────────────────────────────

    def _handle_social(
        self,
        text: str,
        t0: float,
        signals,
        detection: SocialDetectionResult,
    ) -> ProcessingTrace:
        """Social interaction - respond warmly without graph retrieval."""
        response = self.social_responder.respond(detection)
        self.conversation_state.tick(social_type=detection.types[0].value if detection.types else None)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=self._empty_evidence(text),
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="SocialResponder",
            query_route=QueryRoute.SOCIAL.value,
            self_result={
                "social_types":    [t.value for t in detection.types],
                "extracted_name":  detection.extracted_name,
                "user_snapshot":   self.user_model.snapshot(),
            },
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _make_confirmation_trace(self, text: str, t0: float, signals, pending) -> ProcessingTrace:
        """Build a ProcessingTrace that holds a pending protected-state change."""
        from .protected_state import PendingChange
        msg = self.state_guard.confirmation_message(pending)
        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=self._empty_evidence(text),
            response=msg,
            processing_time_ms=round((time.perf_counter() - t0) * 1000, 1),
            engine_name="ProtectedStateGuard",
            query_route="state_change_pending",
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
            pending_change=pending.to_dict(),
        )

    def _handle_self_teach(self, text: str, t0: float, signals) -> ProcessingTrace:
        # ── Snapshot protected values BEFORE apply_teaching writes anything ──
        # apply_teaching() writes to self_model internally; we must capture the
        # pre-write state here so the guard can compare old vs new.
        _snap_name    = self.self_model.get("name") or ""
        _snap_creator = self.self_model.get("created_by") or self.self_model.get("creator") or ""

        teach_result = self.identity_resolver.apply_teaching(text)

        if teach_result and teach_result["value"] == "__user__":
            teach_result["value"] = self.user_model.get("name") or "the user"

        # ── Protected-state guard ─────────────────────────────────────────────
        if teach_result:
            attr    = teach_result.get("attribute", "")
            new_val = teach_result.get("value", "")

            _protected_attr = None
            _old_val = ""
            if attr in ("name",):
                _protected_attr = "assistant_name"
                _old_val = _snap_name          # pre-write snapshot, not current value
            elif attr in ("created_by", "creator"):
                _protected_attr = "assistant_creator"
                _old_val = _snap_creator

            if _protected_attr and _old_val:
                # apply_teaching already wrote new_val — roll it back while pending
                self.self_model.set(attr, _old_val, source="user_input")

                def _apply(a=attr, v=new_val):
                    self.self_model.set(a, v, source="user_input")
                    rel = "is derived from" if a in ("created_by", "creator") else "is a"
                    self.learning_engine.process_teaching(
                        f"__self__ {rel} {v}", source="self_teach",
                        active_entities=self.conversation_state.active_entities,
                    )
                    self.retrieval_engine.rebuild_index()

                pending = self.state_guard.check(
                    field=_protected_attr,
                    old_value=_old_val,
                    new_value=new_val,
                    source_text=text,
                    apply_fn=_apply,
                )
                if pending:
                    self._pending_change = pending
                    return self._make_confirmation_trace(text, t0, signals, pending)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        if teach_result:
            attr = teach_result["attribute"].replace("_", " ")
            val  = teach_result["value"]
            
            # Map attributes to appropriate relation types
            relation_phrase = "is a"
            if teach_result["attribute"] in ("created_by", "creator"):
                relation_phrase = "is derived from"

            # Create node and edge linking __self__ to graph concept
            self.learning_engine.process_teaching(f"__self__ {relation_phrase} {val}", source="self_teach", active_entities=self.conversation_state.active_entities)
            self.retrieval_engine.rebuild_index()

            response = (
                f"Understood. I've updated my {attr} to **{val}**."
                if teach_result["was_update"]
                else f"Got it. My {attr} is now **{val}**."
            )
        else:
            response = (
                "I recognised that as self-directed information, "
                "but I couldn't determine which attribute to update. "
                "Could you rephrase? For example: 'your name is X'."
            )

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=self._empty_evidence(text),
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="SelfModel",
            query_route=QueryRoute.SELF_TEACH.value,
            self_result=teach_result,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_self_query(self, text: str, t0: float, signals) -> ProcessingTrace:
        from .models import RetrievedNote, NodeType
        focus = self.identity_resolver.detect_query_focus(text)
        self_result = self.self_model.query(focus)
        self_context = self.self_model.to_prompt_block()

        # Retrieve/create __self__ entity node in knowledge graph
        self_node_list = self.graph.get_node_by_name("__self__")
        if not self_node_list:
            self_node = self.learning_engine._get_or_create_node("__self__", NodeType.ENTITY, "system", {"nodes_created": []})
            self_node_list = [self_node]

        seed_notes = [
            RetrievedNote(
                node=self_node_list[0],
                score=1.0,
                retrieval_reason="Self identity seed",
                retrieval_method="identity"
            )
        ]

        # BFS Context Expansion starting from __self__
        expanded_notes, traversal_steps = self.expander.expand(
            seed_notes,
            max_depth=self.expansion_depth,
            min_confidence=self.min_expansion_confidence,
            max_expanded=self.expansion_max,
        )

        # Build evidence packet combining self model and graph traversal
        evidence = self.evidence_builder.build(
            query=text,
            query_concepts=[],
            seed_notes=seed_notes,
            expanded_notes=expanded_notes,
            traversal_steps=traversal_steps,
        )
        self._populate_evidence_metadata(evidence)
        
        evidence.supporting_context = self_context + "\n\n=== SELF-GRAPH RELATIONSHIPS ===\n" + evidence.supporting_context
        evidence.confidence_mode = "high_confidence"
        evidence.evidence_confidence = 1.0

        self.prediction_engine.persona = self.evolver.profile
        response = self.prediction_engine.generate(evidence)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=["__self__"],
            expanded_note_names=[r.node.name for r in expanded_notes],
            evidence_packet=evidence,
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name=self.prediction_engine.name(),
            confidence_mode="high_confidence",
            query_route=QueryRoute.SELF_QUERY.value,
            self_result={
                "matched":    self_result.matched,
                "focus":      self_result.focus,
                "attributes": self_result.all_attributes,
            },
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_graph_teach(self, text: str, t0: float, signals) -> ProcessingTrace:
        user_name = self.user_model.get("name") or "User"
        # Pass the most recently-discussed entity so pronouns resolve correctly
        context_entity = self.conversation_state.active_nodes[0] if self.conversation_state.active_nodes else ""
        learning_result = self.learning_engine.process_teaching(
            text, user_name=user_name, context_entity=context_entity,
            active_entities=self.conversation_state.active_entities
        )
        self.retrieval_engine.rebuild_index()
        response = self._format_learning_response(learning_result)
        
        # Update user model if lives_in relation is learned
        if learning_result.get("relation") == "lives_in" and learning_result.get("subject") == user_name:
            self.user_model.set("location", learning_result.get("object"))
        
        # Update active nodes (prefer capitalized proper nouns/entities at the front)
        if learning_result.get("nodes_created"):
            for name in learning_result["nodes_created"]:
                if name != "__self__" and name not in self.conversation_state.active_nodes:
                    if name and name[0].isupper():
                        self.conversation_state.active_nodes.insert(0, name)
                    else:
                        self.conversation_state.active_nodes.append(name)
        if learning_result.get("nodes_updated"):
            for name in learning_result["nodes_updated"]:
                if name != "__self__" and name not in self.conversation_state.active_nodes:
                    if name and name[0].isupper():
                        self.conversation_state.active_nodes.insert(0, name)
                    else:
                        self.conversation_state.active_nodes.append(name)
        if learning_result.get("subject"):
            subj = learning_result["subject"]
            if subj != "__self__" and subj not in self.conversation_state.active_nodes:
                if subj and subj[0].isupper():
                    self.conversation_state.active_nodes.insert(0, subj)
                else:
                    self.conversation_state.active_nodes.append(subj)
        self.conversation_state.active_nodes = self.conversation_state.active_nodes[:10]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=self._empty_evidence(text),
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="LearningEngine",
            learning_result=learning_result,
            confidence_mode="low_confidence",
            query_route=QueryRoute.KNOWLEDGE.value,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_graph_query(
        self,
        text: str,
        t0: float,
        signals,
        route: QueryRoute = QueryRoute.GRAPH_QUERY,
        query_intent: Optional[QueryIntent] = None
    ) -> ProcessingTrace:
        # Stage 1 - concept extraction
        query_concepts = self.retrieval_engine.extract_concepts(text)

        # Stage 2 - retrieval
        seed_notes = []
        traversal_steps = []
        
        if query_intent and query_intent.intent == "knowledge_lookup" and query_intent.primary_topic:
            primary_lower = query_intent.primary_topic.lower()
            from .models import RetrievedNote, NodeType, TraversalStep
            
            # Find the primary node
            primary_nodes = self.graph.get_node_by_name(query_intent.primary_topic)
            if not primary_nodes:
                primary_nodes = [n for n in self.graph.get_all_nodes() if primary_lower in n.name.lower()]
                
            if primary_nodes:
                primary_node = primary_nodes[0]
                primary_seed = RetrievedNote(
                    node=primary_node,
                    score=10.0,
                    retrieval_reason=f"Primary Topic for knowledge lookup: '{query_intent.primary_topic}'",
                    retrieval_method="primary_topic"
                )
                seed_notes.append(primary_seed)
                seen_ids = {primary_node.id}
                
                # Gather direct neighbors (inbound and outbound) and build traversal steps
                out_edges = self.graph.get_outbound_edges(primary_node.id)
                for target_id, edge in out_edges:
                    target_node = self.graph.get_node(target_id)
                    if target_node and target_node.id not in seen_ids:
                        seen_ids.add(target_node.id)
                        seed_notes.append(RetrievedNote(
                            node=target_node,
                            score=8.0,
                            retrieval_reason=f"Direct relationship from primary topic: {primary_node.name} --{edge.get('relation_type')}--> {target_node.name}",
                            retrieval_method="relationship",
                            distance_from_seed=1
                        ))
                        traversal_steps.append(TraversalStep(
                            from_node_name=primary_node.name,
                            to_node_name=target_node.name,
                            relation_type=edge.get("relation_type", "related_to"),
                            direction="outbound",
                            confidence=edge.get("confidence", 1.0)
                        ))
                        
                in_edges = self.graph.get_inbound_edges(primary_node.id)
                for source_id, edge in in_edges:
                    source_node = self.graph.get_node(source_id)
                    if source_node and source_node.id not in seen_ids:
                        seen_ids.add(source_node.id)
                        seed_notes.append(RetrievedNote(
                            node=source_node,
                            score=8.0,
                            retrieval_reason=f"Direct relationship to primary topic: {source_node.name} --{edge.get('relation_type')}--> {primary_node.name}",
                            retrieval_method="relationship",
                            distance_from_seed=1
                        ))
                        traversal_steps.append(TraversalStep(
                            from_node_name=source_node.name,
                            to_node_name=primary_node.name,
                            relation_type=edge.get("relation_type", "related_to"),
                            direction="inbound",
                            confidence=edge.get("confidence", 1.0)
                        ))
                
                # Also run retrieve to get any other related nodes using intent-based retrieval
                other_notes = self.retrieval_engine.retrieve(
                    text,
                    top_k=self.retrieval_top_k,
                    min_score=self.min_retrieval_score,
                    query_intent=query_intent,
                    active_nodes=self.conversation_state.active_nodes
                )
                for n in other_notes:
                    if n.node.id not in seen_ids:
                        seen_ids.add(n.node.id)
                        seed_notes.append(n)
            else:
                # Fallback to standard retrieve if primary topic not in graph
                seed_notes = self.retrieval_engine.retrieve(
                    text,
                    top_k=self.retrieval_top_k,
                    min_score=self.min_retrieval_score,
                    query_intent=query_intent,
                    active_nodes=self.conversation_state.active_nodes
                )
        else:
            # Standard retrieval
            seed_notes = self.retrieval_engine.retrieve(
                text,
                top_k=self.retrieval_top_k,
                min_score=self.min_retrieval_score,
                query_intent=query_intent,
                active_nodes=self.conversation_state.active_nodes
            )

        # Stage 3 - context expansion
        expanded_notes, exp_traversal_steps = self.expander.expand(
            seed_notes,
            max_depth=self.expansion_depth,
            min_confidence=self.min_expansion_confidence,
            max_expanded=self.expansion_max,
        )
        traversal_steps = list(traversal_steps) + list(exp_traversal_steps)

        # Update active nodes (prefer capitalized proper nouns/entities at the front)
        active = [r.node.name for r in seed_notes] + [r.node.name for r in expanded_notes]
        for name in active:
            if name != "__self__" and name not in self.conversation_state.active_nodes:
                if name and name[0].isupper():
                    self.conversation_state.active_nodes.insert(0, name)
                else:
                    self.conversation_state.active_nodes.append(name)
        self.conversation_state.active_nodes = self.conversation_state.active_nodes[:10]

        # Update active entities from the query concepts so pronouns in the next turn resolve correctly
        for concept in query_concepts:
            c_name = concept.title() if len(concept.split()) == 1 else concept
            if c_name not in self.conversation_state.active_entities:
                self.conversation_state.active_entities.insert(0, c_name)
        self.conversation_state.active_entities = self.conversation_state.active_entities[:5]

        # Stage 4 - evidence packet
        evidence = self.evidence_builder.build(
            query=text,
            query_concepts=query_concepts,
            seed_notes=seed_notes,
            expanded_notes=expanded_notes,
            traversal_steps=traversal_steps,
        )
        self._populate_evidence_metadata(evidence)

        # Stage 4b - run deterministic inference over retrieved nodes
        all_retrieved = seed_notes + expanded_notes
        derived_facts = self.inference_engine.derive(self.graph, all_retrieved)
        if derived_facts:
            inf_context = self.inference_engine.build_inference_context(derived_facts)
            if inf_context:
                evidence.supporting_context = (
                    evidence.supporting_context + "\n\n" + inf_context
                ).strip()
            evidence.inference_chain = list(evidence.inference_chain or [])
            evidence.inference_chain.extend(
                self.inference_engine.build_inference_chain_entries(derived_facts)
            )

        # Register gap if nothing was retrieved
        if len(seed_notes) == 0 and query_concepts:
            longest_concept = max(query_concepts, key=len)
            self.curiosity_engine.register_gap(longest_concept)

        # Stage 5 - ensure prediction engine has current persona
        self.prediction_engine.persona = self.evolver.profile

        # Stage 6 - prediction (Initial Generation)
        response = self.prediction_engine.generate(evidence)

        # ── Validation and Retry ──
        if query_intent and query_intent.primary_topic:
            primary = query_intent.primary_topic.lower()
            
            # 1. Did retrieval include primary topic?
            has_retrieved_primary = any(primary in r.node.name.lower() for r in seed_notes)
            
            # 2. Did the answer contain information about the primary topic?
            has_response_primary = primary in response.lower()
            
            # 3. Is response aligned with user intent?
            # If the primary topic exists in graph, we should have discussed it and retrieved it.
            # Otherwise, if we didn't retrieve/answer it, we should retry.
            graph_has_primary = any(primary in n.name.lower() for n in self.graph.get_all_nodes())
            
            validation_failed = False
            if graph_has_primary:
                if not has_retrieved_primary or not has_response_primary:
                    validation_failed = True
                    
            if validation_failed:
                # Retry retrieval using ONLY primary topic
                from .models import RetrievedNote
                matched_nodes = [n for n in self.graph.get_all_nodes() if primary in n.name.lower()]
                if matched_nodes:
                    retry_seeds = [
                        RetrievedNote(
                            node=n,
                            score=10.0,
                            retrieval_reason=f"Forced primary topic retry for '{query_intent.primary_topic}'",
                            retrieval_method="primary_topic"
                        )
                        for n in matched_nodes
                    ]
                    
                    retry_expanded, retry_traversal = self.expander.expand(
                        retry_seeds,
                        max_depth=self.expansion_depth,
                        min_confidence=self.min_expansion_confidence,
                        max_expanded=self.expansion_max,
                    )
                    
                    evidence = self.evidence_builder.build(
                        query=text,
                        query_concepts=query_concepts,
                        seed_notes=retry_seeds,
                        expanded_notes=retry_expanded,
                        traversal_steps=retry_traversal,
                    )
                    self._populate_evidence_metadata(evidence)
                    
                    # Rerun derived inferences
                    retry_retrieved = retry_seeds + retry_expanded
                    derived_facts = self.inference_engine.derive(self.graph, retry_retrieved)
                    if derived_facts:
                        inf_context = self.inference_engine.build_inference_context(derived_facts)
                        if inf_context:
                            evidence.supporting_context = (
                                evidence.supporting_context + "\n\n" + inf_context
                            ).strip()
                        evidence.inference_chain = list(evidence.inference_chain or [])
                        evidence.inference_chain.extend(
                            self.inference_engine.build_inference_chain_entries(derived_facts)
                        )
                        
                    # Regenerate response
                    response = self.prediction_engine.generate(evidence)
                    # Update seed_notes/expanded_notes for the trace
                    seed_notes = retry_seeds
                    expanded_notes = retry_expanded

        # Dynamic Curiosity
        query_lower = text.lower()
        _is_open_ended = not any(w in query_lower for w in ("is ", "are ", "does ", "do ", "can ", "will "))
        mode = determine_conversation_mode(text, route)
        if _is_open_ended and evidence.confidence_mode == "partial_confidence" and mode not in (ConversationMode.CASUAL_CHAT, ConversationMode.SOCIAL_CONVERSATION):
            curiosity_questions = self.curiosity_engine.check_graph_gaps(self.graph, seed_notes + expanded_notes)
            if curiosity_questions:
                response += f"\n\n{curiosity_questions[0]}"

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=query_concepts,
            seed_note_names=[r.node.name for r in seed_notes],
            expanded_note_names=[r.node.name for r in expanded_notes],
            evidence_packet=evidence,
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name=self.prediction_engine.name(),
            confidence_mode=evidence.confidence_mode,
            query_route=route.value,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    # ── Consolidation ─────────────────────────────────────────────────────────

    def consolidate(self, **kwargs) -> dict:
        report = self.consolidation_engine.run(**kwargs)
        self.retrieval_engine.rebuild_index()
        return report

    def _handle_task_execution(self, text: str, t0: float, signals) -> ProcessingTrace:
        from .task_matcher import TaskMatcher
        from .task_executor import execute_procedure
        from .models import QueryRoute

        matcher = TaskMatcher(self.graph)
        match = matcher.match(text)

        if match is None:
            # No procedure card found — fall through to graph query
            return self._handle_graph_query(text, t0, signals, QueryRoute.GRAPH_QUERY)

        proc_node, match_score = match

        # Resolve inputs: extract from user message where possible
        inputs_def: list[dict] = proc_node.metadata.get("inputs") or []
        resolved_inputs: dict = {}
        for inp in inputs_def:
            name = inp.get("name", "")
            default = inp.get("default")
            # Simple extraction: look for the input name or its value in the text
            # A future pass can use the LLM to extract these more precisely
            if default is not None:
                resolved_inputs[name] = default

        vault_path = str(self.vault_path)
        execution = execute_procedure(
            node=proc_node,
            trigger_input=text,
            resolved_inputs=resolved_inputs,
            graph=self.graph,
            prediction_engine=self.prediction_engine,
            vault_path=vault_path,
        )

        # Build a human-readable response from the trace
        if execution.status == "ok":
            lines = [f"**{proc_node.name}** completed successfully."]
            for step in execution.steps:
                for key, val in step.outputs.items():
                    if isinstance(val, str) and val.strip():
                        lines.append(f"\n**{key}:**\n{val.strip()}")
            response = "\n".join(lines)
        else:
            response = (
                f"**{proc_node.name}** encountered an error:\n{execution.error}\n\n"
                + "\n".join(
                    f"- Step `{s.step_id}` ({s.action}): {s.status}"
                    + (f" — {s.error}" if s.error else "")
                    for s in execution.steps
                )
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[proc_node.name],
            expanded_note_names=[],
            evidence_packet=self._empty_evidence(text),
            response=response,
            processing_time_ms=elapsed_ms,
            engine_name="TaskExecutor",
            query_route=QueryRoute.TASK_EXECUTION.value,
            execution_trace=execution,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_command(self, text: str, t0: float, signals) -> ProcessingTrace:
        clean = text.strip().lower()
        if clean == "/consolidate":
            report = self.consolidate()
            response = f"Consolidation complete: demoted={report.get('demoted', 0)}, deleted={report.get('deleted', 0)}."
        else:
            response = f"Unknown command: '{text}'. Available command: /consolidate."
            
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=self._empty_evidence(text),
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="CommandProcessor",
            query_route=QueryRoute.COMMAND.value,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_behavior_update(self, text: str, t0: float, signals) -> ProcessingTrace:
        rule = self.behavior_model.add_rule(text)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        response = (
            f"Understood. I've updated my behavior memory with the following rule:\n"
            f"- **Type**: {rule['type']}\n"
            f"- **Category**: {rule['category']}\n"
            f"- **Rule**: {rule['rule']}"
        )

        evidence = self._empty_evidence(text)
        evidence.inference_chain = [
            "[Route: BEHAVIOR_UPDATE] Input matched a conduct/instruction pattern.",
            f"[Handler: BehaviorModel] category={rule['category']}",
            f"[Written to: vault/meta/behavior_model.json]",
        ]

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=evidence,
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="BehaviorModel",
            query_route=QueryRoute.BEHAVIOR_UPDATE.value,
            self_result=rule,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_user_update(self, text: str, t0: float, signals) -> ProcessingTrace:
        import re
        from .social_model import _extract_name
        name = _extract_name(text)
        taught = False

        if name:
            existing_name = self.user_model.get("name") or ""

            # Protected-state guard: confirm before replacing an established name
            def _apply_name(n=name):
                self.user_model.set("name", n)
                self.conversation_state.user_introduced = True
                self.learning_engine.process_teaching(
                    f"User is {n}", source="user_update",
                    active_entities=self.conversation_state.active_entities,
                )

            pending = self.state_guard.check(
                field="user_name",
                old_value=existing_name,
                new_value=name,
                source_text=text,
                apply_fn=_apply_name,
            )
            if pending:
                self._pending_change = pending
                return self._make_confirmation_trace(text, t0, signals, pending)

            # No conflict — apply immediately
            _apply_name()
            response = f"Got it. I'll remember your name is **{name}**."
            taught = True
        else:
            # Typo-tolerant location patterns: "live in/at/on/is/near Alabama"
            m_live = re.search(
                r'\bi\s+(?:currently\s+)?(?:live|lives|reside|stay|am)\s+'
                r'(?:in|at|on|is|near|around|over\s+in)\s+(.+)',
                text, re.I,
            )
            m_work = re.search(r'\bi\s+work\s+(?:in|at|for)\s+(.+)', text, re.I)
            m_have = re.search(r'\bi\s+have\s+(.+)', text, re.I)
            m_like = re.search(r'\bi\s+(?:like|love|enjoy|prefer)\s+(.+)', text, re.I)
            # "I am a X" - role/identity statement → teach to graph
            m_role = re.search(r'\bi\s+am\s+(?:a|an)\s+(.+)', text, re.I)

            uname = self.user_model.get("name") or "User"

            if m_live:
                val = m_live.group(1).strip().rstrip(".!?")
                self.user_model.set("location", val)
                response = f"Got it. I'll remember you live in **{val}**."
                self.learning_engine.process_teaching(f"{uname} lives in {val}", source="user_update", active_entities=self.conversation_state.active_entities)
                taught = True
            elif m_work:
                val = m_work.group(1).strip().rstrip(".!?")
                self.user_model.set("work", val)
                response = f"Got it. I'll remember you work in **{val}**."
                self.learning_engine.process_teaching(f"{uname} works in {val}", source="user_update", active_entities=self.conversation_state.active_entities)
                taught = True
            elif m_have:
                val = m_have.group(1).strip().rstrip(".!?")
                self.user_model.set("has", val)
                response = f"Got it. I'll remember you have **{val}**."
                self.learning_engine.process_teaching(f"{uname} has {val}", source="user_update", active_entities=self.conversation_state.active_entities)
                taught = True
            elif m_like:
                val = m_like.group(1).strip().rstrip(".!?")
                self.user_model.set("likes", val)
                response = f"Got it. I'll remember you like **{val}**."
                self.learning_engine.process_teaching(f"{uname} likes {val}", source="user_update", active_entities=self.conversation_state.active_entities)
                taught = True
            elif m_role:
                val = m_role.group(1).strip().rstrip(".!?")
                self.user_model.set("role", val)
                response = f"Got it. I'll remember you are a **{val}**."
                self.learning_engine.process_teaching(f"{uname} is a {val}", source="user_update", active_entities=self.conversation_state.active_entities)
                taught = True
            else:
                m = re.search(r'\bmy\s+([a-zA-Z\s]+?)\s+is\s+(.+)', text, re.I)
                if m:
                    key = m.group(1).strip().lower().replace(" ", "_")
                    val = m.group(2).strip().rstrip(".!?")
                    self.user_model.set(key, val)
                    response = f"Got it. I'll remember your {m.group(1).strip()} is **{val}**."
                    self.learning_engine.process_teaching(f"{uname} {key} is {val}", source="user_update", active_entities=self.conversation_state.active_entities)
                    taught = True
                else:
                    response = "Understood. I have updated your profile memory."

        if taught:
            self.retrieval_engine.rebuild_index()

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=self._empty_evidence(text),
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="UserModel",
            query_route=QueryRoute.USER_UPDATE.value,
            self_result=self.user_model.snapshot(),
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_preference_query(self, text: str, t0: float, signals) -> ProcessingTrace:
        lower = text.lower()
        pref_name = self.preference_model.get_preferred_name()
        
        # Check if query is about name change
        is_name_change = any(w in lower for w in ("name", "called", "rename"))
        
        if is_name_change:
            if not pref_name or pref_name == "Assistant":
                response = (
                    "I don't have strong personal preferences.\n"
                    "If you'd like to change my name, that's okay with me."
                )
            else:
                response = (
                    f"My current name is {pref_name}.\n"
                    f"I don't mind being renamed, but I would prefer to stay {pref_name} unless there's a reason to change it."
                )
        else:
            response = (
                "I'm not sure I have a strong preference about that. "
                "Feel free to decide — I'll adapt either way."
            )

        evidence = self._empty_evidence(text)
        evidence.inference_chain = [
            "[Route: PREFERENCE_QUERY] Input matched a preference/consent pattern.",
            f"[Handler: PreferenceModel] is_name_change={is_name_change}",
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=evidence,
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="PreferenceModel",
            query_route=QueryRoute.PREFERENCE_QUERY.value,
            self_result=self.preference_model.profile.to_dict(),
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_introspection(self, text: str, t0: float, signals) -> ProcessingTrace:
        """
        Handle questions directed at the system's own curiosity, goals, and interests.
        Consults CuriosityEngine (active knowledge gaps) and GoalEngine (active learning
        objectives) to produce a list of topics the system genuinely wants to know more about.
        """
        lines: list[str] = []
        routing_trace: list[str] = [
            "[Route: INTROSPECTION] Input matched a self-directed curiosity/goals pattern.",
            "[Handler: CuriosityEngine + GoalEngine]",
        ]

        # ── Active curiosity gaps ─────────────────────────────────────────────
        active_gaps: list[str] = []
        if hasattr(self.curiosity_engine, "_gaps"):
            active_gaps = [
                g["name"] for g in self.curiosity_engine._gaps
                if not self.curiosity_engine.is_resolved(g["name"], "definition")
            ]

        if active_gaps:
            routing_trace.append(f"[CuriosityEngine] {len(active_gaps)} active gap(s): {', '.join(active_gaps)}")
            lines.append("**Concepts I've encountered but don't fully understand yet:**")
            for gap in active_gaps[:8]:
                lines.append(f"- {gap.replace('_', ' ')}")
        else:
            routing_trace.append("[CuriosityEngine] No active gaps registered.")

        # ── Active goals ──────────────────────────────────────────────────────
        active_goals: list = []
        if hasattr(self.goal_engine, "_goals"):
            active_goals = [
                g for g in self.goal_engine._goals.values()
                if g.status == "active"
            ]

        property_gaps = [g for g in active_goals if g.goal_type == "property_gap"]
        conflicts     = [g for g in active_goals if g.goal_type == "conflict_resolution"]
        concept_abs   = [g for g in active_goals if g.goal_type == "concept_abstraction"]

        if property_gaps:
            routing_trace.append(f"[GoalEngine] {len(property_gaps)} property gap goal(s)")
            lines.append("\n**Information I'm still missing about specific things I know:**")
            for g in property_gaps[:5]:
                lines.append(f"- {g.description}")

        if conflicts:
            routing_trace.append(f"[GoalEngine] {len(conflicts)} conflict goal(s)")
            lines.append("\n**Things I have contradictory information about:**")
            for g in conflicts[:5]:
                lines.append(f"- {g.description}")

        if concept_abs:
            routing_trace.append(f"[GoalEngine] {len(concept_abs)} abstraction goal(s)")
            lines.append("\n**Areas where I think I'm ready to build a bigger picture:**")
            for g in concept_abs[:5]:
                lines.append(f"- {g.description}")

        # ── Generic curiosity when graph is sparse ────────────────────────────
        node_count = len(self.graph.nodes) if self.graph else 0
        routing_trace.append(f"[KnowledgeGraph] {node_count} node(s) currently in graph.")

        if not active_gaps and not active_goals:
            lines.append(
                "My knowledge graph is pretty sparse right now — I don't have enough context "
                "yet to have specific curiosities. Here are some directions that would help me "
                "reason better:\n"
                "- People in your life and how they relate to each other\n"
                "- Places that matter to you\n"
                "- Topics or domains you think about a lot\n"
                "- Anything you'd want me to know before you ask me about it\n\n"
                "What would you like to start with?"
            )
        else:
            lines.append(
                "\nYou can teach me any of these by just telling me — no special format needed."
            )

        response = "\n".join(lines)

        evidence = self._empty_evidence(text)
        evidence.inference_chain = routing_trace

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=evidence,
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="CuriosityEngine+GoalEngine",
            query_route=QueryRoute.INTROSPECTION.value,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_knowledge_offer(self, text: str, t0: float, signals) -> ProcessingTrace:
        gap = self.curiosity_engine.get_active_gap()

        if gap:
            display_name = gap.replace("_", " ")
            clean = text.lower()
            if "what" in clean:
                response = (
                    f"There is something I'm curious about.\n\n"
                    f"Earlier we mentioned {display_name}, but I never learned what that means. How would you define it?"
                )
            else:
                response = f"Yes.\n\nI've been wondering what you mean by {display_name}."
            self.curiosity_engine.clear_gap(gap)
            gap_status = f"Active gap found: '{gap}' → prompted for definition."
        else:
            response = "I'm always eager to learn! What would you like to explain or teach me?"
            gap_status = "No active gaps — issued open invitation."

        evidence = self._empty_evidence(text)
        evidence.inference_chain = [
            "[Route: KNOWLEDGE_OFFER] Input matched an invitation-to-teach pattern.",
            f"[Handler: CuriosityEngine] {gap_status}",
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=evidence,
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="CuriosityEngine",
            query_route=QueryRoute.KNOWLEDGE_ACQUISITION.value,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    def _handle_conversational_context(self, text: str, t0: float, signals) -> ProcessingTrace:
        evidence = self._empty_evidence(text)
        evidence.confidence_mode = "low_confidence"
        self.prediction_engine.persona = self.evolver.profile
        response = self.prediction_engine.generate_continuation(
            user_message=text,
            actions_taken=[],
            updated_memory={},
            conversation_context=evidence.conversation_context or "",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.evolver.tick()

        return ProcessingTrace(
            query=text,
            parsed_concepts=[],
            seed_note_names=[],
            expanded_note_names=[],
            evidence_packet=self._empty_evidence(text),
            response=response,
            processing_time_ms=round(elapsed_ms, 1),
            engine_name="ConversationalContextHandler",
            query_route=QueryRoute.CONVERSATIONAL_CONTEXT.value,
            persona_snapshot=self.get_persona_snapshot(),
            detected_signals=[s.value for s in signals],
        )

    # ── Routing helpers ───────────────────────────────────────────────────────

    def _apply_question_gate(self, stmt: str, route: QueryRoute, query_intent) -> QueryRoute:
        """If a statement is actually a question, override write routes to QUESTION."""
        import re as _re
        _WRITE_ROUTES = (QueryRoute.KNOWLEDGE, QueryRoute.BEHAVIOR_UPDATE,
                         QueryRoute.SELF_TEACH, QueryRoute.USER_UPDATE)
        if route not in _WRITE_ROUTES or query_intent is None:
            return route
        lower_stmt = stmt.lower()
        is_question_gate = (
            query_intent.intent in ("definition", "advice", "explanation", "causal", "comparison", "relationship")
            or query_intent.question_type in ("definition_request", "how_to", "why_question", "comparison_request")
            or "?" in stmt
            or any(w in lower_stmt for w in ("who", "what", "where", "when", "why", "how", "which"))
        )
        if not is_question_gate:
            return route
        is_actual_question = (
            stmt.strip().endswith("?")
            or bool(_re.match(r'^\s*(?:who|what|where|when|why|how|which)\b', stmt, _re.I))
            or bool(_re.match(r'^\s*(?:do|does|did|can|could|will|would|should|shall|may|might|must|have|has|had|are|is|was|were)\b', stmt, _re.I))
        )
        return QueryRoute.QUESTION if is_actual_question else route

    def _classify_stmt_route(self, stmt: str, query_intent) -> tuple[QueryRoute, str]:
        """
        Classify a statement into a QueryRoute with pronoun resolution and the
        question safety gate applied. Returns (route, processed_stmt).
        """
        from .routing import resolve_pronouns
        route = classify_input(stmt, self.identity_resolver, self.social_detector)
        route = self._apply_question_gate(stmt, route, query_intent)
        user_name = self.user_model.get("name") or "User"
        if route in (QueryRoute.KNOWLEDGE, QueryRoute.GRAPH_QUERY, QueryRoute.QUESTION):
            processed = resolve_pronouns(
                stmt, user_name,
                self.conversation_state.active_nodes,
                self.conversation_state.active_entities,
            )
            route = classify_input(processed, self.identity_resolver, self.social_detector)
            route = self._apply_question_gate(processed, route, query_intent)
        else:
            processed = stmt
        return route, processed

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _populate_evidence_metadata(self, evidence: EvidencePacket) -> EvidencePacket:
        evidence.self_memory = self.self_model.snapshot()
        evidence.user_memory = self.user_model.snapshot()
        
        if hasattr(self, "goal_engine") and self.goal_engine:
            active_goals = [g.description for g in self.goal_engine.get_active_goals()]
            evidence.self_memory["goals"] = active_goals
            if active_goals:
                goals_text = "\n\n=== ACTIVE INVESTIGATIONS (GOALS) ===\n" + "\n".join(f"- {g}" for g in active_goals)
                evidence.supporting_context = (evidence.supporting_context + goals_text).strip()
        
        context_lines = []
        for turn in self.conversation_state.history:
            role = "User" if turn["role"] == "user" else "Assistant"
            context_lines.append(f"{role}: {turn['content']}")
        evidence.conversation_context = "\n".join(context_lines)
        return evidence

    def _empty_evidence(self, query: str) -> EvidencePacket:
        ev = EvidencePacket(
            query=query,
            query_concepts=[],
            seed_nodes=[],
            retrieved_notes=[],
            traversal_steps=[],
            inference_chain=[],
            confidence_scores={},
            supporting_context="",
            confidence_mode="low_confidence",
            evidence_confidence=0.0,
        )
        return self._populate_evidence_metadata(ev)

    def _format_learning_response(self, result: dict) -> str:
        """
        Brief, conversational acknowledgment only.
        All graph internals (nodes created, edges, etc.) live in the evidence panel.
        The user gets confirmation - not a memory allocation report.
        """
        category  = result.get("category", "")
        subject   = result.get("subject", "")
        relation  = result.get("relation", "")
        obj       = result.get("object", "")
        is_corr   = result.get("is_correction") or result.get("correction_applied")
        raw_mem   = result.get("raw_memory")
        edges     = result.get("edges_created", [])
        skipped   = result.get("skipped")

        if result.get("clarification_needed"):
            return result.get("clarification_question", "")

        if skipped:
            return ""

        if is_corr:
            if subject and obj:
                return f"Got it - corrected. {subject.capitalize()} is now {obj}."
            return "Got it - correction noted."

        if category == "emotional_statement":
            return "Noted."

        if raw_mem:
            return "Got it."

        # Derive a single clean confirmation line from what was actually learned
        if subject and obj:
            import re as _re
            rel_clean = relation.replace("_", " ") if relation else "relates to"
            # Detect plural subject for grammar ("dogs are" not "dogs is")
            is_plural = (subject.endswith("s") and not subject.endswith("ss")
                         and subject.lower() not in ("this", "his", "us", "its", "yes", "was"))
            be_verb = "are" if is_plural else "is"
            have_verb = "have" if is_plural else "has"
            if relation == "is_a":
                return f"Got it - {subject} {be_verb} {obj}."
            elif relation == "attribute":
                return f"Got it - {subject} {be_verb} {obj}."
            elif relation == "has_a":
                return f"Got it - {subject} {have_verb} {obj}."
            elif relation in ("lives_in", "located_in"):
                return f"Got it - {subject} lives in {obj}."
            elif relation == "owns":
                return f"Got it - {subject} owns {obj}."
            elif relation == "adopted_from":
                return f"Got it - noted the adoption."
            elif relation == "origin":
                return f"Got it - {subject} is from {obj}."
            else:
                return f"Got it - {subject} {rel_clean} {obj}."

        # Multiple edges created - just confirm
        if edges:
            return "Got it."

        return "Got it."

    def _detect_property_resolutions(self, text: str):
        """
        Check if the user response resolves any of the active curiosity questions.
        """
        last_question = ""
        if len(self.conversation_state.history) >= 2:
            last_turn = self.conversation_state.history[-2]
            if last_turn["role"] == "assistant":
                last_question = last_turn["content"]

        clean_input = text.lower()
        has_duration_indicator = any(w in clean_input for w in ("year", "month", "day", "week", "since", "bought", "adopted", "got", "have had")) or any(char.isdigit() for char in clean_input)

        import re
        last_q_lower = last_question.lower()

        # 1. Ownership duration
        m_dur = re.search(r'how long have you had\s+([a-zA-Z0-9_\-]+)', last_q_lower)
        if m_dur:
            entity = m_dur.group(1).title()
            if has_duration_indicator or clean_input.strip() in ("2", "two"):
                self.curiosity_engine.resolve_property(entity, "ownership_duration")
        else:
            for entity in self.conversation_state.active_nodes:
                if entity != "__self__":
                    entity_lower = entity.lower()
                    if entity_lower in clean_input and ("had " + entity_lower in clean_input or "owns " + entity_lower in clean_input) and ("year" in clean_input or "month" in clean_input):
                        self.curiosity_engine.resolve_property(entity, "ownership_duration")

        # 2. Breed
        m_breed = re.search(r'what breed is\s+([a-zA-Z0-9_\-]+)', last_q_lower)
        if m_breed:
            entity = m_breed.group(1).title()
            if clean_input.strip() and not clean_input.endswith("?"):
                self.curiosity_engine.resolve_property(entity, "breed")
        else:
            for entity in self.conversation_state.active_nodes:
                if entity != "__self__":
                    entity_lower = entity.lower()
                    if entity_lower in clean_input and ("breed" in clean_input or "pitbull" in clean_input or "mix" in clean_input):
                        self.curiosity_engine.resolve_property(entity, "breed")

        # 3. Age
        m_age = re.search(r'how old is\s+([a-zA-Z0-9_\-]+)', last_q_lower)
        if m_age:
            entity = m_age.group(1).title()
            if any(char.isdigit() for char in clean_input) or any(w in clean_input for w in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "year")):
                self.curiosity_engine.resolve_property(entity, "age")
        else:
            for entity in self.conversation_state.active_nodes:
                if entity != "__self__":
                    entity_lower = entity.lower()
                    if entity_lower in clean_input and ("age" in clean_input or "old" in clean_input or "years old" in clean_input):
                        self.curiosity_engine.resolve_property(entity, "age")

