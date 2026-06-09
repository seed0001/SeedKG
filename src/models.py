"""
Core data models for the cognitive architecture.
All knowledge, evidence, and tracing structures live here.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any
from datetime import datetime
from enum import Enum


class QueryRoute(str, Enum):
    """Determines which memory domain handles a query before retrieval."""
    SOCIAL          = "social"       # greeting, farewell, thanks, introduction — no retrieval needed
    SELF_TEACH      = "self_teach"   # user is updating the assistant's own attributes
    SELF_QUERY      = "self_query"   # user is asking about the assistant itself
    GRAPH_QUERY     = "graph_query"  # normal knowledge-graph retrieval path
    QUESTION        = "question"
    KNOWLEDGE       = "knowledge"
    USER_UPDATE     = "user_update"
    BEHAVIOR_UPDATE = "behavior_update"
    PREFERENCE_QUERY = "preference_query"
    KNOWLEDGE_OFFER = "knowledge_offer"
    KNOWLEDGE_ACQUISITION = "knowledge_acquisition"
    COMMAND         = "command"
    CONVERSATIONAL_CONTEXT = "conversational_context"
    TASK_EXECUTION  = "task_execution"
    INTROSPECTION   = "introspection"   # system asked about its own curiosity/goals


class ConversationMode(str, Enum):
    CASUAL_CHAT = "casual_chat"
    LEARNING = "learning"
    KNOWLEDGE_CAPTURE = "knowledge_capture"
    QUESTION_ANSWERING = "question_answering"
    TROUBLESHOOTING = "troubleshooting"
    SOCIAL_CONVERSATION = "social_conversation"


class StatementCategory(str, Enum):
    OBJECTIVE_FACT = "objective_fact"
    PERSONAL_OBSERVATION = "personal_observation"
    PERSONAL_PREFERENCE = "personal_preference"
    EMOTIONAL_STATEMENT = "emotional_statement"
    SOCIAL_STATEMENT = "social_statement"



class NodeType(str, Enum):
    ENTITY = "entity"
    CONCEPT = "concept"
    MEMORY = "memory"
    RULE = "rule"
    BEHAVIOR = "behavior"
    PROCEDURE = "procedure"


class RelationType(str, Enum):
    IS_A = "is_a"
    HAS_A = "has_a"
    PART_OF = "part_of"
    INSTANCE_OF = "instance_of"
    RELATED_TO = "related_to"
    CAUSES = "causes"
    CONTRADICTS = "contradicts"
    DERIVED_FROM = "derived_from"
    OWNS = "owns"
    KNOWS = "knows"
    LOCATED_IN = "located_in"
    SYNONYM_OF = "synonym_of"
    CUSTOM = "custom"


@dataclass
class KnowledgeNode:
    id: str
    name: str
    node_type: NodeType
    content: str
    tags: list[str] = field(default_factory=list)
    confidence: float = 1.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    modified_at: str = field(default_factory=lambda: datetime.now().isoformat())
    source: str = "unknown"
    file_path: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class KnowledgeEdge:
    source_id: str
    target_id: str
    relation_type: str
    confidence: float = 1.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedNote:
    node: KnowledgeNode
    score: float
    retrieval_reason: str
    retrieval_method: str   # "keyword" | "tag" | "name_match" | "relationship" | "inference"
    distance_from_seed: int = 0


@dataclass
class TraversalStep:
    from_node_name: str
    to_node_name: str
    relation_type: str
    direction: str          # "outbound" | "inbound"
    confidence: float


@dataclass
class EvidencePacket:
    """
    The fully-inspectable evidence packet built before the prediction engine runs.
    Every field here is a direct answer to a developer audit question:
      retrieved_notes    → "What was retrieved?"
      traversal_steps    → "What relationships were traversed?"
      inference_chain    → "Why was information included?"
      confidence_scores  → "How confident is each piece of evidence?"
      supporting_context → "What text context was assembled?"
      confidence_mode    → "How certain is the system overall?"
      evidence_confidence→ "Average confidence of directly-matched nodes (0–1)"
    """
    query: str
    query_concepts: list[str]
    seed_nodes: list[str]
    retrieved_notes: list[RetrievedNote]
    traversal_steps: list[TraversalStep]
    inference_chain: list[str]
    confidence_scores: dict[str, float]
    supporting_context: str
    # Computed by EvidenceBuilder — drives response mode selection
    confidence_mode: str = "low_confidence"      # "high_confidence" | "partial_confidence" | "low_confidence"
    evidence_confidence: float = 0.0              # average confidence of seed nodes
    self_memory: Optional[dict[str, Any]] = None
    user_memory: Optional[dict[str, Any]] = None
    conversation_context: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def is_empty(self) -> bool:
        return len(self.retrieved_notes) == 0

    def to_debug_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "query_concepts": self.query_concepts,
            "seed_nodes": self.seed_nodes,
            "retrieved_count": len(self.retrieved_notes),
            "retrieved_notes": [
                {
                    "name": r.node.name,
                    "type": r.node.node_type.value,
                    "score": round(r.score, 4),
                    "reason": r.retrieval_reason,
                    "method": r.retrieval_method,
                    "hops": r.distance_from_seed,
                    "confidence": r.node.confidence,
                    "tags": r.node.tags,
                }
                for r in self.retrieved_notes
            ],
            "traversal_steps": [
                {
                    "from": s.from_node_name,
                    "relation": s.relation_type,
                    "to": s.to_node_name,
                    "direction": s.direction,
                    "confidence": round(s.confidence, 4),
                }
                for s in self.traversal_steps
            ],
            "inference_chain": self.inference_chain,
            "confidence_scores": {k: round(v, 4) for k, v in self.confidence_scores.items()},
        }


@dataclass
class ProcessingTrace:
    """Complete audit trail for a single query processing run."""
    query: str
    parsed_concepts: list[str]
    seed_note_names: list[str]
    expanded_note_names: list[str]
    evidence_packet: EvidencePacket
    response: str
    processing_time_ms: float
    engine_name: str
    learning_result: Optional[dict[str, Any]] = None
    confidence_mode: str = "low_confidence"
    persona_snapshot: dict[str, Any] = field(default_factory=dict)
    detected_signals: list[str] = field(default_factory=list)
    query_route: str = "graph_query"       # QueryRoute value
    self_result: Optional[dict[str, Any]] = None   # SelfQueryResult snapshot when route is SELF_*
    input_analysis: Optional[Any] = None           # InputAnalysisPacket from TokenBucketClassifier
    pending_change: Optional[Any] = None           # PendingChange when protected-state conflict detected
    execution_trace: Optional[ExecutionTrace] = None  # populated when route is TASK_EXECUTION
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class StepResult:
    """Result of executing a single procedure step."""
    step_id: str
    action: str
    status: str                          # "ok" | "failed" | "skipped"
    outputs: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    duration_ms: float = 0.0


@dataclass
class ExecutionTrace:
    """Full audit trail for a procedure execution run."""
    procedure_name: str
    procedure_id: str
    trigger_input: str
    resolved_inputs: dict[str, Any] = field(default_factory=dict)
    steps: list[StepResult] = field(default_factory=list)
    status: str = "ok"                   # "ok" | "failed" | "partial"
    final_outputs: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    duration_ms: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class QueryIntent:
    primary_topic: str = ""
    secondary_topics: list[str] = field(default_factory=list)
    intent: str = ""
    confidence: float = 1.0
    question_type: str = ""
    required_entities: list[str] = field(default_factory=list)
    required_concepts: list[str] = field(default_factory=list)


