"""
Goal Engine — generates and manages internal learning objectives (goals)
to drive active curiosity and self-model evolution.
"""
from __future__ import annotations
import json
import uuid
from pathlib import Path
from datetime import datetime
from typing import Optional, Any
from .models import NodeType
from .knowledge_graph import KnowledgeGraph

class Goal:
    def __init__(
        self,
        id: str,
        description: str,
        goal_type: str,
        target_node: str,
        status: str = "active",
        created_at: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None
    ):
        self.id = id
        self.description = description
        self.goal_type = goal_type  # "conflict_resolution", "confidence_boosting", "property_gap", "concept_abstraction"
        self.target_node = target_node
        self.status = status  # "active", "resolved"
        self.created_at = created_at or datetime.now().isoformat()
        self.metadata = metadata or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "goal_type": self.goal_type,
            "target_node": self.target_node,
            "status": self.status,
            "created_at": self.created_at,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Goal:
        return cls(
            id=data["id"],
            description=data["description"],
            goal_type=data["goal_type"],
            target_node=data["target_node"],
            status=data.get("status", "active"),
            created_at=data.get("created_at"),
            metadata=data.get("metadata")
        )


class GoalEngine:
    def __init__(self, path: Optional[Path] = None):
        self._path: Optional[Path] = path
        self._goals: dict[str, Goal] = {}
        if path and path.exists():
            self._load()

    def _load(self):
        try:
            if self._path and self._path.exists():
                data = json.loads(self._path.read_text(encoding="utf-8"))
                self._goals = {g["id"]: Goal.from_dict(g) for g in data}
        except Exception:
            self._goals = {}

    def save(self):
        if not self._path:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            data = [g.to_dict() for g in self._goals.values()]
            self._path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    def add_goal(self, description: str, goal_type: str, target_node: str, metadata: Optional[dict] = None) -> Goal:
        # Avoid duplicates
        for g in self._goals.values():
            if g.status == "active" and g.description == description:
                return g
        
        g = Goal(
            id=str(uuid.uuid4()),
            description=description,
            goal_type=goal_type,
            target_node=target_node,
            metadata=metadata
        )
        self._goals[g.id] = g
        self.save()
        return g

    def get_active_goals(self) -> list[Goal]:
        return [g for g in self._goals.values() if g.status == "active"]

    def resolve_goal(self, goal_id: str):
        if goal_id in self._goals:
            self._goals[goal_id].status = "resolved"
            self.save()

    def generate_goals(self, graph: KnowledgeGraph):
        """Analyze graph topology and generate learning objectives/goals."""
        # 1. Conflict Detection (Rival explanation models)
        for node in graph.get_all_nodes():
            # Group outbound edges by relation type
            from collections import defaultdict
            edges_by_rel = defaultdict(list)
            for target_id, edata in graph.get_outbound_edges(node.id):
                rel = edata.get("relation_type")
                if rel and rel not in ("related_to", "mentions"):
                    edges_by_rel[rel].append(target_id)
            
            for rel, targets in edges_by_rel.items():
                if len(targets) > 1:
                    # Competing targets found! Propose goal
                    desc = f"Resolve conflicting information about {node.name}'s {rel.replace('_', ' ')}."
                    self.add_goal(desc, "conflict_resolution", node.name, {"relation": rel, "targets": targets})

        # 2. Weak Confidence Nodes
        for node in graph.get_all_nodes():
            if node.node_type in (NodeType.ENTITY, NodeType.CONCEPT) and node.confidence < 0.5:
                if not node.name.startswith("Observation:") and not node.name.startswith("Memory_"):
                    desc = f"Verify and boost confidence in our knowledge about {node.name}."
                    self.add_goal(desc, "confidence_boosting", node.name)

        # 3. Property Gaps (Schema Gaps)
        for node in graph.get_all_nodes():
            if node.node_type == NodeType.ENTITY:
                # Is it a pet? (Simple check: inherits from dog, cat, or pet)
                is_pet = False
                to_visit = [node.id]
                visited = set()
                while to_visit:
                    curr = to_visit.pop(0)
                    if curr in visited:
                        continue
                    visited.add(curr)
                    curr_node = graph.get_node(curr)
                    if curr_node:
                        if curr_node.name.lower() in ("pet", "dog", "cat"):
                            is_pet = True
                            break
                        for tid, ed in graph.get_outbound_edges(curr):
                            if ed.get("relation_type") == "is_a":
                                to_visit.append(tid)
                
                if is_pet:
                    # Check if breed or age is missing
                    has_breed = False
                    has_age = False
                    for tid, ed in graph.get_outbound_edges(node.id):
                        t_node = graph.get_node(tid)
                        if t_node:
                            t_name = t_node.name.lower()
                            if ed.get("relation_type") == "is_a" and t_name not in ("dog", "cat", "pet", "animal", "entity"):
                                has_breed = True
                            if "breed" in t_name or ed.get("relation_type") == "breed":
                                has_breed = True
                            if "age" in t_name or "year" in t_name or ed.get("relation_type") == "age":
                                has_age = True
                    
                    if not has_breed:
                        desc = f"Find out the breed of {node.name}."
                        self.add_goal(desc, "property_gap", node.name, {"property": "breed"})
                    if not has_age:
                        desc = f"Find out the age of {node.name}."
                        self.add_goal(desc, "property_gap", node.name, {"property": "age"})

    def check_resolutions(self, graph: KnowledgeGraph):
        """Inspect the graph and mark resolved goals as resolved."""
        for g in list(self._goals.values()):
            if g.status != "active":
                continue
            
            # Conflict Resolution goal
            if g.goal_type == "conflict_resolution":
                nodes = graph.get_node_by_name(g.target_node)
                if not nodes:
                    self.resolve_goal(g.id)
                    continue
                node = nodes[0]
                rel = g.metadata.get("relation")
                # Check outbound edges for this relation
                targets = []
                for target_id, edata in graph.get_outbound_edges(node.id):
                    if edata.get("relation_type") == rel:
                        targets.append((target_id, edata.get("confidence", 1.0)))
                
                # If only 1 target left, or if one target's confidence is dramatically higher (e.g. > 0.8) while others are very low (e.g. < 0.1)
                if len(targets) <= 1:
                    self.resolve_goal(g.id)
                else:
                    sorted_targets = sorted(targets, key=lambda x: -x[1])
                    if sorted_targets[0][1] >= 0.8 and sorted_targets[1][1] <= 0.15:
                        self.resolve_goal(g.id)

            # Confidence Boosting goal
            elif g.goal_type == "confidence_boosting":
                nodes = graph.get_node_by_name(g.target_node)
                if not nodes or nodes[0].confidence >= 0.5:
                    self.resolve_goal(g.id)

            # Property Gap goal
            elif g.goal_type == "property_gap":
                nodes = graph.get_node_by_name(g.target_node)
                if not nodes:
                    self.resolve_goal(g.id)
                    continue
                node = nodes[0]
                prop = g.metadata.get("property")
                
                # Check if property is now filled
                has_prop = False
                for tid, ed in graph.get_outbound_edges(node.id):
                    t_node = graph.get_node(tid)
                    if t_node:
                        t_name = t_node.name.lower()
                        if prop == "breed":
                            if ed.get("relation_type") == "is_a" and t_name not in ("dog", "cat", "pet", "animal", "entity"):
                                has_prop = True
                            if "breed" in t_name or ed.get("relation_type") == "breed":
                                has_prop = True
                        elif prop == "age":
                            if "age" in t_name or "year" in t_name or ed.get("relation_type") == "age":
                                has_prop = True
                
                if has_prop:
                    self.resolve_goal(g.id)
