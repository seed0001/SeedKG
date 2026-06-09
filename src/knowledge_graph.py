"""
In-memory knowledge graph built on NetworkX.
Wraps a DiGraph with typed node/edge objects and rich query operations.
"""
from __future__ import annotations
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Optional

import networkx as nx

from .models import KnowledgeNode, KnowledgeEdge, NodeType


# Relationship types that imply inheritance / category membership
INHERITANCE_RELATIONS = frozenset({"is_a", "instance_of", "part_of", "derived_from"})


class KnowledgeGraph:
    def __init__(self):
        self.graph: nx.DiGraph = nx.DiGraph()
        self._nodes: dict[str, KnowledgeNode] = {}
        self._name_index: dict[str, list[str]] = defaultdict(list)
        self._tag_index: dict[str, list[str]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Load / reset
    # ------------------------------------------------------------------

    def load(self, nodes: list[KnowledgeNode], edges: list[KnowledgeEdge]):
        self.graph.clear()
        self._nodes.clear()
        self._name_index.clear()
        self._tag_index.clear()
        for node in nodes:
            self.add_node(node)
        for edge in edges:
            self.add_edge(edge)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_node(self, node: KnowledgeNode):
        self._nodes[node.id] = node
        self.graph.add_node(node.id, name=node.name, type=node.node_type.value,
                            confidence=node.confidence)
        self._name_index[node.name.lower()].append(node.id)
        for tag in node.tags:
            self._tag_index[tag.lower()].append(node.id)

    def update_node(self, node: KnowledgeNode):
        """Replace node data in-place (graph topology unchanged)."""
        if node.id in self.graph:
            nx.set_node_attributes(self.graph, {
                node.id: {"name": node.name, "type": node.node_type.value,
                          "confidence": node.confidence}
            })
        self._nodes[node.id] = node

    def rename_node(self, node_id: str, old_name: str, new_name: str):
        """Rename a node and update the name index."""
        if node_id in self.graph:
            nx.set_node_attributes(self.graph, {node_id: {"name": new_name}})
        node = self._nodes.get(node_id)
        if node:
            node.name = new_name
        
        # Update name index
        old_key = old_name.lower()
        new_key = new_name.lower()
        if old_key in self._name_index and node_id in self._name_index[old_key]:
            self._name_index[old_key].remove(node_id)
        if node_id not in self._name_index[new_key]:
            self._name_index[new_key].append(node_id)

    def add_edge(self, edge: KnowledgeEdge):
        if edge.source_id not in self._nodes or edge.target_id not in self._nodes:
            return
        # Guard: DiGraph only stores one edge per (u, v) pair.
        # Never let an untyped wikilink overwrite an explicit typed edge —
        # typed edges carry semantic meaning that must be preserved for
        # inference (is_a, owns, located_in, …).
        if self.graph.has_edge(edge.source_id, edge.target_id):
            existing_rel = self.graph[edge.source_id][edge.target_id].get("relation_type", "")
            incoming_is_untyped = (edge.relation_type == "related_to" and edge.source == "wikilink")
            existing_is_typed = existing_rel != "related_to"
            if incoming_is_untyped and existing_is_typed:
                return   # keep the typed edge
        self.graph.add_edge(
            edge.source_id, edge.target_id,
            relation_type=edge.relation_type,
            confidence=edge.confidence,
            source=edge.source,
            created_at=edge.created_at,
            metadata=edge.metadata or {},
        )

    def remove_node(self, node_id: str):
        node = self._nodes.pop(node_id, None)
        if node:
            for name_key, ids in self._name_index.items():
                if node_id in ids:
                    ids.remove(node_id)
            for tag_key, ids in self._tag_index.items():
                if node_id in ids:
                    ids.remove(node_id)
        if node_id in self.graph:
            self.graph.remove_node(node_id)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> Optional[KnowledgeNode]:
        return self._nodes.get(node_id)

    def get_node_by_name(self, name: str) -> list[KnowledgeNode]:
        ids = self._name_index.get(name.lower(), [])
        return [self._nodes[i] for i in ids if i in self._nodes]

    def get_nodes_by_tag(self, tag: str) -> list[KnowledgeNode]:
        ids = self._tag_index.get(tag.lower(), [])
        return [self._nodes[i] for i in ids if i in self._nodes]

    def get_outbound_edges(self, node_id: str) -> list[tuple[str, dict]]:
        """Returns [(target_id, edge_attrs), ...]"""
        if node_id not in self.graph:
            return []
        return [(t, self.graph[node_id][t]) for t in self.graph.successors(node_id)]

    def get_inbound_edges(self, node_id: str) -> list[tuple[str, dict]]:
        """Returns [(source_id, edge_attrs), ...]"""
        if node_id not in self.graph:
            return []
        return [(s, self.graph[s][node_id]) for s in self.graph.predecessors(node_id)]

    # ------------------------------------------------------------------
    # Graph traversal
    # ------------------------------------------------------------------

    def bfs_expand(
        self,
        seed_ids: list[str],
        max_depth: int = 2,
        min_confidence: float = 0.4,
    ) -> dict[str, tuple[int, float, list[tuple[str, str, str, str]]]]:
        """
        BFS from seed nodes in both directions.
        Returns: {node_id: (depth, path_confidence, path_steps)}
        path_steps: [(from_name, to_name, relation_type, direction), ...]
        """
        visited: dict[str, tuple[int, float, list]] = {sid: (0, 1.0, []) for sid in seed_ids}
        queue: list[tuple[str, int, float, list]] = [
            (sid, 0, 1.0, []) for sid in seed_ids
        ]

        while queue:
            current_id, depth, path_conf, path = queue.pop(0)
            if depth >= max_depth:
                continue

            neighbors: list[tuple[str, dict, str]] = []
            for t_id, edata in self.get_outbound_edges(current_id):
                neighbors.append((t_id, edata, "outbound"))
            for s_id, edata in self.get_inbound_edges(current_id):
                neighbors.append((s_id, edata, "inbound"))

            for neighbor_id, edata, direction in neighbors:
                edge_conf = float(edata.get("confidence", 1.0))
                combined_conf = path_conf * edge_conf
                if combined_conf < min_confidence:
                    continue

                current_node = self._nodes.get(current_id)
                neighbor_node = self._nodes.get(neighbor_id)
                if not current_node or not neighbor_node:
                    continue

                if direction == "outbound":
                    step = (current_node.name, neighbor_node.name,
                            edata.get("relation_type", "related_to"), "outbound")
                else:
                    step = (neighbor_node.name, current_node.name,
                            edata.get("relation_type", "related_to"), "inbound")

                new_path = path + [step]
                prev = visited.get(neighbor_id)
                if prev is None or prev[1] < combined_conf:
                    visited[neighbor_id] = (depth + 1, combined_conf, new_path)
                    queue.append((neighbor_id, depth + 1, combined_conf, new_path))

        # Exclude seeds from result
        for sid in seed_ids:
            visited.pop(sid, None)
        return visited

    def infer_properties(
        self, node_id: str
    ) -> list[tuple[str, str, float]]:
        """
        Walk IS-A / INSTANCE-OF / PART-OF chains upward to collect inherited categories.
        Returns [(relation_type, parent_name, path_confidence), ...]
        """
        inferences: list[tuple[str, str, float]] = []
        visited: set[str] = set()
        queue: list[tuple[str, float]] = [(node_id, 1.0)]

        while queue:
            current_id, conf = queue.pop(0)
            if current_id in visited:
                continue
            visited.add(current_id)

            for target_id, edata in self.get_outbound_edges(current_id):
                rel = edata.get("relation_type", "")
                if rel in INHERITANCE_RELATIONS:
                    edge_conf = float(edata.get("confidence", 1.0))
                    combined = conf * edge_conf
                    target_node = self._nodes.get(target_id)
                    if target_node:
                        inferences.append((rel, target_node.name, combined))
                        queue.append((target_id, combined))

        return inferences

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def find_contradictions(self) -> list[tuple[str, str, str]]:
        results = []
        for u, v, data in self.graph.edges(data=True):
            if data.get("relation_type") == "contradicts":
                nu = self._nodes.get(u)
                nv = self._nodes.get(v)
                if nu and nv:
                    results.append((nu.name, nv.name, data.get("source", "")))
        return results

    def find_similar_names(self, threshold: float = 0.85) -> list[tuple[str, str, float]]:
        items = [(nid, n.name) for nid, n in self._nodes.items()]
        similar = []
        for i, (id1, name1) in enumerate(items):
            for id2, name2 in items[i + 1:]:
                ratio = SequenceMatcher(None, name1.lower(), name2.lower()).ratio()
                if ratio >= threshold:
                    similar.append((name1, name2, ratio))
        return similar

    def find_nodes_by_type(self, node_type: NodeType) -> list[KnowledgeNode]:
        return [n for n in self._nodes.values() if n.node_type == node_type]

    def get_all_nodes(self) -> list[KnowledgeNode]:
        return list(self._nodes.values())

    def stats(self) -> dict:
        type_counts: dict[str, int] = defaultdict(int)
        for node in self._nodes.values():
            type_counts[node.node_type.value] += 1
        return {
            "total_nodes": len(self._nodes),
            "total_edges": self.graph.number_of_edges(),
            "node_types": dict(type_counts),
            "is_dag": nx.is_directed_acyclic_graph(self.graph),
        }
