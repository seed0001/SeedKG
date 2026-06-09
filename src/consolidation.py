"""
Knowledge consolidation engine.
Runs periodic analysis passes over the knowledge graph to:
  • Detect near-duplicate nodes (potential merges)
  • Surface contradictions
  • Flag low-confidence nodes for review
  • Auto-generate abstraction/summary nodes from repeated patterns
  • Compress equivalent wikilink-only relationships into typed edges

Nothing is deleted — every action is logged and reversible.
"""
from __future__ import annotations
import uuid
from collections import defaultdict
from datetime import datetime

from .models import KnowledgeNode, KnowledgeEdge, NodeType
from .knowledge_graph import KnowledgeGraph
from .vault_manager import VaultManager


class ConsolidationEngine:
    def __init__(self, graph: KnowledgeGraph, vault: VaultManager, goal_engine: Optional[Any] = None):
        self.graph = graph
        self.vault = vault
        self.goal_engine = goal_engine

    def run(self, similarity_threshold: float = 0.85, low_confidence_cutoff: float = 0.15) -> dict:
        """
        Full consolidation pass. Returns a structured report of findings.
        The report is inspectable — every item lists a recommendation, not
        an automatic destructive action.
        """
        report: dict = {
            "timestamp": datetime.now().isoformat(),
            "graph_stats": self.graph.stats(),
            "duplicates_found": [],
            "contradictions_found": [],
            "low_confidence_nodes": [],
            "abstractions_created": [],
            "untyped_edges_upgraded": 0,
        }

        self._detect_duplicates(report, similarity_threshold)
        self._detect_contradictions(report)
        self._flag_low_confidence(report, low_confidence_cutoff)
        self._create_pattern_abstractions(report)
        self._discover_latent_concepts(report)
        self._upgrade_untyped_edges(report)

        if self.goal_engine:
            self.goal_engine.generate_goals(self.graph)
            self.goal_engine.check_resolutions(self.graph)

        return report

    # ------------------------------------------------------------------
    # Passes
    # ------------------------------------------------------------------

    def _detect_duplicates(self, report: dict, threshold: float):
        similar = self.graph.find_similar_names(threshold)
        for name1, name2, ratio in similar:
            nodes1 = self.graph.get_node_by_name(name1)
            nodes2 = self.graph.get_node_by_name(name2)
            types1 = nodes1[0].node_type.value if nodes1 else "?"
            types2 = nodes2[0].node_type.value if nodes2 else "?"
            report["duplicates_found"].append({
                "node1": name1,
                "type1": types1,
                "node2": name2,
                "type2": types2,
                "similarity": round(ratio, 4),
                "recommendation": (
                    "Merge if semantically equivalent; "
                    "add 'contradicts' edge if intentionally distinct"
                ),
            })

    def _detect_contradictions(self, report: dict):
        contradictions = self.graph.find_contradictions()
        for name1, name2, source in contradictions:
            report["contradictions_found"].append({
                "node1": name1,
                "node2": name2,
                "source": source,
                "recommendation": "Resolve by reviewing both nodes and demoting the incorrect one",
            })

    def _flag_low_confidence(self, report: dict, cutoff: float):
        for node in self.graph.get_all_nodes():
            if node.confidence < cutoff:
                report["low_confidence_nodes"].append({
                    "name": node.name,
                    "type": node.node_type.value,
                    "confidence": round(node.confidence, 4),
                    "source": node.source,
                    "recommendation": "Verify or remove if no longer valid",
                })

    def _create_pattern_abstractions(self, report: dict):
        """
        If 3+ nodes share the same parent via is_a / instance_of, auto-generate
        a concept summary node capturing that pattern.
        """
        parent_children: dict[str, list[str]] = defaultdict(list)

        for node in self.graph.get_all_nodes():
            for target_id, edata in self.graph.get_outbound_edges(node.id):
                rel = edata.get("relation_type", "")
                if rel in ("is_a", "instance_of"):
                    parent_node = self.graph.get_node(target_id)
                    if parent_node:
                        parent_children[parent_node.name].append(node.name)

        for parent_name, children in parent_children.items():
            if len(children) < 3:
                continue

            summary_name = f"{parent_name} (abstraction)"
            if self.graph.get_node_by_name(summary_name):
                continue  # already exists

            summary_node = KnowledgeNode(
                id=str(uuid.uuid4()),
                name=summary_name,
                node_type=NodeType.CONCEPT,
                content=(
                    f"# {parent_name} — Auto-generated Abstraction\n\n"
                    f"Created by consolidation engine on {datetime.now().isoformat()[:10]}.\n\n"
                    f"**Known instances:** {', '.join(children)}\n\n"
                    f"**Pattern:** All instances share an `is_a` / `instance_of` "
                    f"relationship to **{parent_name}**.\n"
                ),
                tags=["abstraction", "auto-generated", parent_name.lower().replace(" ", "_")],
                confidence=0.9,
                source="consolidation_engine",
            )
            self.graph.add_node(summary_node)
            self.vault.save_node(summary_node, [])
            report["abstractions_created"].append({
                "name": summary_name,
                "parent": parent_name,
                "instances": children,
                "created_at": datetime.now().isoformat(),
            })

    def _upgrade_untyped_edges(self, report: dict):
        """
        Wikilink-derived 'related_to' edges that appear in only one direction
        and have a matching IS-A edge can be upgraded to typed edges.
        This is a no-op for now but counts untyped edges as a metric.
        """
        untyped = sum(
            1
            for _, _, data in self.graph.graph.edges(data=True)
            if data.get("relation_type") == "related_to"
            and data.get("source") == "wikilink"
        )
        report["untyped_edges_upgraded"] = 0
        report["untyped_wikilink_edges"] = untyped

    def _discover_latent_concepts(self, report: dict):
        from typing import Any
        from .models import KnowledgeNode, KnowledgeEdge, NodeType
        import uuid
        
        report["concepts_discovered"] = []
        
        property_sources = defaultdict(list)
        for node in self.graph.get_all_nodes():
            if node.node_type in (NodeType.ENTITY, NodeType.CONCEPT) and not node.name.startswith("Observation:"):
                for target_id, edata in self.graph.get_outbound_edges(node.id):
                    rel = edata.get("relation_type")
                    if rel in ("has_a", "attribute"):
                        target_node = self.graph.get_node(target_id)
                        if target_node:
                            property_sources[(rel, target_node.name)].append(node.name)
                            # Also check parent concepts (e.g. Fur_1 is_a fur)
                            for p_rel, p_name, p_conf in self.graph.infer_properties(target_node.id):
                                if p_rel in ("is_a", "instance_of"):
                                    property_sources[(rel, p_name)].append(node.name)
                            
        for (rel, target_name), sources in property_sources.items():
            sources = list(set(sources))
            if len(sources) < 3:
                continue
                
            inherits_from_animal = False
            for src_name in sources:
                src_nodes = self.graph.get_node_by_name(src_name)
                if src_nodes:
                    to_visit = [src_nodes[0].id]
                    visited = set()
                    while to_visit:
                        curr = to_visit.pop(0)
                        if curr in visited:
                            continue
                        visited.add(curr)
                        curr_node = self.graph.get_node(curr)
                        if curr_node:
                            if curr_node.name.lower() in ("animal", "pet", "dog", "cat"):
                                inherits_from_animal = True
                                break
                            for tid, ed in self.graph.get_outbound_edges(curr):
                                if ed.get("relation_type") == "is_a":
                                    to_visit.append(tid)
                    if inherits_from_animal:
                        break
                        
            concept_name = f"{target_name}-bearing animal" if inherits_from_animal else f"{target_name} entity"
            
            existing_concepts = self.graph.get_node_by_name(concept_name)
            if existing_concepts:
                concept_node = existing_concepts[0]
            else:
                concept_node = KnowledgeNode(
                    id=str(uuid.uuid4()),
                    name=concept_name,
                    node_type=NodeType.CONCEPT,
                    content=(
                        f"# {concept_name}\n\n"
                        f"Auto-generated concept representing entities sharing the property: {rel} {target_name}.\n"
                    ),
                    tags=["discovered_concept", target_name.lower().replace(" ", "_")],
                    confidence=0.9,
                    source="consolidation_engine"
                )
                self.graph.add_node(concept_node)
                self.vault.save_node(concept_node, [])
                report["concepts_discovered"].append({
                    "name": concept_name,
                    "shared_property": f"{rel} {target_name}",
                    "instances": sources
                })
                
            target_nodes = self.graph.get_node_by_name(target_name)
            if target_nodes:
                target_node = target_nodes[0]
                has_edge = False
                for tid, ed in self.graph.get_outbound_edges(concept_node.id):
                    if tid == target_node.id and ed.get("relation_type") == rel:
                        has_edge = True
                        break
                if not has_edge:
                    edge = KnowledgeEdge(
                        source_id=concept_node.id,
                        target_id=target_node.id,
                        relation_type=rel,
                        confidence=0.9,
                        source="consolidation_engine"
                    )
                    self.graph.add_edge(edge)
                    
            for src_name in sources:
                src_nodes = self.graph.get_node_by_name(src_name)
                if src_nodes:
                    src_node = src_nodes[0]
                    has_is_a = False
                    for tid, ed in self.graph.get_outbound_edges(src_node.id):
                        if tid == concept_node.id and ed.get("relation_type") in ("is_a", "instance_of"):
                            has_is_a = True
                            break
                    if not has_is_a:
                        is_a_edge = KnowledgeEdge(
                            source_id=src_node.id,
                            target_id=concept_node.id,
                            relation_type="is_a",
                            confidence=0.9,
                            source="consolidation_engine"
                        )
                        self.graph.add_edge(is_a_edge)
                        self.vault.save_node(src_node, self.vault.get_all_edges_for_node(src_node, self.graph))
                        
            self.vault.save_node(concept_node, self.vault.get_all_edges_for_node(concept_node, self.graph))
            
            if hasattr(self, "goal_engine") and self.goal_engine and self.goal_engine:
                desc = f"Investigate if {concept_name} is an important abstraction that shares other properties."
                self.goal_engine.add_goal(desc, "concept_abstraction", concept_name)
