"""
Deterministic Inference Engine.

Derives new facts from existing graph relationships using hard-coded logical rules.
Derived facts are NOT written to the graph — they are injected into the evidence
packet at query time so the prediction engine can reason with them.

Rule set
--------
1. Transitive is_a
   A is_a B,  B is_a C          =>  A is_a C
   e.g.  Travis is_a human, human is_a person  =>  Travis is_a person

2. Attribute inheritance
   A is_a B,  B attribute X     =>  A attribute X
   e.g.  Chance is_a dog, dog attribute four-legged  =>  Chance attribute four-legged

3. has_a inheritance
   A is_a B,  B has_a X         =>  A has_a X
   e.g.  Chance is_a dog, dog has_a tail  =>  Chance has_a tail

4. Synonym propagation
   A synonym_of B,  B is_a C    =>  A is_a C

5. Ownership responsibility
   A owns B,  B requires C      =>  A responsible_for C
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .knowledge_graph import KnowledgeGraph
    from .models import RetrievedNote

# Relations that propagate attributes upward through the taxonomy
_INHERITANCE_RELS = frozenset({"is_a", "instance_of", "derived_from"})

# Relations that are inherited by child nodes
_INHERITABLE_RELS = frozenset({"attribute", "has_a", "lives_in", "located_in", "origin"})

# Maximum depth for transitive closure traversal
_MAX_DEPTH = 5


@dataclass
class DerivedFact:
    """A fact derived by inference, not directly stored in the graph."""
    subject: str          # name of the subject node
    predicate: str        # relation type
    object: str           # name of the object node / value
    confidence: float     # product of confidences along the inference chain
    rule: str             # which rule produced this fact
    chain: list[str] = field(default_factory=list)   # human-readable proof steps

    def to_context_line(self) -> str:
        return f"[Derived] {self.subject} --{self.predicate}--> {self.object} ({self.confidence*100:.0f}% via {self.rule})"

    def to_inference_step(self) -> str:
        chain_str = " → ".join(self.chain) if self.chain else "direct"
        return f"[Inference:{self.rule}] {self.subject} --{self.predicate}--> {self.object} ({chain_str})"


class InferenceEngine:
    """
    Runs deterministic inference rules over the knowledge graph.
    Call derive() at query time with the relevant nodes.
    """

    def derive(
        self,
        graph: "KnowledgeGraph",
        relevant_nodes: "list[RetrievedNote]",
    ) -> list[DerivedFact]:
        """
        Run all inference rules over the given set of nodes.
        Returns a de-duplicated list of DerivedFact objects.
        """
        seen: set[tuple[str, str, str]] = set()
        results: list[DerivedFact] = []

        node_ids = [r.node.id for r in relevant_nodes if r.node]

        for nid in node_ids:
            node = graph.get_node(nid)
            if not node:
                continue

            # Rule 1 + 2 + 3: walk IS-A chain
            for fact in self._transitive_is_a(graph, node.name, nid, 1.0, [], depth=0):
                key = (fact.subject, fact.predicate, fact.object)
                if key not in seen:
                    seen.add(key)
                    results.append(fact)

            # Rule 4: synonym propagation
            for fact in self._synonym_propagation(graph, node.name, nid, 1.0):
                key = (fact.subject, fact.predicate, fact.object)
                if key not in seen:
                    seen.add(key)
                    results.append(fact)

        # Rule 5: ownership responsibility (scan all relevant nodes)
        for fact in self._ownership_responsibility(graph, node_ids):
            key = (fact.subject, fact.predicate, fact.object)
            if key not in seen:
                seen.add(key)
                results.append(fact)

        # Rule 6: inverse ownership & pet rules
        for fact in self._inverse_ownership_and_pet_rules(graph, node_ids):
            key = (fact.subject, fact.predicate, fact.object)
            if key not in seen:
                seen.add(key)
                results.append(fact)

        # Rule 7: transitive ownership category inheritance (e.g. Travis owns dog/pet)
        for fact in self._transitive_ownership_inheritance(graph, node_ids):
            key = (fact.subject, fact.predicate, fact.object)
            if key not in seen:
                seen.add(key)
                results.append(fact)

        return results

    # ── Rule implementations ──────────────────────────────────────────────────

    def _transitive_ownership_inheritance(
        self,
        graph: "KnowledgeGraph",
        node_ids: list[str],
    ) -> list[DerivedFact]:
        results: list[DerivedFact] = []
        for nid in node_ids:
            node = graph.get_node(nid)
            if not node:
                continue
            for owned_id, edata in graph.get_outbound_edges(nid):
                if edata.get("relation_type") != "owns":
                    continue
                own_conf = float(edata.get("confidence", 1.0))
                owned_node = graph.get_node(owned_id)
                if not owned_node:
                    continue
                
                visited = {owned_id}
                queue = [(owned_id, own_conf, [f"{node.name} owns {owned_node.name}"])]
                while queue:
                    curr_id, curr_conf, curr_chain = queue.pop(0)
                    curr_node = graph.get_node(curr_id)
                    if not curr_node:
                        continue
                    
                    if curr_id != owned_id:
                        results.append(DerivedFact(
                            subject=node.name,
                            predicate="owns",
                            object=curr_node.name,
                            confidence=round(curr_conf, 3),
                            rule="owns_inheritance",
                            chain=curr_chain[:]
                        ))
                    
                    for target_id, edge in graph.get_outbound_edges(curr_id):
                        rel = edge.get("relation_type", "")
                        if rel in _INHERITANCE_RELS:
                            if target_id not in visited:
                                visited.add(target_id)
                                edge_conf = float(edge.get("confidence", 1.0))
                                combined_conf = curr_conf * edge_conf
                                target_node = graph.get_node(target_id)
                                if target_node:
                                    step_desc = f"{curr_node.name} is {target_node.name}"
                                    queue.append((target_id, combined_conf, curr_chain + [step_desc]))
                                    
        return results

    def _inherits_category(self, graph: "KnowledgeGraph", node_id: str, category: str) -> bool:
        visited = {node_id}
        queue = [node_id]
        while queue:
            curr = queue.pop(0)
            curr_node = graph.get_node(curr)
            if curr_node and curr_node.name.lower() == category.lower():
                return True
            for target_id, edata in graph.get_outbound_edges(curr):
                if edata.get("relation_type") in _INHERITANCE_RELS:
                    if target_id not in visited:
                        visited.add(target_id)
                        queue.append(target_id)
        return False

    def _inverse_ownership_and_pet_rules(
        self,
        graph: "KnowledgeGraph",
        node_ids: list[str],
    ) -> list[DerivedFact]:
        results: list[DerivedFact] = []
        for nid in node_ids:
            node = graph.get_node(nid)
            if not node:
                continue
            for target_id, edata in graph.get_outbound_edges(nid):
                rel = edata.get("relation_type", "")
                edge_conf = float(edata.get("confidence", 1.0))
                target_node = graph.get_node(target_id)
                if not target_node:
                    continue
                
                # Rule: A belongs_to B  =>  B owns A
                if rel in ("belongs_to", "belongs_to_user"):
                    results.append(DerivedFact(
                        subject=target_node.name,
                        predicate="owns",
                        object=node.name,
                        confidence=edge_conf,
                        rule="inverse_ownership",
                        chain=[f"{node.name} --{rel}--> {target_node.name}"],
                    ))
                    # If A is a pet/dog/cat, infer A pet_of B
                    if self._inherits_category(graph, nid, "pet") or self._inherits_category(graph, nid, "dog") or self._inherits_category(graph, nid, "cat"):
                        results.append(DerivedFact(
                            subject=node.name,
                            predicate="pet_of",
                            object=target_node.name,
                            confidence=edge_conf,
                            rule="pet_ownership",
                            chain=[f"{node.name} --{rel}--> {target_node.name}", f"{node.name} inherits pet/dog/cat"],
                        ))

                # Rule: B owns A  =>  A belongs_to B
                elif rel == "owns":
                    results.append(DerivedFact(
                        subject=target_node.name,
                        predicate="belongs_to",
                        object=node.name,
                        confidence=edge_conf,
                        rule="inverse_ownership",
                        chain=[f"{node.name} --owns--> {target_node.name}"],
                    ))
                    # If A is a pet/dog/cat, infer A pet_of B
                    if self._inherits_category(graph, target_id, "pet") or self._inherits_category(graph, target_id, "dog") or self._inherits_category(graph, target_id, "cat"):
                        results.append(DerivedFact(
                            subject=target_node.name,
                            predicate="pet_of",
                            object=node.name,
                            confidence=edge_conf,
                            rule="pet_ownership",
                            chain=[f"{node.name} --owns--> {target_node.name}", f"{target_node.name} inherits pet/dog/cat"],
                        ))
        return results

    def _transitive_is_a(
        self,
        graph: "KnowledgeGraph",
        origin_name: str,
        current_id: str,
        path_conf: float,
        chain: list[str],
        depth: int,
    ) -> list[DerivedFact]:
        """
        Walk IS-A edges upward from current_id.
        For each parent B found, derive:
          - origin_name is_a B   (transitive, Rule 1)
          - origin_name attribute X   for each attribute of B (Rule 2)
          - origin_name has_a X       for each has_a of B (Rule 3)
        """
        if depth >= _MAX_DEPTH:
            return []

        results: list[DerivedFact] = []
        current_node = graph.get_node(current_id)
        if not current_node:
            return results

        for target_id, edata in graph.get_outbound_edges(current_id):
            rel = edata.get("relation_type", "")
            if rel not in _INHERITANCE_RELS:
                continue

            edge_conf = float(edata.get("confidence", 1.0))
            combined = path_conf * edge_conf
            if combined < 0.2:
                continue

            parent = graph.get_node(target_id)
            if not parent:
                continue

            new_chain = chain + [f"{current_node.name} --{rel}--> {parent.name}"]

            # Rule 1: transitive is_a (only add if not trivially direct)
            if depth > 0 or len(chain) > 0:
                results.append(DerivedFact(
                    subject=origin_name,
                    predicate="is_a",
                    object=parent.name,
                    confidence=round(combined, 3),
                    rule="transitive_is_a",
                    chain=new_chain[:],
                ))

            # Rule 2 & 3: inherit attributes and has_a from parent
            for inh_target_id, inh_edata in graph.get_outbound_edges(target_id):
                inh_rel = inh_edata.get("relation_type", "")
                if inh_rel not in _INHERITABLE_RELS:
                    continue
                inh_conf = float(inh_edata.get("confidence", 1.0))
                total_conf = combined * inh_conf
                if total_conf < 0.2:
                    continue
                inh_target = graph.get_node(inh_target_id)
                if not inh_target:
                    continue
                results.append(DerivedFact(
                    subject=origin_name,
                    predicate=inh_rel,
                    object=inh_target.name,
                    confidence=round(total_conf, 3),
                    rule="attribute_inheritance",
                    chain=new_chain + [f"{parent.name} --{inh_rel}--> {inh_target.name}"],
                ))

                # Category Expectation Rule: A is_a B, B attribute/has_a C => A likely_experiences C
                if inh_rel in ("attribute", "has_a"):
                    results.append(DerivedFact(
                        subject=origin_name,
                        predicate="likely_experiences",
                        object=inh_target.name,
                        confidence=round(total_conf, 3),
                        rule="category_expectation",
                        chain=new_chain + [f"{parent.name} --{inh_rel}--> {inh_target.name}"],
                    ))

            # Recurse up the taxonomy
            results.extend(
                self._transitive_is_a(graph, origin_name, target_id, combined, new_chain, depth + 1)
            )

        return results

    def _synonym_propagation(
        self,
        graph: "KnowledgeGraph",
        origin_name: str,
        node_id: str,
        path_conf: float,
    ) -> list[DerivedFact]:
        """
        Rule 4: A synonym_of B, B is_a C  =>  A is_a C
        """
        results: list[DerivedFact] = []
        for target_id, edata in graph.get_outbound_edges(node_id):
            if edata.get("relation_type") != "synonym_of":
                continue
            edge_conf = float(edata.get("confidence", 1.0))
            combined = path_conf * edge_conf
            synonym_node = graph.get_node(target_id)
            if not synonym_node:
                continue
            # Now inherit is_a edges from the synonym
            for parent_id, parent_edata in graph.get_outbound_edges(target_id):
                parent_rel = parent_edata.get("relation_type", "")
                if parent_rel not in _INHERITANCE_RELS:
                    continue
                p_conf = float(parent_edata.get("confidence", 1.0))
                total = combined * p_conf
                if total < 0.2:
                    continue
                parent_node = graph.get_node(parent_id)
                if not parent_node:
                    continue
                results.append(DerivedFact(
                    subject=origin_name,
                    predicate="is_a",
                    object=parent_node.name,
                    confidence=round(total, 3),
                    rule="synonym_propagation",
                    chain=[
                        f"{origin_name} synonym_of {synonym_node.name}",
                        f"{synonym_node.name} --{parent_rel}--> {parent_node.name}",
                    ],
                ))
        return results

    def _ownership_responsibility(
        self,
        graph: "KnowledgeGraph",
        node_ids: list[str],
    ) -> list[DerivedFact]:
        """
        Rule 5: A owns B, B requires C  =>  A responsible_for C
        """
        results: list[DerivedFact] = []
        for nid in node_ids:
            node = graph.get_node(nid)
            if not node:
                continue
            for owned_id, edata in graph.get_outbound_edges(nid):
                if edata.get("relation_type") != "owns":
                    continue
                own_conf = float(edata.get("confidence", 1.0))
                owned = graph.get_node(owned_id)
                if not owned:
                    continue
                for req_id, req_edata in graph.get_outbound_edges(owned_id):
                    if req_edata.get("relation_type") != "requires":
                        continue
                    req_conf = float(req_edata.get("confidence", 1.0))
                    req_node = graph.get_node(req_id)
                    if not req_node:
                        continue
                    results.append(DerivedFact(
                        subject=node.name,
                        predicate="responsible_for",
                        object=req_node.name,
                        confidence=round(own_conf * req_conf, 3),
                        rule="ownership_responsibility",
                        chain=[
                            f"{node.name} owns {owned.name}",
                            f"{owned.name} requires {req_node.name}",
                        ],
                    ))
        return results

    def build_inference_context(self, facts: list[DerivedFact]) -> str:
        """Build a context block from derived facts to inject into the evidence packet."""
        if not facts:
            return ""
        lines = ["=== DERIVED INFERENCES ==="]
        for f in facts:
            lines.append(f.to_context_line())
        return "\n".join(lines)

    def build_inference_chain_entries(self, facts: list[DerivedFact]) -> list[str]:
        """Build inference_chain list entries for UI display."""
        return [f.to_inference_step() for f in facts]
