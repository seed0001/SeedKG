"""
Evidence packet builder.
Assembles every piece of retrieved and inferred information into a single,
fully-inspectable EvidencePacket before it is handed to the prediction engine.
The packet is the canonical answer to: "What information shaped this response?"
"""
from __future__ import annotations

from .models import RetrievedNote, TraversalStep, EvidencePacket
from .knowledge_graph import KnowledgeGraph


class EvidenceBuilder:
    def __init__(self, graph: KnowledgeGraph):
        self.graph = graph

    def build(
        self,
        query: str,
        query_concepts: list[str],
        seed_notes: list[RetrievedNote],
        expanded_notes: list[RetrievedNote],
        traversal_steps: list[TraversalStep],
    ) -> EvidencePacket:
        seed_node_names = [r.node.name for r in seed_notes]
        all_notes = self._deduplicate(seed_notes + expanded_notes)

        # Ensure all direct edges between any retrieved nodes are present in traversal_steps
        retrieved_ids = {r.node.id for r in all_notes}
        existing_step_keys = {
            (step.from_node_name, step.to_node_name, step.relation_type)
            for step in traversal_steps
        }

        merged_traversal_steps = list(traversal_steps)
        for r in all_notes:
            node = r.node
            for target_id, edge in self.graph.get_outbound_edges(node.id):
                if target_id in retrieved_ids:
                    target_node = self.graph.get_node(target_id)
                    if target_node:
                        step_key = (node.name, target_node.name, edge.get("relation_type", "related_to"))
                        if step_key not in existing_step_keys:
                            existing_step_keys.add(step_key)
                            merged_traversal_steps.append(TraversalStep(
                                from_node_name=node.name,
                                to_node_name=target_node.name,
                                relation_type=edge.get("relation_type", "related_to"),
                                direction="outbound",
                                confidence=edge.get("confidence", 1.0)
                            ))

        inference_chain = self._build_inference_chain(seed_notes, merged_traversal_steps)
        confidence_scores = {
            r.node.name: round(r.score * r.node.confidence, 4)
            for r in all_notes
        }
        supporting_context = self._build_context_text(all_notes)
        belief_context = self._build_belief_competition_context(all_notes)
        if belief_context:
            supporting_context += belief_context
        evidence_confidence, confidence_mode = self._compute_confidence_mode(seed_notes)

        return EvidencePacket(
            query=query,
            query_concepts=query_concepts,
            seed_nodes=seed_node_names,
            retrieved_notes=all_notes,
            traversal_steps=merged_traversal_steps,
            inference_chain=inference_chain,
            confidence_scores=confidence_scores,
            supporting_context=supporting_context,
            evidence_confidence=round(evidence_confidence, 4),
            confidence_mode=confidence_mode,
        )

    @staticmethod
    def _compute_confidence_mode(seed_notes: list[RetrievedNote]) -> tuple[float, str]:
        """
        Derive an overall confidence level from the directly-retrieved seed nodes.

        Uses node.confidence (how certain the graph is about the fact) rather than
        the retrieval score (which reflects query relevance, not knowledge quality).

        Returns (average_confidence, mode_string).
        """
        if not seed_notes:
            return 0.0, "low_confidence"
        avg = sum(r.node.confidence for r in seed_notes) / len(seed_notes)
        if avg >= 0.7:
            mode = "high_confidence"
        elif avg >= 0.3:
            mode = "partial_confidence"
        else:
            mode = "low_confidence"
        return avg, mode

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _deduplicate(self, notes: list[RetrievedNote]) -> list[RetrievedNote]:
        """Higher-scored occurrence wins; seed notes (hops=0) take priority."""
        seen: set[str] = set()
        # Sort so seed notes appear first, then by score desc
        ordered = sorted(notes, key=lambda r: (r.distance_from_seed, -r.score))
        result = []
        for note in ordered:
            if note.node.id not in seen:
                seen.add(note.node.id)
                result.append(note)
        return result

    def _build_inference_chain(
        self,
        seed_notes: list[RetrievedNote],
        traversal_steps: list[TraversalStep],
    ) -> list[str]:
        """
        Build a human-readable audit trail of every reasoning step.
        Developers can read this to understand exactly what the system
        "thought" before producing the response.
        """
        chain: list[str] = []

        for r in seed_notes:
            node = r.node
            chain.append(
                f"[Direct retrieval] '{node.name}' ({node.node_type.value}) "
                f"via {r.retrieval_method} — {r.retrieval_reason}"
            )
            # Append inherited IS-A inferences
            inferences = self.graph.infer_properties(node.id)
            for rel_type, parent_name, conf in inferences:
                chain.append(
                    f"[Inheritance] '{node.name}' --{rel_type}--> '{parent_name}' "
                    f"(confidence: {conf:.2f})"
                )

        if traversal_steps:
            chain.append("[Graph traversal path:]")
            for step in traversal_steps[:15]:
                arrow = "-->" if step.direction == "outbound" else "<--"
                chain.append(
                    f"  '{step.from_node_name}' {arrow}[{step.relation_type}] "
                    f"'{step.to_node_name}' (conf: {step.confidence:.2f})"
                )

        return chain

    def _build_context_text(self, notes: list[RetrievedNote]) -> str:
        """Assemble all retrieved notes into a single context block for the prediction engine."""
        if not notes:
            return ""
        sections = []
        for r in notes:
            n = r.node
            header = (
                f"### {n.name}  "
                f"[{n.node_type.value} | confidence: {n.confidence:.2f} | "
                f"retrieved by: {r.retrieval_method} | hops: {r.distance_from_seed}]"
            )
            tags_line = f"Tags: {', '.join(n.tags)}" if n.tags else ""
            source_line = f"Source: {n.source}"
            body = n.content.strip()[:800]  # cap per-note length
            sections.append("\n".join(filter(None, [header, tags_line, source_line, "", body])))
        return "\n\n---\n\n".join(sections)

    def _build_belief_competition_context(self, notes: list[RetrievedNote]) -> str:
        from collections import defaultdict
        sections = []
        seen_subj_rel = set()
        
        for r in notes:
            node = r.node
            edges_by_rel = defaultdict(list)
            for target_id, edata in self.graph.get_outbound_edges(node.id):
                rel = edata.get("relation_type")
                if rel and rel not in ("related_to", "mentions"):
                    edges_by_rel[rel].append((target_id, edata))
                    
            for rel, target_list in edges_by_rel.items():
                if len(target_list) > 1:
                    key = (node.name.lower(), rel.lower())
                    if key in seen_subj_rel:
                        continue
                    seen_subj_rel.add(key)
                    
                    sec_lines = [f"### Belief Competition for {node.name}'s {rel}:"]
                    for target_id, edata in target_list:
                        target_node = self.graph.get_node(target_id)
                        target_name = target_node.name if target_node else target_id
                        conf = edata.get("confidence", 1.0)
                        sec_lines.append(f"- Option: {target_name} (Confidence: {conf:.0%})")
                        
                        metadata = edata.get("metadata", {})
                        supp = metadata.get("supporting_observations", [])
                        opp = metadata.get("opposing_observations", [])
                        
                        supp_names = []
                        for o_id in supp:
                            o_node = self.graph.get_node(o_id)
                            if o_node:
                                clean_name = o_node.name.replace("Observation: ", "").strip()
                                supp_names.append(f'"{clean_name}"')
                        if supp_names:
                            sec_lines.append(f"  * Supported by: {', '.join(supp_names)}")
                            
                        opp_names = []
                        for o_id in opp:
                            o_node = self.graph.get_node(o_id)
                            if o_node:
                                clean_name = o_node.name.replace("Observation: ", "").strip()
                                opp_names.append(f'"{clean_name}"')
                        if opp_names:
                            sec_lines.append(f"  * Opposed by: {', '.join(opp_names)}")
                            
                    sections.append("\n".join(sec_lines))
                    
        if sections:
            return "\n\n== BELIEF COMPETITION HISTORY ==\n\n" + "\n\n".join(sections)
        return ""
