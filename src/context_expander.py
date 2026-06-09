"""
Context expansion engine.
Starting from the directly-retrieved seed nodes, follows graph relationships
outward (and inward) to discover related knowledge the query did not explicitly
name. Every traversal step is recorded so the developer can inspect the path.
"""
from __future__ import annotations

from .models import RetrievedNote, TraversalStep
from .knowledge_graph import KnowledgeGraph


class ContextExpander:
    def __init__(self, graph: KnowledgeGraph):
        self.graph = graph

    def expand(
        self,
        seed_notes: list[RetrievedNote],
        max_depth: int = 2,
        min_confidence: float = 0.35,
        max_expanded: int = 20,
    ) -> tuple[list[RetrievedNote], list[TraversalStep]]:
        """
        BFS from seed nodes into the knowledge graph.

        Returns:
            expanded_notes  — newly discovered nodes (not in seed_notes)
            traversal_steps — every edge traversed, in order
        """
        if not seed_notes:
            return [], []

        seed_ids = [r.node.id for r in seed_notes]
        expansion_map = self.graph.bfs_expand(seed_ids, max_depth, min_confidence)

        # Collect unique traversal steps across all paths
        seen_steps: set[tuple[str, str, str]] = set()
        traversal_steps: list[TraversalStep] = []

        expanded_notes: list[RetrievedNote] = []

        for node_id, (depth, conf, path) in sorted(
            expansion_map.items(), key=lambda x: (-x[1][1], x[1][0])
        ):
            if len(expanded_notes) >= max_expanded:
                break

            node = self.graph.get_node(node_id)
            if not node:
                continue

            # Record the traversal path for this node
            for from_name, to_name, rel_type, direction in path:
                step_key = (from_name, to_name, rel_type)
                if step_key not in seen_steps:
                    seen_steps.add(step_key)
                    traversal_steps.append(TraversalStep(
                        from_node_name=from_name,
                        to_node_name=to_name,
                        relation_type=rel_type,
                        direction=direction,
                        confidence=round(conf, 4),
                    ))

            hops_str = "hop" if depth == 1 else "hops"
            reason = (
                f"Reached via {depth}-{hops_str} graph traversal "
                f"(path confidence: {conf:.2f})"
            )
            expanded_notes.append(RetrievedNote(
                node=node,
                score=round(conf, 4),
                retrieval_reason=reason,
                retrieval_method="relationship",
                distance_from_seed=depth,
            ))

        return expanded_notes, traversal_steps
