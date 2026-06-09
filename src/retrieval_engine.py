"""
Multi-strategy knowledge retrieval engine.
Searches the graph by:
  1. TF-IDF content scoring
  2. Name matching (exact and partial)
  3. Tag matching
All strategies contribute additive scores so a node matched by multiple
signals ranks higher. Every result carries a plain-English reason string.
"""
from __future__ import annotations
import math
import re
from collections import defaultdict

from .models import KnowledgeNode, RetrievedNote, QueryIntent, NodeType
from .knowledge_graph import KnowledgeGraph
from typing import Optional


STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "out", "off", "over",
    "under", "again", "then", "once", "it", "its", "this", "that", "these",
    "those", "i", "me", "my", "we", "our", "you", "your", "he", "she",
    "they", "them", "his", "her", "their", "what", "which", "who", "how",
    "when", "where", "why", "and", "but", "or", "if", "so", "because",
    "not", "no", "yes", "about", "tell", "know", "tell", "please",
})

SEMANTIC_EXPANSIONS: dict[str, list[str]] = {
    "create": ["build", "develop", "make", "programming", "coding", "deployment", "development", "software"],
    "creating": ["build", "develop", "make", "programming", "coding", "deployment", "development", "software"],
    "make": ["build", "develop", "create", "creating", "programming", "coding", "deployment", "development"],
    "build": ["create", "creating", "develop", "make", "programming", "coding", "deployment", "development"],
    "software": ["app", "application", "coding", "programming", "development", "program"],
    "application": ["app", "software", "coding", "programming", "development", "program"],
    "dog": ["pet", "animal", "canine", "companion"],
    "cat": ["pet", "animal", "feline", "companion"],
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r'\b[a-zA-Z]\w*\b', text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def compute_tf(tokens: list[str]) -> dict[str, float]:
    freq: dict[str, int] = defaultdict(int)
    for t in tokens:
        freq[t] += 1
    total = max(len(tokens), 1)
    return {t: c / total for t, c in freq.items()}


class RetrievalEngine:
    """
    Scores every node in the graph against a query and returns a ranked
    list of RetrievedNote objects with transparent scoring rationale.
    """

    def __init__(self, graph: KnowledgeGraph):
        self.graph = graph
        self._node_tfs: dict[str, dict[str, float]] = {}
        self._idf: dict[str, float] = {}
        self._build_index()

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------

    def _document_text(self, node: KnowledgeNode) -> str:
        return " ".join([
            node.name,
            node.name,     # double-weight the name
            " ".join(node.tags),
            node.content,
        ])

    def _build_index(self):
        nodes = self.graph.get_all_nodes()
        N = max(len(nodes), 1)
        doc_freq: dict[str, int] = defaultdict(int)

        for node in nodes:
            tokens = tokenize(self._document_text(node))
            tf = compute_tf(tokens)
            self._node_tfs[node.id] = tf
            for term in tf:
                doc_freq[term] += 1

        self._idf = {
            term: math.log((N + 1) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }

    def rebuild_index(self):
        self._node_tfs.clear()
        self._idf.clear()
        self._build_index()

    # ------------------------------------------------------------------
    # Concept extraction
    # ------------------------------------------------------------------

    def extract_concepts(self, query: str) -> list[str]:
        """Return meaningful terms from the query (tokens + bigrams)."""
        tokens = tokenize(query)
        concepts = list(tokens)
        
        # Add semantic expansions
        expanded = []
        for t in tokens:
            if t in SEMANTIC_EXPANSIONS:
                expanded.extend(SEMANTIC_EXPANSIONS[t])
        concepts.extend(expanded)
        
        for i in range(len(tokens) - 1):
            concepts.append(f"{tokens[i]} {tokens[i + 1]}")
        # Deduplicate while preserving order
        seen: set[str] = set()
        result = []
        for c in concepts:
            if c not in seen:
                seen.add(c)
                result.append(c)
        return result

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        min_score: float = 0.01,
        query_intent: Optional[QueryIntent] = None,
        active_nodes: Optional[list[str]] = None,
    ) -> list[RetrievedNote]:
        """
        Run all retrieval strategies and return ranked results.
        Each result documents exactly why it was included.
        """
        query_tokens = tokenize(query)
        expanded_tokens = list(query_tokens)
        for t in query_tokens:
            if t in SEMANTIC_EXPANSIONS:
                expanded_tokens.extend(SEMANTIC_EXPANSIONS[t])
                
        query_lower = query.lower()
        query_token_set = set(expanded_tokens)
        query_tf = compute_tf(query_tokens)

        # Accumulate: node_id → (total_score, best_reason, best_method)
        scores: dict[str, list] = {}  # [score, reason, method]

        def add_score(node_id: str, delta: float, reason: str, method: str):
            if node_id not in scores:
                scores[node_id] = [0.0, "", ""]
            scores[node_id][0] += delta
            if delta > scores[node_id][0] - delta:   # this is now the dominant signal
                scores[node_id][1] = reason
                scores[node_id][2] = method

        if query_intent:
            primary_lower = query_intent.primary_topic.lower() if query_intent.primary_topic else ""
            secondary_lowers = [t.lower() for t in query_intent.secondary_topics]
            intent_lower = query_intent.intent.lower() if query_intent.intent else ""
            
            all_query_tokens = tokenize(query)
            # Add semantic expansions to all_query_tokens
            expanded_all = list(all_query_tokens)
            for t in all_query_tokens:
                if t in SEMANTIC_EXPANSIONS:
                    expanded_all.extend(SEMANTIC_EXPANSIONS[t])
                    
            primary_tokens = tokenize(primary_lower) if primary_lower else []
            expanded_prim = list(primary_tokens)
            for t in primary_tokens:
                if t in SEMANTIC_EXPANSIONS:
                    expanded_prim.extend(SEMANTIC_EXPANSIONS[t])
                    
            secondary_tokens = []
            for st in secondary_lowers:
                secondary_tokens.extend(tokenize(st))
            expanded_sec = list(secondary_tokens)
            for t in secondary_tokens:
                if t in SEMANTIC_EXPANSIONS:
                    expanded_sec.extend(SEMANTIC_EXPANSIONS[t])
                
            ignored_tokens = set(expanded_prim + expanded_sec)
            remaining_tokens = [t for t in expanded_all if t not in ignored_tokens]
            
            for node in self.graph.get_all_nodes():
                node_score = 0.0
                reasons = []
                
                # Primary Topic Match (also check semantic expansion)
                if primary_lower:
                    name_lower = node.name.lower()
                    tags_lower = [tag.lower() for tag in node.tags]
                    has_match = False
                    if primary_lower in name_lower or any(primary_lower in tag for tag in tags_lower):
                        has_match = True
                    else:
                        for pt in expanded_prim:
                            if pt in name_lower or any(pt in tag for tag in tags_lower):
                                has_match = True
                                break
                    if has_match:
                        node_score += 10.0
                        reasons.append(f"Primary Topic Match ('{primary_lower}')")
                
                # Secondary Topic Match
                matched_sec = []
                for sec in secondary_lowers:
                    name_lower = node.name.lower()
                    tags_lower = [tag.lower() for tag in node.tags]
                    sec_expanded = [sec]
                    if sec in SEMANTIC_EXPANSIONS:
                        sec_expanded.extend(SEMANTIC_EXPANSIONS[sec])
                    has_sec_match = False
                    for st in sec_expanded:
                        if st in name_lower or any(st in tag for tag in tags_lower):
                            has_sec_match = True
                            break
                    if has_sec_match:
                        node_score += 5.0
                        matched_sec.append(sec)
                if matched_sec:
                    reasons.append(f"Secondary Topic Match on: {matched_sec}")
                    
                # Intent Match
                intent_matched = False
                name_lower = node.name.lower()
                tags_lower = [tag.lower() for tag in node.tags]
                
                if intent_lower in tags_lower or intent_lower in name_lower:
                    intent_matched = True
                elif intent_lower == "definition" and node.node_type == NodeType.CONCEPT:
                    intent_matched = True
                elif intent_lower in ("advice", "procedure", "how_to") and node.node_type in (NodeType.RULE, NodeType.BEHAVIOR):
                    intent_matched = True
                elif intent_lower == "causal":
                    out_edges = self.graph.get_outbound_edges(node.id)
                    if any(ed.get("relation_type") == "causes" for _, ed in out_edges):
                        intent_matched = True
                
                if intent_matched:
                    node_score += 3.0
                    reasons.append(f"Intent Match ('{intent_lower}')")
                    
                # Token Match
                matched_tokens = []
                content_lower = node.content.lower()
                name_lower = node.name.lower()
                tags_lower = [tag.lower() for tag in node.tags]
                for tok in remaining_tokens:
                    if tok in name_lower or tok in tags_lower or tok in content_lower:
                        node_score += 1.0
                        matched_tokens.append(tok)
                if matched_tokens:
                    reasons.append(f"Token Match on: {matched_tokens}")
                    
                if node_score > 0:
                    has_substance = (
                        any("Topic Match" in r or "Token Match" in r for r in reasons) or
                        not (primary_lower or secondary_lowers or remaining_tokens)
                    )
                    if has_substance:
                        reason_str = " | ".join(reasons)
                        add_score(node.id, node_score, reason_str, "intent_based")
        else:
            for node in self.graph.get_all_nodes():
                # --- Strategy 1: TF-IDF ---
                node_tf = self._node_tfs.get(node.id, {})
                tfidf_score = sum(
                    qtf * node_tf.get(term, 0.0) * self._idf.get(term, 0.0)
                    for term, qtf in query_tf.items()
                )
                if tfidf_score > 0:
                    matched_terms = [t for t in query_token_set if t in node_tf]
                    add_score(
                        node.id, tfidf_score,
                        f"TF-IDF match on: {', '.join(matched_terms[:5])}",
                        "keyword",
                    )

                name_lower = node.name.lower()

                # --- Strategy 2a: Name contains query token ---
                name_match_score = 0.0
                matched_words = []
                for word in query_token_set:
                    if len(word) >= 3 and word in name_lower:
                        name_match_score += 1.5
                        matched_words.append(word)
                if name_match_score > 0:
                    add_score(
                        node.id, name_match_score,
                        f"Query tokens {matched_words} found in node name '{node.name}'",
                        "name_match",
                    )

                # --- Strategy 2b: Query contains the node name ---
                if name_lower in query_lower and len(name_lower) >= 3:
                    add_score(
                        node.id, 2.5,
                        f"Node name '{node.name}' appears directly in query",
                        "name_match",
                    )

                # --- Strategy 3: Tag matching ---
                for tag in node.tags:
                    if tag.lower() in query_lower or tag.lower() in query_token_set:
                        add_score(
                            node.id, 1.0,
                            f"Tag '{tag}' matches query",
                            "tag",
                        )

        # Shortest-path traversal from matched query nodes to active nodes
        if active_nodes:
            active_ids = []
            for name in active_nodes:
                nodes = self.graph.get_node_by_name(name)
                if nodes:
                    active_ids.append(nodes[0].id)
            
            import networkx as nx
            try:
                undirected = self.graph.graph.to_undirected()
            except Exception:
                undirected = None
            
            if undirected and active_ids:
                query_node_ids = [nid for nid, val in scores.items() if val[0] > 0]
                for q_id in query_node_ids:
                    for act_id in active_ids:
                        if q_id == act_id:
                            continue
                        if q_id in undirected and act_id in undirected:
                            try:
                                if nx.has_path(undirected, q_id, act_id):
                                    path = nx.shortest_path(undirected, source=q_id, target=act_id)
                                    if len(path) > 1:
                                        path_names = []
                                        for nid in path:
                                            node_obj = self.graph.get_node(nid)
                                            if node_obj:
                                                path_names.append(node_obj.name)
                                        path_str = " -> ".join(path_names)
                                        reason = f"Path traversal: {path_str}"
                                        for nid in path:
                                            add_score(nid, 6.0, reason, "relationship")
                            except Exception:
                                pass

        # Shortest-path traversal between multiple query topics
        import networkx as nx
        try:
            undirected = self.graph.graph.to_undirected()
        except Exception:
            undirected = None

        if undirected and query_intent:
            all_topics = []
            if query_intent.primary_topic:
                all_topics.append(query_intent.primary_topic)
            if query_intent.secondary_topics:
                all_topics.extend(query_intent.secondary_topics)
            # Include required_entities so ownership paths like
            # Travis → Chance → dog are walked even without LLM analysis.
            if query_intent.required_entities:
                for ent in query_intent.required_entities:
                    if ent not in all_topics:
                        all_topics.append(ent)
            
            topic_ids = []
            for topic in all_topics:
                nodes = self.graph.get_node_by_name(topic)
                if not nodes:
                    nodes = [n for n in self.graph.get_all_nodes() if topic.lower() in n.name.lower()]
                if nodes:
                    topic_ids.append(nodes[0].id)
            
            if len(topic_ids) > 1:
                for i in range(len(topic_ids)):
                    for j in range(i + 1, len(topic_ids)):
                        id1 = topic_ids[i]
                        id2 = topic_ids[j]
                        if id1 != id2 and id1 in undirected and id2 in undirected:
                            try:
                                if nx.has_path(undirected, id1, id2):
                                    path = nx.shortest_path(undirected, source=id1, target=id2)
                                    if len(path) > 1:
                                        path_names = []
                                        for nid in path:
                                            node_obj = self.graph.get_node(nid)
                                            if node_obj:
                                                path_names.append(node_obj.name)
                                        path_str = " -> ".join(path_names)
                                        reason = f"Relationship path between query topics: {path_str}"
                                        for nid in path:
                                            add_score(nid, 8.0, reason, "relationship")
                            except Exception:
                                pass

        # Filter, sort, and cap
        results = [
            (nid, data[0], data[1], data[2])
            for nid, data in scores.items()
            if data[0] >= min_score
        ]
        results.sort(key=lambda x: -x[1])
        results = results[:top_k]

        retrieved: list[RetrievedNote] = []
        for node_id, score, reason, method in results:
            node = self.graph.get_node(node_id)
            if node:
                retrieved.append(RetrievedNote(
                    node=node,
                    score=round(score, 4),
                    retrieval_reason=reason,
                    retrieval_method=method,
                    distance_from_seed=0,
                ))
        return retrieved
