from __future__ import annotations
import re
import json
from typing import Optional, TYPE_CHECKING
from .models import QueryIntent
from .prediction_engine import PredictionEngine

if TYPE_CHECKING:
    from .knowledge_graph import KnowledgeGraph


class QueryUnderstandingLayer:
    def __init__(self, prediction_engine: PredictionEngine, graph: KnowledgeGraph):
        self.prediction_engine = prediction_engine
        self.graph = graph

    def analyze(self, query: str) -> QueryIntent:
        # 1. Try to use LLM first (if available on the prediction engine)
        llm_json = self.prediction_engine.analyze_query(query)
        if llm_json:
            try:
                # Strip any markdown code fences if present
                cleaned_json = llm_json.strip()
                if cleaned_json.startswith("```"):
                    # Find the first newline and split
                    lines = cleaned_json.splitlines()
                    if len(lines) > 2:
                        # Skip the first and last line
                        cleaned_json = "\n".join(lines[1:-1]).strip()
                    else:
                        cleaned_json = cleaned_json.replace("```json", "").replace("```", "").strip()
                
                data = json.loads(cleaned_json)
                return QueryIntent(
                    primary_topic=data.get("primary_topic") or "",
                    secondary_topics=data.get("secondary_topics") or [],
                    intent=data.get("intent") or "knowledge_lookup",
                    confidence=float(data.get("confidence") or 0.8),
                    question_type=data.get("question_type") or "",
                    required_entities=data.get("required_entities") or [],
                    required_concepts=data.get("required_concepts") or []
                )
            except Exception as e:
                # JSON parsing or typing failed, fallback to rule-based
                pass

        # 2. Heuristics/Rule-based Fallback
        return self.classify_query_rules(query)

    def classify_query_rules(self, query: str) -> QueryIntent:
        query_lower = query.lower()
        
        # Detect Intent and Question Type
        intent = "knowledge_lookup"
        question_type = "information_request"
        
        if "who is" in query_lower or "who's" in query_lower:
            intent = "identity"
            question_type = "identity_request"
        elif "own" in query_lower or "belong to" in query_lower or "belongs to" in query_lower or "whose is" in query_lower:
            intent = "relationship"
            question_type = "relationship_request"
        elif "like" in query_lower or "makes you happy" in query_lower or "makes u happy" in query_lower or "enjoy" in query_lower or "love" in query_lower:
            if "you" in query_lower or "your" in query_lower or "u" in query_lower:
                intent = "preference"
                question_type = "preference_request"
            else:
                intent = "knowledge_lookup"
                question_type = "information_request"
        elif "goal" in query_lower or "purpose" in query_lower:
            if "you" in query_lower or "your" in query_lower or "u" in query_lower:
                intent = "goal"
                question_type = "goal_request"
            else:
                intent = "knowledge_lookup"
                question_type = "information_request"
        elif "what is" in query_lower or "what are" in query_lower or "define" in query_lower:
            intent = "definition"
            question_type = "definition_request"
        elif "how to" in query_lower or "how can we" in query_lower or "how do we" in query_lower or "how can i" in query_lower or "how do i" in query_lower:
            intent = "advice"
            question_type = "how_to"
        elif "why does" in query_lower or "why is" in query_lower or "what causes" in query_lower or "causes" in query_lower:
            intent = "causal"
            question_type = "why_question"
        elif "compare" in query_lower or "difference between" in query_lower:
            intent = "comparison"
            question_type = "comparison_request"
        elif "what do you know about" in query_lower or "tell me about" in query_lower:
            intent = "knowledge_lookup"
            question_type = "information_request"

        # Extract Primary and Secondary Topics
        all_nodes = self.graph.get_all_nodes()
        sorted_node_names = sorted([n.name for n in all_nodes], key=len, reverse=True)
        
        # Tokenize to check token substrings
        from .retrieval_engine import tokenize
        query_tokens = tokenize(query_lower)
        
        matches_with_pos = []
        temp_query_lower = query_lower
        for name in sorted_node_names:
            if len(name) < 3:
                continue
            name_lower = name.lower()
            pattern = r'\b' + re.escape(name_lower) + r'\b'
            match = re.search(pattern, temp_query_lower)
            if match:
                matches_with_pos.append((name, match.start()))
                # Blank out matched area to avoid nested matching
                span_len = match.end() - match.start()
                temp_query_lower = temp_query_lower[:match.start()] + (" " * span_len) + temp_query_lower[match.end():]
            else:
                # Substring match inside any token in the query
                for token in query_tokens:
                    if name_lower in token:
                        token_match = re.search(r'\b' + re.escape(token) + r'\b', temp_query_lower)
                        if token_match:
                            matches_with_pos.append((name, token_match.start()))
                            span_len = token_match.end() - token_match.start()
                            temp_query_lower = temp_query_lower[:token_match.start()] + (" " * span_len) + temp_query_lower[token_match.end():]
                            break

        # Sort matches by order of appearance
        matches_with_pos.sort(key=lambda x: x[1])
        matched_topics = [m[0] for m in matches_with_pos]

        # If no node name matches exactly as a word boundary, check for token matches
        if not matched_topics:
            from .retrieval_engine import tokenize
            tokens = tokenize(query)
            for name in sorted_node_names:
                name_lower = name.lower()
                for token in tokens:
                    if len(token) >= 3 and token in name_lower:
                        if name not in matched_topics:
                            matched_topics.append(name)
                            break

        primary_topic = ""
        secondary_topics = []
        
        if matched_topics:
            primary_topic = matched_topics[0]
            secondary_topics = matched_topics[1:]
        else:
            # Fallback to the longest non-stopword token
            from .retrieval_engine import tokenize
            tokens = tokenize(query)
            if tokens:
                primary_topic = max(tokens, key=len)

        return QueryIntent(
            primary_topic=primary_topic,
            secondary_topics=secondary_topics,
            intent=intent,
            confidence=0.8,
            question_type=question_type,
            required_entities=[],
            required_concepts=[primary_topic] if primary_topic else []
        )
