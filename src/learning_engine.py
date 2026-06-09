"""
Learning Engine — converts natural language into graph structure.

Pipeline:
  1. NLPParser.parse_statement()       → list of triples   (primary path)
  2. Legacy RELATIONSHIP_PATTERNS      → single triple      (fallback)
  3. can_convert_to_graph() gate       → unstructured memory (last resort)

Every structured fact becomes first-class nodes + typed edges.
Unstructured memory blobs are created ONLY when no structured
representation is possible.
"""
from __future__ import annotations
import re
import uuid
from datetime import datetime

from .models import KnowledgeNode, KnowledgeEdge, NodeType, StatementCategory
from .knowledge_graph import KnowledgeGraph
from .vault_manager import VaultManager
from .routing import classify_statement_category
from .nlp_parser import (
    Triple, parse_multi_sentence, can_convert_to_graph,
    is_valid_subject, _ADJECTIVES,
)


# ── Legacy fallback patterns (kept as safety net) ────────────────────────────
# Used only when the NLP parser returns nothing.
RELATIONSHIP_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r'^(.+?)\s+is\s+the\s+same\s+as\s+(.+)$', re.I), "synonym_of"),
    (re.compile(r'^(.+?)\s+equals\s+(.+)$', re.I), "synonym_of"),
    (re.compile(r'^(.+?)\s+is\s+equivalent\s+to\s+(.+)$', re.I), "synonym_of"),
    (re.compile(r'^(.+?)\s+means\s+(.+)$', re.I), "synonym_of"),
    (re.compile(r'^(.+?)\s+is\s+an?\s+(.+)$', re.I), "is_a"),
    (re.compile(r'^(.+?)\s+are\s+(.+)$', re.I), "is_a"),
    (re.compile(r'^(.+?)\s+is\s+owned\s+by\s+(.+)$', re.I), "owned_by"),
    (re.compile(r'^(.+?)\s+belongs?\s+to\s+(.+)$', re.I), "part_of"),
    (re.compile(r'^(.+?)\s+(?:has|have)\s+(.+)$', re.I), "has_a"),
    (re.compile(r'^(.+?)\s+(?:currently\s+)?lives?\s+in\s+(.+)$', re.I), "lives_in"),
    (re.compile(r'^(.+?)\s+(?:is\s+)?located\s+in\s+(.+)$', re.I), "located_in"),
    (re.compile(r'^(.+?)\s+knows?\s+(.+)$', re.I), "knows"),
    (re.compile(r'^(.+?)\s+causes?\s+(.+)$', re.I), "causes"),
    (re.compile(r'^(.+?)\s+contradicts?\s+(.+)$', re.I), "contradicts"),
    (re.compile(r'^(.+?)\s+(?:is\s+)?part\s+of\s+(.+)$', re.I), "part_of"),
    (re.compile(r'^(.+?)\s+owns?\s+(.+)$', re.I), "owns"),
    (re.compile(r'^(.+?)\s+(?:likes|enjoys|loves)\s+(.+)$', re.I), "likes"),
    (re.compile(r'^(.+?)\s+comes?\s+from\s+(.+)$', re.I), "origin"),
    (re.compile(r'^(.+?)\s+is\s+(.+)$', re.I), "is"),
]

INVALID_SUBJECTS: frozenset[str] = frozenset({
    "what", "who", "where", "when", "how", "why", "which",
    "whose", "whom", "whatever", "whoever", "wherever",
    "whenever", "however", "whichever",
    "it", "its", "this", "that", "these", "those",
    "he", "she", "they", "we", "i", "you",
    "him", "her", "them", "us", "me",
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "would", "should",
    "shall", "will", "may", "might", "must", "have", "has", "had",
    "a", "an", "the", "some", "any", "no", "every", "each",
    "there", "here", "something", "nothing", "anything", "everything",
})

LEARN_PREFIX_RE = re.compile(
    r'^(?:remember\s+that\s+|learn\s*[:]\s*|learn\s+that\s+|teach\s*[:]\s*'
    r'|note\s+that\s+|know\s+that\s+|store\s*[:]\s*|yes[,\s]+|yeah[,\s]+|ok[,\s]+|so[,\s]+)',
    re.I,
)

CORRECTION_PREFIX_RE = re.compile(
    r'^(?:actually[,\s]+|correction\s*[:]\s*|no[,\s]+(?:actually[,\s]+)?'
    r'|that\'s\s+wrong[,\s]+|wrong[,\s]+)',
    re.I,
)


def _strip_prefixes(text: str) -> tuple[str, bool]:
    """Return (cleaned_text, is_correction)."""
    is_correction = bool(CORRECTION_PREFIX_RE.match(text.strip()))
    cleaned = LEARN_PREFIX_RE.sub("", text.strip())
    cleaned = CORRECTION_PREFIX_RE.sub("", cleaned).strip()
    return cleaned, is_correction


def _is_valid_subject(name: str) -> bool:
    stripped = name.strip().rstrip(".,;:")
    if len(stripped) < 2:
        return False
    return stripped.lower() not in INVALID_SUBJECTS


def _infer_node_type(name: str, relation: str, other_name: str = "") -> NodeType:
    """Heuristic: capitalized single words → ENTITY; otherwise → CONCEPT."""
    known_concepts = {
        "mammal", "animal", "plant", "vehicle", "object", "thing", "creature",
        "food", "drink", "color", "shape", "idea", "concept", "place", "location",
        "person", "human", "people", "breed", "species",
    }
    if other_name.lower() in known_concepts or name.lower() in known_concepts:
        return NodeType.CONCEPT
    # Attribute values are concepts
    if relation == "attribute":
        return NodeType.CONCEPT
    if name[0].isupper() and not name.isupper() and ' ' not in name:
        return NodeType.ENTITY
    return NodeType.CONCEPT


class LearningEngine:
    def __init__(self, graph: KnowledgeGraph, vault: VaultManager, prediction_engine = None):
        self.graph = graph
        self.vault = vault
        self.prediction_engine = prediction_engine

    # ── Detection ─────────────────────────────────────────────────────────────

    def is_teaching_statement(self, text: str) -> bool:
        from .routing import classify_input
        from .models import QueryRoute
        return classify_input(text) == QueryRoute.KNOWLEDGE

    # ── Teaching ──────────────────────────────────────────────────────────────

    def process_teaching(
        self,
        text: str,
        source: str = "user_input",
        user_name: str = "User",
        context_entity: str = "",
        active_entities: list[str] = None,
    ) -> dict:
        """
        Parse a teaching statement and update the knowledge graph.

        Primary path:  NLP parser → list of triples → graph mutations
        Fallback:      Legacy regex patterns (single triple)
        Last resort:   Unstructured memory node (only when can_convert_to_graph() is False)
        """
        from .routing import classify_input
        from .models import QueryRoute

        if source != "self_teach" and classify_input(text) != QueryRoute.KNOWLEDGE:
            return {
                "raw_text": text, "cleaned_text": text, "is_correction": False,
                "parsed": False, "nodes_created": [], "nodes_updated": [],
                "edges_created": [], "edges_updated": [], "raw_memory": False, "skipped": True,
            }

        clean, is_correction = _strip_prefixes(text.strip())

        category = classify_statement_category(clean, user_name)
        edge_source, confidence = _source_and_confidence(source, category)

        report: dict = {
            "raw_text": text, "cleaned_text": clean,
            "is_correction": is_correction, "parsed": False,
            "nodes_created": [], "nodes_updated": [],
            "edges_created": [], "edges_updated": [],
            "raw_memory": False, "category": category.value,
        }

        # ── Primary path: NLP parser ──────────────────────────────────────────
        triples = parse_multi_sentence(clean, user_name=user_name, context_entity=context_entity, active_entities=active_entities)

        if not triples and hasattr(self, "prediction_engine") and self.prediction_engine:
            from .nlp_parser import resolve_pronouns
            import json
            resolved_text = resolve_pronouns(clean, user_name, context_entity, active_entities)
            try:
                llm_output = self.prediction_engine.extract_triples(resolved_text)
                if llm_output:
                    json_str = llm_output.strip()
                    if json_str.startswith("```"):
                        lines = json_str.splitlines()
                        if lines[0].startswith("```"):
                            lines = lines[1:]
                        if lines[-1].startswith("```"):
                            lines = lines[:-1]
                        json_str = "\n".join(lines).strip()
                    
                    data = json.loads(json_str)
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and "subject" in item and "predicate" in item and "object" in item:
                                s = item["subject"].strip()
                                p = item["predicate"].strip()
                                o = item["object"].strip()
                                if s and p and o:
                                    triples.append(Triple(subject=s, predicate=p, object=o))
            except Exception as e:
                print(f"Error in LLM fallback triple extraction: {e}")

        if triples:
            # Check for low-confidence pronoun resolution / extraction confidence
            low_conf_triples = [t for t in triples if t.confidence < 0.75]
            if low_conf_triples:
                first_low = low_conf_triples[0]
                pron = first_low.ambiguous_pronoun or "it"
                ref = first_low.potential_referent or "the subject"
                clarification_question = f"When you say \"{pron}\", are you referring to {ref}?"
                return {
                    "raw_text": text,
                    "cleaned_text": clean,
                    "is_correction": is_correction,
                    "parsed": False,
                    "nodes_created": [],
                    "nodes_updated": [],
                    "edges_created": [],
                    "edges_updated": [],
                    "raw_memory": False,
                    "category": category.value,
                    "clarification_needed": True,
                    "clarification_question": clarification_question,
                }

            report["parsed"] = True
            # Report first triple as the canonical subject/relation/object for UI
            first = triples[0]
            report["subject"] = first.subject
            report["relation"] = first.predicate
            report["object"]   = first.object

            for triple in triples:
                self._apply_triple(triple, edge_source, is_correction, report, confidence, active_entities)

            # Link subjects of consecutive triples to preserve context / narrative flow
            for i in range(len(triples) - 1):
                t1 = triples[i]
                t2 = triples[i + 1]
                s1 = t1.subject.strip()
                s2 = t2.subject.strip()
                if s1.lower() != s2.lower() and is_valid_subject(s1) and is_valid_subject(s2):
                    t1_type = _infer_node_type(s1, "related_to", s2)
                    t2_type = _infer_node_type(s2, "related_to", s1)
                    s1_node = self._get_or_create_node(s1, t1_type, edge_source, report, confidence)
                    s2_node = self._get_or_create_node(s2, t2_type, edge_source, report, confidence)
                    self._upsert_edge(s1_node, s2_node, "related_to", edge_source, report, confidence)
                    self._save_node(s1_node)
                    self._save_node(s2_node)

            # Create an Observation Node linking to all unique entities and concepts involved
            unique_nodes = []
            seen_ids = set()
            for triple in triples:
                subj_name = triple.subject
                obj_name = triple.object
                if triple.predicate == "name" and "_" in triple.subject and triple.subject.split("_")[-1].isdigit():
                    subj_name = obj_name
                for name in (subj_name, obj_name):
                    nodes = self.graph.get_node_by_name(name)
                    if nodes:
                        node = nodes[0]
                        if node.id not in seen_ids:
                            seen_ids.add(node.id)
                            unique_nodes.append(node)
            if unique_nodes:
                obs_node = self._create_observation_node(clean, unique_nodes, edge_source, report)
                modified_edges = report.get("modified_edges", [])
                if modified_edges:
                    self._update_evidence_history(obs_node, modified_edges)
                    for u, v, rel in modified_edges:
                        u_node = self.graph.get_node(u)
                        if u_node:
                            self._save_node(u_node)

            if is_correction:
                report["is_correction"] = True
            return report

        # ── Fallback: legacy regex patterns ───────────────────────────────────
        for pattern, relation_type in RELATIONSHIP_PATTERNS:
            m = pattern.match(clean)
            if not m:
                continue
            subject_name = re.sub(r'^(?:a|an|the)\s+', '', m.group(1).strip().rstrip(".,;:"), flags=re.I).strip()
            object_name  = re.sub(r'^(?:a|an|the)\s+', '', m.group(2).strip().rstrip(".,;:"),  flags=re.I).strip()

            if subject_name.lower() != "__self__":
                pass  # already stripped
            if not _is_valid_subject(subject_name) or not object_name:
                continue

            report["parsed"]   = True
            report["subject"]  = subject_name
            report["relation"] = relation_type
            report["object"]   = object_name

            subject_node = self._get_or_create_node(
                subject_name,
                _infer_node_type(subject_name, relation_type, object_name),
                edge_source, report, confidence,
            )
            object_node = self._get_or_create_node(
                object_name,
                _infer_node_type(object_name, relation_type, subject_name),
                edge_source, report, confidence,
            )

            if is_correction:
                self._apply_correction(subject_node, object_node, relation_type, edge_source, report, confidence)
            else:
                self._upsert_edge(subject_node, object_node, relation_type, edge_source, report, confidence)

            # Create Observation Node
            obs_node = self._create_observation_node(clean, [subject_node, object_node], edge_source, report)
            modified_edges = report.get("modified_edges", [])
            if modified_edges:
                self._update_evidence_history(obs_node, modified_edges)
                for u, v, rel in modified_edges:
                    u_node = self.graph.get_node(u)
                    if u_node:
                        self._save_node(u_node)

            self._save_node(subject_node)
            self._save_node(object_node)
            break

        # ── Last resort: unstructured memory ──────────────────────────────────
        if not report["parsed"]:
            # Gate: only create memory blob if the statement truly can't be structured
            if can_convert_to_graph(clean, user_name, context_entity):
                # Parser said it can be structured but returned nothing — skip silently
                report["parsed"] = True
                report["raw_memory"] = False
            else:
                node = self._create_memory_node(clean, edge_source)
                report["parsed"]     = True
                report["raw_memory"] = True
                report["nodes_created"].append(node.name)

        return report

    # ── Triple application ────────────────────────────────────────────────────

    # ── Triple application ────────────────────────────────────────────────────

    def _apply_triple(
        self,
        triple: Triple,
        edge_source: str,
        is_correction: bool,
        report: dict,
        confidence: float,
        active_entities: list[str] = None,
    ):
        """Create / update nodes and edges for a single parsed triple."""
        # 1. Dynamic concept instantiation (e.g. Travis has a pet -> Travis has Pet_1, Pet_1 is_a pet)
        is_generic = (triple.predicate in ("has_a", "owns") and 
                      triple.object and 
                      triple.object[0].islower() and 
                      triple.object.lower() not in ("__self__", "__user__"))
        
        real_triple = triple
        if is_generic:
            concept = triple.object.strip()
            concept_cap = concept.capitalize()
            existing_count = 0
            for node in self.graph.get_all_nodes():
                if node.name.startswith(f"{concept_cap}_"):
                    try:
                        parts = node.name.split("_")
                        if len(parts) > 1 and parts[-1].isdigit():
                            num = int(parts[-1])
                            if num > existing_count:
                                existing_count = num
                    except Exception:
                        pass
            instance_name = f"{concept_cap}_{existing_count + 1}"
            
            instance_node = self._get_or_create_node(
                instance_name,
                NodeType.ENTITY,
                edge_source, report, confidence,
            )
            concept_node = self._get_or_create_node(
                concept,
                NodeType.CONCEPT,
                edge_source, report, confidence,
            )
            self._upsert_edge(instance_node, concept_node, "is_a", edge_source, report, confidence)
            self._save_node(instance_node)
            self._save_node(concept_node)
            
            real_triple = Triple(
                subject=triple.subject,
                predicate=triple.predicate,
                object=instance_name,
                confidence=triple.confidence,
                source_text=triple.source_text
            )
            
            if active_entities is not None:
                if instance_name not in active_entities:
                    active_entities.insert(0, instance_name)

        # 2. Named Entity Promotion
        is_name_assignment = (real_triple.predicate == "name" and 
                              real_triple.subject and 
                              "_" in real_triple.subject and 
                              real_triple.subject.split("_")[-1].isdigit())
        
        if is_name_assignment:
            instance_name = real_triple.subject
            real_name = real_triple.object
            self._promote_named_entity(instance_name, real_name, report, active_entities)
            return

        subject_node = self._get_or_create_node(
            real_triple.subject,
            _infer_node_type(real_triple.subject, real_triple.predicate, real_triple.object),
            edge_source, report, confidence,
        )
        object_node = self._get_or_create_node(
            real_triple.object,
            _infer_node_type(real_triple.object, real_triple.predicate, real_triple.subject),
            edge_source, report, real_triple.confidence,
        )

        if is_correction:
            self._apply_correction(subject_node, object_node, real_triple.predicate, edge_source, report, confidence)
        else:
            self._upsert_edge(subject_node, object_node, real_triple.predicate, edge_source, report, confidence)

        self._save_node(subject_node)
        self._save_node(object_node)

    def _promote_named_entity(self, instance_name: str, real_name: str, report: dict, active_entities: list[str] = None):
        existing_instances = self.graph.get_node_by_name(instance_name)
        if not existing_instances:
            return
        instance_node = existing_instances[0]

        existing_reals = self.graph.get_node_by_name(real_name)
        if existing_reals:
            real_node = existing_reals[0]
            
            # Copy/redirect outbound edges
            for target_id, edata in list(self.graph.get_outbound_edges(instance_node.id)):
                edge = KnowledgeEdge(
                    source_id=real_node.id,
                    target_id=target_id,
                    relation_type=edata.get("relation_type", "related_to"),
                    confidence=edata.get("confidence", 1.0),
                    source=edata.get("source", "graph")
                )
                self.graph.add_edge(edge)
                
            # Copy/redirect inbound edges
            for source_id, edata in list(self.graph.get_inbound_edges(instance_node.id)):
                edge = KnowledgeEdge(
                    source_id=source_id,
                    target_id=real_node.id,
                    relation_type=edata.get("relation_type", "related_to"),
                    confidence=edata.get("confidence", 1.0),
                    source=edata.get("source", "graph")
                )
                self.graph.add_edge(edge)
                src_node = self.graph.get_node(source_id)
                if src_node:
                    self._save_node(src_node)
                    
            self.graph.remove_node(instance_node.id)
            old_path = self.vault.vault_path / "entities" / f"{instance_name}.md"
            if old_path.exists():
                try:
                    old_path.unlink()
                except Exception:
                    pass
        else:
            real_node = instance_node
            old_name = real_node.name
            if real_node.content.startswith(f"# {instance_name}"):
                real_node.content = real_node.content.replace(f"# {instance_name}", f"# {real_name}", 1)
            else:
                real_node.content = f"# {real_name}\n\n" + real_node.content

            # Rename node and update graph indexes
            self.graph.rename_node(real_node.id, old_name, real_name)

            old_path = self.vault.vault_path / "entities" / f"{instance_name}.md"
            new_path = self.vault.vault_path / "entities" / f"{real_name}.md"
            if old_path.exists():
                import shutil
                try:
                    shutil.move(str(old_path), str(new_path))
                except Exception:
                    pass

            self._save_node(real_node)
            report["nodes_updated"].append(real_name)

        if active_entities is not None:
            for i, ent in enumerate(active_entities):
                if ent == instance_name:
                    active_entities[i] = real_name

    # ── Node helpers ──────────────────────────────────────────────────────────

    def _get_or_create_node(
        self, name: str, node_type: NodeType, source: str, report: dict, confidence: float = 0.9,
    ) -> KnowledgeNode:
        existing = self.graph.get_node_by_name(name)
        if existing:
            return existing[0]
        node = KnowledgeNode(
            id=str(uuid.uuid4()),
            name=name,
            node_type=node_type,
            content=f"# {name}\n\n",
            tags=[],
            confidence=confidence,
            source=source,
        )
        self.graph.add_node(node)
        report["nodes_created"].append(name)
        return node

    def _create_memory_node(self, content: str, source: str) -> KnowledgeNode:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        node = KnowledgeNode(
            id=str(uuid.uuid4()),
            name=f"Memory_{ts}",
            node_type=NodeType.MEMORY,
            content=f"# Memory\n\n{content}\n",
            tags=["memory", "unstructured"],
            confidence=0.85,
            source=source,
        )
        self.graph.add_node(node)
        self.vault.save_node(node, [])
        return node

    def _save_node(self, node: KnowledgeNode):
        edges = self.vault.get_all_edges_for_node(node, self.graph)
        self.vault.save_node(node, edges)

    # ── Edge helpers ──────────────────────────────────────────────────────────

    def _upsert_edge(
        self, src: KnowledgeNode, tgt: KnowledgeNode,
        rel_type: str, source: str, report: dict, confidence: float = 0.9,
    ):
        for target_id, edata in self.graph.get_outbound_edges(src.id):
            if target_id == tgt.id and edata.get("relation_type") == rel_type:
                old_conf = edata.get("confidence", 0.9)
                new_conf = min(1.0, old_conf + (1.0 - old_conf) * 0.1)
                self.graph.graph[src.id][tgt.id]["confidence"] = new_conf
                report["edges_updated"].append(
                    f"Reinforced: {src.name} --{rel_type}--> {tgt.name} "
                    f"({old_conf:.2f} → {new_conf:.2f})"
                )
                report.setdefault("modified_edges", []).append((src.id, tgt.id, rel_type))
                return
        edge = KnowledgeEdge(
            source_id=src.id, target_id=tgt.id,
            relation_type=rel_type, confidence=confidence, source=source,
        )
        self.graph.add_edge(edge)
        report["edges_created"].append(f"{src.name} --{rel_type}--> {tgt.name}")
        report.setdefault("modified_edges", []).append((src.id, tgt.id, rel_type))

    def _apply_correction(
        self, src: KnowledgeNode, tgt: KnowledgeNode,
        rel_type: str, source: str, report: dict, confidence: float = 0.95,
    ):
        for target_id, edata in self.graph.get_outbound_edges(src.id):
            if edata.get("relation_type") == rel_type and target_id != tgt.id:
                old_conf = edata.get("confidence", 1.0)
                new_conf = old_conf * 0.2
                self.graph.graph[src.id][target_id]["confidence"] = new_conf
                old_node = self.graph.get_node(target_id)
                old_name = old_node.name if old_node else target_id
                report["edges_updated"].append(
                    f"Demoted: {src.name} --{rel_type}--> {old_name} ({old_conf:.2f} → {new_conf:.2f})"
                )
                report.setdefault("modified_edges", []).append((src.id, target_id, rel_type))
        self.vault.record_history(src, "correction", {
            "relation": rel_type, "corrected_to": tgt.name, "source": source,
        })
        edge = KnowledgeEdge(
            source_id=src.id, target_id=tgt.id,
            relation_type=rel_type, confidence=confidence,
            source=f"correction:{source}",
        )
        self.graph.add_edge(edge)
        report["edges_created"].append(f"[CORRECTION] {src.name} --{rel_type}--> {tgt.name}")
        report["correction_applied"] = True
        report.setdefault("modified_edges", []).append((src.id, tgt.id, rel_type))

    def _create_observation_node(
        self, text: str, related_nodes: list[KnowledgeNode], source: str, report: dict
    ) -> KnowledgeNode:
        text_clean = text.strip()
        if text_clean and text_clean[-1] not in ('.', '!', '?'):
            text_clean += '.'
        if text_clean:
            text_clean = text_clean[0].upper() + text_clean[1:]

        name = f"Observation: {text_clean}"
        existing = self.graph.get_node_by_name(name)
        if existing:
            node = existing[0]
            old_conf = node.confidence
            node.confidence = min(1.0, old_conf + (1.0 - old_conf) * 0.1)
            self.graph.update_node(node)
            self._save_node(node)
            return node

        node = KnowledgeNode(
            id=str(uuid.uuid4()),
            name=name,
            node_type=NodeType.MEMORY,
            content=f"# Observation\n\n\"{text_clean}\"\n",
            tags=["observation"],
            confidence=0.9,
            source=source,
        )
        self.graph.add_node(node)
        report["nodes_created"].append(name)

        for r_node in related_nodes:
            if r_node.id != node.id:
                self._upsert_edge(node, r_node, "mentions", source, report, 0.9)
            
        self._save_node(node)
        return node

    def _update_evidence_history(self, obs_node: KnowledgeNode, modified_edge_keys: list[tuple[str, str, str]]):
        for u, v, rel in modified_edge_keys:
            if rel in ("related_to", "mentions"):
                continue
            
            if not self.graph.graph.has_edge(u, v):
                continue
            edata = self.graph.graph[u][v]
            metadata = edata.setdefault("metadata", {})
            supporting = metadata.setdefault("supporting_observations", [])
            if obs_node.id not in supporting:
                supporting.append(obs_node.id)
                
            opposing = metadata.setdefault("opposing_observations", [])
            
            competing_targets = []
            for target_id, edge_attr in self.graph.get_outbound_edges(u):
                if edge_attr.get("relation_type") == rel and target_id != v:
                    competing_targets.append(target_id)
                    
            for target_id in competing_targets:
                comp_edata = self.graph.graph[u][target_id]
                comp_metadata = comp_edata.setdefault("metadata", {})
                comp_supporting = comp_metadata.setdefault("supporting_observations", [])
                comp_opposing = comp_metadata.setdefault("opposing_observations", [])
                
                if obs_node.id not in comp_opposing:
                    comp_opposing.append(obs_node.id)
                    
                for comp_obs in comp_supporting:
                    if comp_obs not in opposing:
                        opposing.append(comp_obs)
                        
                for curr_obs in supporting:
                    if curr_obs not in comp_opposing:
                        comp_opposing.append(curr_obs)
                        
            all_targets = [v] + competing_targets
            for target_id in all_targets:
                edge_attr = self.graph.graph[u][target_id]
                m = edge_attr.setdefault("metadata", {})
                supp_list = m.setdefault("supporting_observations", [])
                opp_list = m.setdefault("opposing_observations", [])
                
                sum_supp = 0.0
                for o_id in supp_list:
                    o_node = self.graph.get_node(o_id)
                    sum_supp += o_node.confidence if o_node else 0.9
                    
                sum_opp = 0.0
                for o_id in opp_list:
                    o_node = self.graph.get_node(o_id)
                    sum_opp += o_node.confidence if o_node else 0.9
                    
                total = sum_supp + sum_opp
                if total > 0:
                    new_conf = sum_supp / total
                    new_conf = max(0.05, min(0.95, new_conf))
                    edge_attr["confidence"] = round(new_conf, 4)


# ── Module-level helpers ──────────────────────────────────────────────────────

def _source_and_confidence(source: str, category: StatementCategory) -> tuple[str, float]:
    if category == StatementCategory.PERSONAL_OBSERVATION:
        return "user_observation", 0.7
    if category == StatementCategory.PERSONAL_PREFERENCE:
        return "user_preference", 0.9
    if category == StatementCategory.EMOTIONAL_STATEMENT:
        return "user_emotion", 0.8
    if category == StatementCategory.SOCIAL_STATEMENT:
        return "social_interaction", 0.9
    if category == StatementCategory.OBJECTIVE_FACT:
        return "objective_fact", 0.9
    return source, 0.9
