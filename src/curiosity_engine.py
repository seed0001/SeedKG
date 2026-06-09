"""
Curiosity Engine — tracks unknown concepts, identifies knowledge gaps,
and generates targeted learning questions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from datetime import datetime
from typing import Optional, Any

class CuriosityEngine:
    def __init__(self, path: Optional[Path] = None):
        self._path: Optional[Path] = path
        self._gaps: list[dict[str, Any]] = []
        self._properties: dict[str, dict[str, str]] = {}
        if path:
            if path.exists():
                self._load()
            self._load_properties()

    def _load_properties(self):
        if not self._path:
            return
        p_path = self._path.parent / "curiosity_properties.json"
        try:
            if p_path.exists():
                self._properties = json.loads(p_path.read_text(encoding="utf-8"))
            else:
                self._properties = {}
        except Exception:
            self._properties = {}

    def save_properties(self):
        if not self._path:
            return
        p_path = self._path.parent / "curiosity_properties.json"
        try:
            p_path.parent.mkdir(parents=True, exist_ok=True)
            p_path.write_text(json.dumps(self._properties, indent=2), encoding="utf-8")
        except Exception:
            pass

    def resolve_property(self, entity: str, prop: str):
        if entity not in self._properties:
            self._properties[entity] = {}
        self._properties[entity][prop] = "resolved"
        self.save_properties()

    def is_resolved(self, entity: str, prop: str) -> bool:
        self._load_properties()
        return self._properties.get(entity, {}).get(prop) == "resolved"

    def register_gap(self, concept_name: str):
        cleaned = concept_name.strip().lower()
        # Clean articles
        cleaned = re.sub(r'^(?:a|an|the)\s+', '', cleaned)
        if not cleaned or len(cleaned) < 2:
            return
        
        # Avoid duplicate gaps
        if any(g["name"] == cleaned for g in self._gaps):
            return

        self._gaps.append({
            "name": cleaned,
            "discovered_at": datetime.now().isoformat()
        })
        self.save()

    def get_active_gap(self) -> Optional[str]:
        if not self._gaps:
            return None
        return self._gaps[-1]["name"]

    def clear_gap(self, concept_name: str):
        cleaned = concept_name.strip().lower()
        self._gaps = [g for g in self._gaps if g["name"] != cleaned]
        self.save()

    def generate_learning_question(self, concept_name: str) -> str:
        # Returns targeted learning question matching:
        # "Yes. I don't currently have a definition for 'concept_name.' How would you define it?"
        display_name = concept_name.replace("_", " ")
        return (
            f"Yes.\n\n"
            f"I don't currently have a definition for \"{display_name}.\"\n\n"
            f"How would you define it?"
        )

    def check_graph_gaps(self, graph, retrieved_notes) -> list[str]:
        """
        Scan retrieved nodes for missing schema properties and generate targeted questions.
        """
        questions = []
        
        # 1. Gather all nodes to check (retrieved nodes plus their direct neighbors)
        check_nodes = set()
        for n in retrieved_notes:
            check_nodes.add(n.node.id)
            for target_id, _ in graph.get_outbound_edges(n.node.id):
                check_nodes.add(target_id)
            for source_id, _ in graph.get_inbound_edges(n.node.id):
                check_nodes.add(source_id)

        # Expand check_nodes to include base nodes for any name nodes in check_nodes
        base_node_ids = set()
        for nid in check_nodes:
            node = graph.get_node(nid)
            if node and node.name.lower().endswith(" name"):
                base_name = node.name[:-5].strip()
                base_nodes = graph.get_node_by_name(base_name)
                if base_nodes:
                    base_node_ids.add(base_nodes[0].id)
        check_nodes.update(base_node_ids)

        # 2. Identify owned pet entities and resolve their names
        owned_pets = [] # list of (owner_id, pet_node_id, display_name)
        for nid in check_nodes:
            node = graph.get_node(nid)
            if not node:
                continue
            
            if not self._is_pet_node(graph, node):
                continue
                
            # Resolve display name
            display_name = node.name
            for target_id, ed in graph.get_outbound_edges(nid):
                if ed.get("relation_type") == "name":
                    t_node = graph.get_node(target_id)
                    if t_node:
                        display_name = t_node.name
                        break
            if display_name == node.name:
                name_node_name = f"{node.name} name"
                name_nodes = graph.get_node_by_name(name_node_name)
                if name_nodes:
                    for target_id, ed in graph.get_outbound_edges(name_nodes[0].id):
                        if ed.get("relation_type") == "is_a":
                            t_node = graph.get_node(target_id)
                            if t_node:
                                display_name = t_node.name
                                break

            # Check if there is an inbound ownership edge pointing to node
            for source_id, edata in graph.get_inbound_edges(nid):
                rel = edata.get("relation_type", "")
                if rel in ("owns", "has_a"):
                    owned_pets.append((source_id, nid, display_name))
                        
            # Check if there is an outbound ownership edge from node
            for target_id, edata in graph.get_outbound_edges(nid):
                rel = edata.get("relation_type", "")
                if rel in ("belongs_to", "owned_by"):
                    owned_pets.append((target_id, nid, display_name))

        # Deduplicate owned pets
        seen_pets = set()
        unique_owned_pets = []
        for owner_id, pet_id, display_name in owned_pets:
            key = (owner_id, pet_id)
            if key not in seen_pets:
                seen_pets.add(key)
                unique_owned_pets.append((owner_id, pet_id, display_name))

        # 3. For each owned entity, check for duration, breed, age gaps
        for owner_id, pet_id, display_name in unique_owned_pets:
            pet_node = graph.get_node(pet_id)
            owner_node = graph.get_node(owner_id)
            if not pet_node or not owner_node:
                continue
            
            # Find display name node ID
            display_name_id = None
            display_name_nodes = graph.get_node_by_name(display_name)
            if display_name_nodes:
                display_name_id = display_name_nodes[0].id
                
            # Check content of owner and pet nodes, and the display name node (if separate)
            check_contents = [pet_node.content, owner_node.content]
            if display_name_id:
                check_contents.append(graph.get_node(display_name_id).content)
                
            name_node_name = f"{pet_node.name} name"
            name_nodes = graph.get_node_by_name(name_node_name)
            if name_nodes:
                check_contents.append(name_nodes[0].content)
                
            # Collect contents of all memory/observation nodes mentioning either the pet or display name
            nodes_to_check_edges = [pet_id]
            if display_name_id:
                nodes_to_check_edges.append(display_name_id)
                
            for nid_to_check in nodes_to_check_edges:
                for source_id, edata in graph.get_inbound_edges(nid_to_check):
                    if edata.get("relation_type") == "mentions":
                        src_node = graph.get_node(source_id)
                        if src_node and src_node.content:
                            check_contents.append(src_node.content)

            # Check if we already have duration/time info
            has_duration = False
            for content in check_contents:
                content_lower = content.lower()
                if any(w in content_lower for w in ("how long", "year", "since", "bought", "adopted", "had " + display_name.lower())):
                    has_duration = True
            
            if not has_duration and not self.is_resolved(display_name, "ownership_duration"):
                questions.append(f"How long have you had {display_name}?")
                
            # Check if breed is known
            has_breed = False
            has_age = False
            
            for nid_to_check in nodes_to_check_edges:
                for target_id, edata in graph.get_outbound_edges(nid_to_check):
                    rel = edata.get("relation_type", "")
                    target_node = graph.get_node(target_id)
                    if target_node:
                        t_name = target_node.name.lower()
                        if rel == "is_a" and t_name not in ("dog", "cat", "pet", "animal", "entity"):
                            if self._inherits_from_any(graph, target_node, ("dog", "cat", "pet")):
                                has_breed = True
                        if "breed" in t_name or rel == "breed":
                            has_breed = True
                        if "age" in t_name or "year" in t_name or rel == "age":
                            has_age = True

            # Also check text content for breed or age keywords
            for content in check_contents:
                content_lower = content.lower()
                if any(w in content_lower for w in ("breed", "mix", "pitbull", "shepherd", "retriever", "bulldog", "poodle")):
                    has_breed = True
                if any(w in content_lower for w in ("years old", "age:", "old")):
                    has_age = True

            if not has_breed and not self.is_resolved(display_name, "breed"):
                questions.append(f"What breed is {display_name}?")
            elif not has_age and not self.is_resolved(display_name, "age"):
                questions.append(f"How old is {display_name}?")

        return questions

    def _is_pet_node(self, graph, node) -> bool:
        return self._inherits_from_any(graph, node, ("pet", "dog", "cat"))

    def _inherits_from_any(self, graph, node, targets: tuple[str, ...]) -> bool:
        if node.name.lower() in targets:
            return True
        to_visit = [node.id]
        visited = set()
        while to_visit:
            curr = to_visit.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            curr_node = graph.get_node(curr)
            if curr_node and curr_node.name.lower() in targets:
                return True
            if curr_node:
                for tid, edata in graph.get_outbound_edges(curr):
                    if edata.get("relation_type") == "is_a":
                        to_visit.append(tid)
        return False

    def save(self):
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._gaps, indent=2), encoding="utf-8")

    def _load(self):
        try:
            self._gaps = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            self._gaps = []
