"""
Obsidian vault manager — reads and writes knowledge nodes as Obsidian-compatible
markdown files with YAML frontmatter. All relationships, confidence scores, tags,
timestamps, and history are stored explicitly in the frontmatter so the vault is
fully human-readable and inspectable in the Obsidian app.
"""
from __future__ import annotations
import re
import uuid
from pathlib import Path
from datetime import datetime
from typing import Optional

import frontmatter

from .models import KnowledgeNode, KnowledgeEdge, NodeType


VAULT_SUBDIRS: dict[NodeType, str] = {
    NodeType.ENTITY: "entities",
    NodeType.CONCEPT: "concepts",
    NodeType.MEMORY: "memories",
    NodeType.RULE: "rules",
    NodeType.BEHAVIOR: "behaviors",
    NodeType.PROCEDURE: "procedures",
}

# Procedure-specific frontmatter keys preserved verbatim in node.metadata
PROCEDURE_FIELDS = ("triggers", "inputs", "steps", "next", "on_failure")

META_DIR = "meta"
WIKILINK_RE = re.compile(r'\[\[([^\]|#]+?)(?:\|[^\]]*)?\]\]')
UNSAFE_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class VaultManager:
    def __init__(self, vault_path: str):
        self.vault_path = Path(vault_path)
        self._ensure_structure()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _ensure_structure(self):
        for subdir in VAULT_SUBDIRS.values():
            (self.vault_path / subdir).mkdir(parents=True, exist_ok=True)
        (self.vault_path / META_DIR / "trash").mkdir(parents=True, exist_ok=True)

    def _safe_filename(self, name: str) -> str:
        safe = UNSAFE_CHARS_RE.sub("_", name).strip().replace(" ", "_")
        return safe[:120]  # filesystem length guard

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def _node_to_frontmatter(self, node: KnowledgeNode, edges: list[KnowledgeEdge]) -> dict:
        relationships = []
        for edge in edges:
            if edge.source_id == node.id:
                relationships.append({
                    "target": edge.target_id,
                    "type": edge.relation_type,
                    "confidence": round(edge.confidence, 4),
                    "source": edge.source,
                    "created": edge.created_at,
                    "metadata": edge.metadata,
                })
        fm: dict = {
            "id": node.id,
            "type": node.node_type.value,
            "name": node.name,
            "confidence": round(node.confidence, 4),
            "created": node.created_at,
            "modified": datetime.now().isoformat(),
            "source": node.source,
            "tags": node.tags,
            "relationships": relationships,
        }
        if node.history:
            fm["history"] = node.history
        # Preserve procedure-specific fields from metadata
        if node.node_type == NodeType.PROCEDURE:
            for key in PROCEDURE_FIELDS:
                if key in node.metadata:
                    fm[key] = node.metadata[key]
        return fm

    def _serialize_node(self, node: KnowledgeNode, edges: list[KnowledgeEdge]) -> str:
        fm = self._node_to_frontmatter(node, edges)
        post = frontmatter.Post(node.content, **fm)
        return frontmatter.dumps(post)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save_node(self, node: KnowledgeNode, edges: list[KnowledgeEdge]) -> Path:
        subdir = VAULT_SUBDIRS.get(node.node_type, "concepts")
        filename = self._safe_filename(node.name) + ".md"
        file_path = self.vault_path / subdir / filename

        text = self._serialize_node(node, edges)
        file_path.write_text(text, encoding="utf-8")
        node.file_path = str(file_path)
        node.modified_at = datetime.now().isoformat()
        return file_path

    def delete_node(self, node: KnowledgeNode):
        """Soft-delete: move to meta/trash, never discard history."""
        if node.file_path:
            src = Path(node.file_path)
            if src.exists():
                dst = self.vault_path / META_DIR / "trash" / src.name
                src.rename(dst)
                node.file_path = str(dst)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def load_all_nodes(self) -> tuple[list[KnowledgeNode], list[KnowledgeEdge]]:
        """
        Parse every .md file in the vault into KnowledgeNode / KnowledgeEdge pairs.
        Raw edges use target IDs (already resolved) from frontmatter, plus wikilink
        names from content which are resolved to IDs after a full node scan.
        """
        nodes: list[KnowledgeNode] = []
        # raw_edges: (source_id, target_ref, rel_type, confidence, source, is_id)
        raw_edges: list[tuple[str, str, str, float, str, bool]] = []

        for md_file in self.vault_path.rglob("*.md"):
            if ".obsidian" in str(md_file):
                continue
            if "trash" in str(md_file):
                continue
            try:
                post = frontmatter.load(str(md_file))
            except Exception:
                continue

            fm = post.metadata
            if "id" not in fm:
                continue  # not a managed note

            node_type_str = fm.get("type", "concept")
            try:
                node_type = NodeType(node_type_str)
            except ValueError:
                node_type = NodeType.CONCEPT

            node = KnowledgeNode(
                id=str(fm["id"]),
                name=str(fm.get("name", md_file.stem.replace("_", " "))),
                node_type=node_type,
                content=post.content or "",
                tags=[str(t) for t in (fm.get("tags") or [])],
                confidence=float(fm.get("confidence", 1.0)),
                created_at=str(fm.get("created", datetime.now().isoformat())),
                modified_at=str(fm.get("modified", datetime.now().isoformat())),
                source=str(fm.get("source", "vault")),
                file_path=str(md_file),
                metadata=dict(fm),
                history=list(fm.get("history") or []),
            )
            nodes.append(node)

            # Frontmatter relationships (already have IDs)
            for rel in (fm.get("relationships") or []):
                if not isinstance(rel, dict) or "target" not in rel:
                    continue
                raw_edges.append((
                    node.id,
                    str(rel["target"]),
                    str(rel.get("type", "related_to")),
                    float(rel.get("confidence", 1.0)),
                    str(rel.get("source", "vault")),
                    True,   # target is an ID
                    rel.get("metadata", {}),
                ))

            # Wikilinks from content (targets are names, need resolution)
            for match in WIKILINK_RE.finditer(post.content or ""):
                target_name = match.group(1).strip()
                raw_edges.append((
                    node.id,
                    target_name,
                    "related_to",
                    0.7,
                    "wikilink",
                    False,  # target is a name
                    {},
                ))

        # Build resolution maps
        id_set = {n.id for n in nodes}
        name_to_id: dict[str, str] = {}
        for n in nodes:
            name_to_id[n.name.lower()] = n.id
            # Also index by file stem
            if n.file_path:
                stem = Path(n.file_path).stem.lower().replace("_", " ")
                if stem not in name_to_id:
                    name_to_id[stem] = n.id

        edges: list[KnowledgeEdge] = []
        seen_edges: set[tuple[str, str, str]] = set()

        for source_id, target_ref, rel_type, confidence, source, is_id, metadata in raw_edges:
            # Resolve target to an ID
            if is_id:
                target_id = target_ref if target_ref in id_set else None
            else:
                target_id = name_to_id.get(target_ref.lower())
                if not target_id:
                    target_id = name_to_id.get(target_ref.lower().replace(" ", "_"))

            if not target_id or target_id == source_id:
                continue

            key = (source_id, target_id, rel_type)
            if key in seen_edges:
                continue
            seen_edges.add(key)

            edges.append(KnowledgeEdge(
                source_id=source_id,
                target_id=target_id,
                relation_type=rel_type,
                confidence=confidence,
                source=source,
                metadata=metadata or {},
            ))

        return nodes, edges

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def record_history(self, node: KnowledgeNode, action: str, detail: dict):
        """Append an auditable history entry to a node."""
        node.history.append({
            "timestamp": datetime.now().isoformat(),
            "action": action,
            **detail,
        })
        node.modified_at = datetime.now().isoformat()

    def get_all_edges_for_node(self, node: KnowledgeNode, graph) -> list[KnowledgeEdge]:
        """Helper: rebuild KnowledgeEdge list from the live graph for a save operation."""
        edges = []
        for target_id, edata in graph.get_outbound_edges(node.id):
            edges.append(KnowledgeEdge(
                source_id=node.id,
                target_id=target_id,
                relation_type=edata.get("relation_type", "related_to"),
                confidence=edata.get("confidence", 1.0),
                source=edata.get("source", "graph"),
                created_at=edata.get("created_at", datetime.now().isoformat()),
            ))
        return edges
