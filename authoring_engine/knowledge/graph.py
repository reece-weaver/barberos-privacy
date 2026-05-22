"""Knowledge graph over entities, motifs, places, and notes.

Edges carry types and confidence. Built from `analyze_text` outputs plus
hand-added relations. The planner uses graph centrality to pick the strongest
images and entities to seed a beat outline; the critic uses contradictions
to catch incoherent claims across drafts.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class GraphNode:
    id: str
    type: str
    label: str
    confidence: float = 1.0
    attributes: dict = field(default_factory=dict)


@dataclass
class GraphEdge:
    src: str
    dst: str
    type: str
    weight: float = 1.0
    confidence: float = 1.0
    attributes: dict = field(default_factory=dict)


class KnowledgeGraph:
    def __init__(self):
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self._adj: dict[str, list[int]] = defaultdict(list)

    # ---- construction ----------------------------------------------------
    def add_node(self, node: GraphNode) -> GraphNode:
        if node.id in self.nodes:
            existing = self.nodes[node.id]
            existing.confidence = max(existing.confidence, node.confidence)
            existing.attributes.update(node.attributes)
            return existing
        self.nodes[node.id] = node
        return node

    def add_edge(
        self,
        src: str,
        dst: str,
        type: str,
        weight: float = 1.0,
        confidence: float = 1.0,
        **attributes,
    ) -> GraphEdge:
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError(f"both endpoints must exist: {src}->{dst}")
        edge = GraphEdge(
            src=src,
            dst=dst,
            type=type,
            weight=weight,
            confidence=confidence,
            attributes=dict(attributes),
        )
        idx = len(self.edges)
        self.edges.append(edge)
        self._adj[src].append(idx)
        self._adj[dst].append(idx)
        return edge

    # ---- ingest helpers --------------------------------------------------
    def ingest_analysis(
        self,
        document_id: str,
        entities: Iterable[str],
        motifs: dict[str, float],
        themes: dict[str, float],
    ) -> None:
        doc_node = self.add_node(
            GraphNode(id=f"doc:{document_id}", type="document", label=document_id)
        )
        for e in entities:
            n = self.add_node(GraphNode(id=f"entity:{e}", type="entity", label=e))
            self.add_edge(doc_node.id, n.id, type="mentions")
        for m, w in motifs.items():
            n = self.add_node(GraphNode(id=f"motif:{m}", type="motif", label=m))
            self.add_edge(doc_node.id, n.id, type="echoes", weight=w)
        for t, w in themes.items():
            n = self.add_node(GraphNode(id=f"theme:{t}", type="theme", label=t))
            self.add_edge(doc_node.id, n.id, type="argues", weight=w)

    # ---- queries ---------------------------------------------------------
    def neighbors(self, node_id: str, edge_type: str | None = None) -> list[tuple[GraphNode, GraphEdge]]:
        out: list[tuple[GraphNode, GraphEdge]] = []
        for idx in self._adj.get(node_id, []):
            edge = self.edges[idx]
            if edge_type and edge.type != edge_type:
                continue
            other_id = edge.dst if edge.src == node_id else edge.src
            other = self.nodes.get(other_id)
            if other:
                out.append((other, edge))
        return out

    def centrality(self) -> dict[str, float]:
        """Weighted degree centrality (cheap stand-in for PageRank, sufficient
        for the size of project corpora the engine targets)."""
        scores: dict[str, float] = defaultdict(float)
        for edge in self.edges:
            scores[edge.src] += edge.weight * edge.confidence
            scores[edge.dst] += edge.weight * edge.confidence
        if not scores:
            return {}
        norm = max(scores.values()) or 1.0
        return {k: v / norm for k, v in scores.items()}

    def top(self, type: str, k: int = 10) -> list[tuple[GraphNode, float]]:
        scored = self.centrality()
        items = [(n, scored.get(n.id, 0.0)) for n in self.nodes.values() if n.type == type]
        items.sort(key=lambda x: -x[1])
        return items[:k]

    def find_contradictions(self) -> list[tuple[GraphEdge, GraphEdge]]:
        """Return pairs of contradicting edges between the same endpoints."""
        pairs: list[tuple[GraphEdge, GraphEdge]] = []
        index: dict[tuple[str, str], list[GraphEdge]] = defaultdict(list)
        for edge in self.edges:
            index[(edge.src, edge.dst)].append(edge)
        for (s, d), edges in index.items():
            if len(edges) < 2:
                continue
            for i in range(len(edges)):
                for j in range(i + 1, len(edges)):
                    if edges[i].type == "contradicts" or edges[j].type == "contradicts":
                        pairs.append((edges[i], edges[j]))
        return pairs

    # ---- persistence -----------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "nodes": [asdict(n) for n in self.nodes.values()],
                    "edges": [asdict(e) for e in self.edges],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        g = cls()
        for n in data.get("nodes", []):
            g.add_node(GraphNode(**n))
        for e in data.get("edges", []):
            try:
                g.add_edge(
                    src=e["src"], dst=e["dst"], type=e["type"],
                    weight=e.get("weight", 1.0),
                    confidence=e.get("confidence", 1.0),
                    **e.get("attributes", {}),
                )
            except KeyError:
                continue
        return g

    # ---- diagnostics ------------------------------------------------------
    def stats(self) -> dict:
        by_type: dict[str, int] = defaultdict(int)
        for n in self.nodes.values():
            by_type[n.type] += 1
        edge_by_type: dict[str, int] = defaultdict(int)
        for e in self.edges:
            edge_by_type[e.type] += 1
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "node_types": dict(by_type),
            "edge_types": dict(edge_by_type),
        }
