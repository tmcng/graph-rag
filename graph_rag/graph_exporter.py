"""Chuẩn hóa, tính thống kê và xuất đồ thị LightRAG (.graphml) tương thích graph_analysis & evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import networkx as nx


def _safe_float(val: Any, default: float = 1.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _sanitize_attr(val: Any) -> str | int | float | bool:
    if val is None:
        return ""
    if isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, (list, tuple, set)):
        return ", ".join(str(x) for x in val)
    return str(val)


def load_lightrag_graph(index_dir: str | Path) -> nx.Graph:
    """Đọc graph_chunk_entity_relation.graphml của LightRAG và chuẩn hóa thuộc tính cho graph_analysis."""
    graph_path = Path(index_dir) / "graph_chunk_entity_relation.graphml"
    if not graph_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file đồ thị LightRAG tại: {graph_path}")

    raw_graph = nx.read_graphml(graph_path)
    G = nx.Graph()

    for node_id, data in raw_graph.nodes(data=True):
        clean_id = str(node_id).strip('"')
        G.add_node(
            clean_id,
            entity_type=str(_sanitize_attr(data.get("entity_type", "OTHER"))).upper(),
            description=str(_sanitize_attr(data.get("description", ""))),
            source_id=str(_sanitize_attr(data.get("source_id", ""))),
        )

    for u, v, data in raw_graph.edges(data=True):
        cu = str(u).strip('"')
        cv = str(v).strip('"')
        if cu == cv:
            continue
        keywords = str(_sanitize_attr(data.get("keywords", "")))
        relation = str(_sanitize_attr(data.get("relation") or keywords or "RELATED_TO"))
        weight = _safe_float(data.get("weight", 1.0), default=1.0)
        desc = str(_sanitize_attr(data.get("description", "")))
        source_id = str(_sanitize_attr(data.get("source_id", "")))

        if G.has_edge(cu, cv):
            G[cu][cv]["weight"] = float(G[cu][cv].get("weight", 1.0)) + weight
        else:
            G.add_edge(
                cu,
                cv,
                relation=relation,
                keywords=keywords,
                description=desc,
                weight=weight,
                source_id=source_id,
            )

    return G


def compute_graph_stats(G: nx.Graph, top_n: int = 10) -> Dict[str, Any]:
    """Tính các chỉ số Data Mining cốt lõi trên đồ thị."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    if n_nodes == 0:
        return {
            "num_nodes": 0,
            "num_edges": 0,
            "avg_degree": 0.0,
            "avg_clustering": 0.0,
            "density": 0.0,
            "num_connected_components": 0,
            "largest_component_size": 0,
            "top_entities_by_degree": [],
        }

    degrees = [d for _, d in G.degree()]
    components = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
    top_entities = [
        {
            "entity": node,
            "degree": deg,
            "entity_type": G.nodes[node].get("entity_type", "OTHER"),
        }
        for node, deg in sorted(G.degree(), key=lambda x: x[1], reverse=True)[:top_n]
    ]
    return {
        "num_nodes": n_nodes,
        "num_edges": n_edges,
        "avg_degree": round(sum(degrees) / n_nodes, 4),
        "avg_clustering": round(nx.average_clustering(G) if n_nodes >= 2 else 0.0, 4),
        "density": round(nx.density(G) if n_nodes >= 2 else 0.0, 6),
        "num_connected_components": len(components),
        "largest_component_size": components[0] if components else 0,
        "top_entities_by_degree": top_entities,
    }


def extract_query_subgraph(
    G: nx.Graph,
    entity_names: Iterable[str],
    hops: int = 1,
) -> Dict[str, Any]:
    """Trích đồ thị con k-hop quanh các thực thể truy xuất được (định dạng JSON-serializable)."""
    lower_map = {str(n).lower(): n for n in G.nodes()}
    seeds = set()
    for name in entity_names:
        clean = str(name).strip('"').strip()
        if clean in G:
            seeds.add(clean)
        elif clean.lower() in lower_map:
            seeds.add(lower_map[clean.lower()])

    if not seeds:
        return {"nodes": [], "edges": []}

    visited = set(seeds)
    frontier = set(seeds)
    for _ in range(max(0, hops)):
        next_frontier = set()
        for node in frontier:
            next_frontier.update(G.neighbors(node))
        visited.update(next_frontier)
        frontier = next_frontier

    sub = G.subgraph(visited)
    edges = [
        {
            "source": str(u),
            "target": str(v),
            "relation": str(attrs.get("relation") or attrs.get("keywords") or "RELATED_TO"),
        }
        for u, v, attrs in sub.edges(data=True)
    ]
    return {
        "nodes": [str(n) for n in sub.nodes()],
        "edges": edges,
    }


def export_graph_for_analysis(
    index_dir: str | Path,
    output_graphml_path: str | Path,
    also_export_stats: bool = True,
) -> Dict[str, Any]:
    """Xuất file .graphml sạch (ví dụ tới artifacts/graph_rag/graph_chunk_entity_relation.graphml)."""
    G = load_lightrag_graph(index_dir)
    out_path = Path(output_graphml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clean_G = nx.Graph()
    for n, attrs in G.nodes(data=True):
        clean_G.add_node(str(n), **{k: _sanitize_attr(v) for k, v in attrs.items()})
    for u, v, attrs in G.edges(data=True):
        clean_G.add_edge(str(u), str(v), **{k: _sanitize_attr(v) for k, v in attrs.items()})

    nx.write_graphml(clean_G, out_path, encoding="utf-8")
    stats = compute_graph_stats(clean_G)

    stats_path = None
    if also_export_stats:
        stats_path = out_path.with_name(f"{out_path.stem}_stats.json")
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "graphml_path": str(out_path),
        "stats_path": str(stats_path) if stats_path else None,
        "stats": stats,
    }
