"""Tính toán các chỉ số cấu trúc đồ thị tri thức (Data Mining) theo bài báo GraphRAG-Bench."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx


def load_graph_file(graph_path: str | Path) -> nx.Graph:
    """Đọc đồ thị từ file .graphml, .gml hoặc .json (node-link) và chuẩn hóa về đồ thị vô hướng đơn."""
    path = Path(graph_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file đồ thị: {path}")

    suffix = path.suffix.lower()
    if suffix == ".graphml":
        raw_graph = nx.read_graphml(path)
    elif suffix == ".gml":
        raw_graph = nx.read_gml(path)
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        raw_graph = nx.node_link_graph(payload)
    else:
        raise ValueError(f"Định dạng đồ thị chưa hỗ trợ: '{suffix}' (hỗ trợ .graphml, .gml, .json)")

    if raw_graph.is_directed() or raw_graph.is_multigraph():
        return nx.Graph(raw_graph)
    return raw_graph


def _detect_communities(graph: nx.Graph) -> dict[str, Any]:
    """Phát hiện cộng đồng ưu tiên Leiden (igraph + leidenalg), fallback sang NetworkX Louvain."""
    if graph.number_of_nodes() == 0:
        return {
            "community_algorithm": "none",
            "num_communities": 0,
            "modularity": 0.0,
            "top_community_sizes": [],
        }

    try:
        import igraph as ig  # type: ignore
        import leidenalg  # type: ignore

        nodes = list(graph.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        edges = [(node_to_idx[u], node_to_idx[v]) for u, v in graph.edges() if u != v]

        ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
        partition = leidenalg.find_partition(ig_graph, leidenalg.ModularityVertexPartition, seed=42)
        sizes = sorted((len(comm) for comm in partition), reverse=True)
        return {
            "community_algorithm": "leiden",
            "num_communities": len(partition),
            "modularity": round(float(partition.modularity), 4),
            "top_community_sizes": sizes[:10],
        }
    except ImportError:
        pass

    communities = list(nx.community.louvain_communities(graph, seed=42))
    modularity = nx.community.modularity(graph, communities) if graph.number_of_edges() > 0 else 0.0
    sizes = sorted((len(comm) for comm in communities), reverse=True)
    return {
        "community_algorithm": "louvain_fallback (cài igraph + leidenalg để chạy Leiden)",
        "num_communities": len(communities),
        "modularity": round(float(modularity), 4),
        "top_community_sizes": sizes[:10],
    }


def compute_graph_metrics(graph_input: nx.Graph | str | Path) -> dict[str, Any]:
    """Tính số đỉnh, số cạnh, bậc TB, hệ số phân cụm TB, thành phần liên thông và cộng đồng."""
    graph = load_graph_file(graph_input) if isinstance(graph_input, (str, Path)) else nx.Graph(graph_input)
    # Loại bỏ self-loop để bậc TB và hệ số phân cụm phản ánh đúng cấu trúc liên kết thực thể
    graph.remove_edges_from(nx.selfloop_edges(graph))

    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()

    if num_nodes == 0:
        return {
            "num_nodes": 0,
            "num_edges": 0,
            "avg_degree": 0.0,
            "max_degree": 0,
            "avg_clustering": 0.0,
            "density": 0.0,
            "num_connected_components": 0,
            "largest_component_nodes": 0,
            "largest_component_ratio": 0.0,
            "community_algorithm": "none",
            "num_communities": 0,
            "modularity": 0.0,
            "top_community_sizes": [],
        }

    degrees = [deg for _, deg in graph.degree()]
    avg_degree = (2.0 * num_edges) / num_nodes
    avg_clustering = nx.average_clustering(graph)
    density = nx.density(graph)
    components = list(nx.connected_components(graph))
    largest_cc = max((len(c) for c in components), default=0)

    degree_dist = Counter(degrees)
    isolated_nodes = degree_dist.get(0, 0)
    comm_info = _detect_communities(graph)

    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "avg_degree": round(avg_degree, 4),
        "max_degree": max(degrees, default=0),
        "isolated_nodes": isolated_nodes,
        "avg_clustering": round(float(avg_clustering), 4),
        "density": round(float(density), 6),
        "num_connected_components": len(components),
        "largest_component_nodes": largest_cc,
        "largest_component_ratio": round(largest_cc / num_nodes, 4),
        **comm_info,
    }
