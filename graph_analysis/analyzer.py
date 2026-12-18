"""Phân tích cấu trúc đồ thị tri thức (Data Mining), phát hiện cộng đồng Leiden và HippoRAG PPR."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import numpy as np

from evaluation.graph_metrics import compute_graph_metrics, load_graph_file

# Số liệu đối chiếu từ bài báo "When to use Graphs in RAG" (arXiv:2506.05690v3, Kết quả 3 & 4)
PAPER_GRAPH_BENCHMARK: dict[str, dict[str, Any]] = {
    "HippoRAG2": {
        "avg_degree_novel": 8.75,
        "avg_degree_medical": 13.31,
        "avg_clustering_novel": 0.657,
        "avg_clustering_medical": 0.497,
        "token_ratio_vs_rag": 1.1,
        "algorithm": "Personalized PageRank",
    },
    "Fast-GraphRAG": {
        "avg_degree_novel": 3.19,
        "avg_degree_medical": 5.50,
        "avg_clustering_novel": 0.324,
        "avg_clustering_medical": 0.347,
        "token_ratio_vs_rag": 4.8,
        "algorithm": "PageRank",
    },
    "LightRAG": {
        "avg_degree_novel": 2.10,
        "avg_degree_medical": 2.58,
        "avg_clustering_novel": 0.212,
        "avg_clustering_medical": 0.139,
        "token_ratio_vs_rag": 114.7,
        "algorithm": "Đồ thị thực thể + quan hệ (2 mức)",
    },
    "HippoRAG": {
        "avg_degree_novel": 1.73,
        "avg_degree_medical": 2.06,
        "avg_clustering_novel": 0.100,
        "avg_clustering_medical": 0.087,
        "token_ratio_vs_rag": 8.2,
        "algorithm": "Personalized PageRank",
    },
    "MS-GraphRAG": {
        "avg_degree_novel": 1.48,
        "avg_degree_medical": 1.82,
        "avg_clustering_novel": 0.315,
        "avg_clustering_medical": 0.300,
        "token_ratio_vs_rag": 44.0,
        "token_ratio_global_vs_rag": 377.0,
        "algorithm": "Leiden (Local / Global)",
    },
}

_VIETNAMESE_STOPWORDS = {
    "là", "và", "của", "trong", "cho", "với", "từ", "được", "nào", "những", "các",
    "một", "có", "không", "tại", "khi", "về", "đến", "năm", "này", "đó", "để",
    "theo", "như", "trên", "dưới", "gì", "ai", "bao", "nhiêu", "vì", "sao", "hãy",
    "tóm", "tắt", "viết", "nhà", "vua", "triều", "ông", "bà", "người", "bộ", "cuộc",
    "lần", "đầu", "cuối", "sau", "trước", "giữa", "bởi", "làm", "ra", "vào", "đã",
    "đang", "sẽ", "bị", "do", "hay", "hoặc", "nên", "nếu", "thì", "mà", "còn",
}


def _strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt để hỗ trợ so khớp gần đúng khi truy vấn."""
    normalized = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _tokenize_vi(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = re.findall(r"[\w]+", _normalize_text(text))
    if not remove_stopwords:
        return tokens
    return [tok for tok in tokens if len(tok) >= 2 and tok not in _VIETNAMESE_STOPWORDS]


def _prepare_simple_undirected(graph_input: nx.Graph | str | Path) -> nx.Graph:
    graph = load_graph_file(graph_input) if isinstance(graph_input, (str, Path)) else nx.Graph(graph_input)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    return graph


def detect_leiden_communities(graph: nx.Graph, seed: int = 42) -> dict[str, Any]:
    """Phát hiện cộng đồng bằng Leiden (ưu tiên igraph+leidenalg), trả về mapping node -> community_id."""
    if graph.number_of_nodes() == 0:
        return {
            "algorithm": "none",
            "num_communities": 0,
            "modularity": 0.0,
            "node_to_community": {},
            "communities": [],
        }

    nodes = list(graph.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    raw_groups: list[list[str]] = []
    algorithm = "leiden"
    modularity = 0.0

    try:
        import igraph as ig  # type: ignore
        import leidenalg  # type: ignore

        edges = [(node_to_idx[u], node_to_idx[v]) for u, v in graph.edges() if u != v]
        ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.ModularityVertexPartition,
            seed=seed,
        )
        modularity = float(partition.modularity)
        for comm in partition:
            raw_groups.append([str(nodes[idx]) for idx in comm])
    except ImportError:
        algorithm = "louvain_fallback"
        communities = list(nx.community.louvain_communities(graph, seed=seed))
        modularity = (
            float(nx.community.modularity(graph, communities))
            if graph.number_of_edges() > 0
            else 0.0
        )
        raw_groups = [[str(n) for n in comm] for comm in communities]

    # Sắp xếp cộng đồng theo kích thước giảm dần để màu sắc hiển thị ổn định
    raw_groups.sort(key=len, reverse=True)
    degrees = dict(graph.degree())

    node_to_community: dict[str, int] = {}
    community_summaries: list[dict[str, Any]] = []
    for cid, members in enumerate(raw_groups):
        sorted_members = sorted(members, key=lambda n: (-degrees.get(n, 0), n))
        for member in sorted_members:
            node_to_community[member] = cid
        community_summaries.append(
            {
                "community_id": cid,
                "size": len(sorted_members),
                "top_nodes": sorted_members[:8],
            }
        )

    return {
        "algorithm": algorithm,
        "num_communities": len(community_summaries),
        "modularity": round(modularity, 4),
        "node_to_community": node_to_community,
        "communities": community_summaries,
    }


def run_personalized_pagerank(
    graph: nx.Graph,
    seed_nodes: list[str],
    alpha: float = 0.85,
    top_k: int = 15,
) -> list[tuple[str, float]]:
    """Chạy Personalized PageRank mô phỏng bước lan truyền trí nhớ của HippoRAG."""
    if graph.number_of_nodes() == 0:
        return []

    valid_seeds = [str(n) for n in seed_nodes if graph.has_node(n)]
    personalization: Optional[dict[Any, float]] = None
    if valid_seeds:
        weight = 1.0 / len(valid_seeds)
        personalization = {node: (weight if str(node) in valid_seeds else 0.0) for node in graph.nodes()}

    try:
        scores = nx.pagerank(graph, alpha=alpha, personalization=personalization, weight="weight")
    except Exception:
        scores = nx.pagerank(graph, alpha=alpha, personalization=personalization)

    ranked = sorted(((str(k), float(v)) for k, v in scores.items()), key=lambda x: (-x[1], x[0]))
    return ranked[:top_k]


def compute_extended_graph_analysis(
    graph_input: nx.Graph | str | Path,
    top_k: int = 15,
) -> dict[str, Any]:
    """Tính đầy đủ các chỉ số Data Mining, phân bố bậc, trung tâm và đối chiếu bài báo."""
    graph = _prepare_simple_undirected(graph_input)
    base_metrics = compute_graph_metrics(graph)
    leiden_info = detect_leiden_communities(graph)

    num_nodes = graph.number_of_nodes()
    if num_nodes == 0:
        return {
            "metrics": base_metrics,
            "leiden": leiden_info,
            "degree_stats": {"median": 0.0, "p90": 0.0, "max": 0, "histogram": {}},
            "top_by_degree": [],
            "top_by_pagerank": [],
            "top_by_betweenness": [],
            "entity_type_counts": {},
            "paper_comparison": PAPER_GRAPH_BENCHMARK,
        }

    degrees = [int(deg) for _, deg in graph.degree()]
    deg_hist = dict(sorted(Counter(degrees).items()))
    deg_array = np.array(degrees, dtype=float)

    degree_dict = {str(n): int(d) for n, d in graph.degree()}
    try:
        pr_dict = {str(k): float(v) for k, v in nx.pagerank(graph, weight="weight").items()}
    except Exception:
        pr_dict = {str(k): float(v) for k, v in nx.pagerank(graph).items()}

    if num_nodes > 300:
        btw_raw = nx.betweenness_centrality(graph, k=min(200, num_nodes), seed=42)
    else:
        btw_raw = nx.betweenness_centrality(graph)
    btw_dict = {str(k): float(v) for k, v in btw_raw.items()}

    node_to_comm = leiden_info["node_to_community"]

    def _top_records(score_map: dict[str, float | int], decimals: int = 4) -> list[dict[str, Any]]:
        ordered = sorted(score_map.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        rows: list[dict[str, Any]] = []
        for node, val in ordered:
            attrs = graph.nodes[node]
            rows.append(
                {
                    "node": node,
                    "score": round(float(val), decimals) if isinstance(val, float) else int(val),
                    "degree": degree_dict.get(node, 0),
                    "community_id": node_to_comm.get(node, -1),
                    "entity_type": str(attrs.get("entity_type") or "UNKNOWN"),
                }
            )
        return rows

    component_sizes = Counter(map(len, nx.connected_components(graph)))
    core = Counter(nx.core_number(graph).values())
    isolated_types = Counter(graph.nodes[n].get("entity_type") or "UNKNOWN" for n in nx.isolates(graph))
    type_counter: Counter[str] = Counter()
    for _, attrs in graph.nodes(data=True):
        etype = str(attrs.get("entity_type") or "UNKNOWN").strip() or "UNKNOWN"
        type_counter[etype] += 1

    return {
        "metrics": base_metrics,
        "leiden": leiden_info,
        "degree_stats": {
            "median": round(float(np.median(deg_array)), 2),
            "p90": round(float(np.percentile(deg_array, 90)), 2),
            "max": int(np.max(deg_array)),
            "histogram": deg_hist,
        },
        "top_by_degree": _top_records(degree_dict, decimals=0),
        "top_by_pagerank": _top_records(pr_dict, decimals=5),
        "top_by_betweenness": _top_records(btw_dict, decimals=4),
        "entity_type_counts": dict(type_counter.most_common()),
        "isolated_types": dict(isolated_types.most_common()),
        "component_sizes": dict(sorted(component_sizes.items())),
        "core_numbers": dict(sorted(core.items())),
        "paper_comparison": PAPER_GRAPH_BENCHMARK,
    }


def extract_query_subgraph(
    graph: nx.Graph,
    query_text: str,
    retrieved_entities: Optional[list[str]] = None,
    hops: int = 1,
    max_nodes: int = 40,
) -> dict[str, Any]:
    """Tìm thực thể khớp câu hỏi, chạy Personalized PageRank và trích xuất subgraph liên quan."""
    if graph.number_of_nodes() == 0:
        return {
            "matched_nodes": [],
            "query_matched_nodes": [],
            "neighbor_nodes": [],
            "subgraph": nx.Graph(),
            "ppr_scores": [],
            "paths": [],
        }

    q_norm = _normalize_text(query_text)
    q_plain = _strip_accents(q_norm)
    q_tokens = set(_tokenize_vi(query_text))
    q_plain_tokens = {_strip_accents(t) for t in q_tokens}

    matched_scores: dict[str, float] = defaultdict(float)

    # So khớp trực tiếp câu hỏi trước khi thêm thực thể từ pipeline GraphRAG.
    for node, attrs in graph.nodes(data=True):
        node_str = str(node)
        node_norm = _normalize_text(node_str)
        node_plain = _strip_accents(node_norm)
        # Bỏ phần trong ngoặc để bắt tên chính (VD: "Hòa ước Nhâm Tuất (1862)")
        core_norm = re.sub(r"\s*\([^)]*\)", "", node_norm).strip()
        core_plain = _strip_accents(core_norm)

        if len(node_norm) >= 3 and node_norm in q_norm:
            matched_scores[node_str] += 6.0 + len(node_norm) * 0.05
        elif len(core_norm) >= 4 and core_norm in q_norm:
            matched_scores[node_str] += 5.0 + len(core_norm) * 0.05
        elif len(node_plain) >= 4 and node_plain in q_plain:
            matched_scores[node_str] += 4.5
        elif len(core_plain) >= 5 and core_plain in q_plain:
            matched_scores[node_str] += 4.0

        node_tokens = set(_tokenize_vi(node_str))
        if node_tokens and q_tokens:
            overlap = len(node_tokens & q_tokens) / max(1, len(node_tokens))
            if overlap >= 0.5:
                matched_scores[node_str] += 2.5 * overlap
        else:
            node_plain_tokens = {_strip_accents(t) for t in node_tokens}
            if node_plain_tokens and q_plain_tokens:
                overlap_p = len(node_plain_tokens & q_plain_tokens) / max(1, len(node_plain_tokens))
                if overlap_p >= 0.6:
                    matched_scores[node_str] += 1.5 * overlap_p

        desc = _normalize_text(str(attrs.get("description") or ""))
        if desc and q_tokens:
            desc_tokens = set(_tokenize_vi(desc))
            common = q_tokens & desc_tokens
            if len(common) >= 2:
                matched_scores[node_str] += min(2.5, 0.6 * len(common))

    query_ranked = sorted(matched_scores.items(), key=lambda x: (-x[1], -graph.degree(x[0]), x[0]))
    query_matched_nodes = [n for n, score in query_ranked if score >= 1.5][:8]

    # Ưu tiên thêm thực thể trả về trực tiếp từ GraphRAG nếu có.
    if retrieved_entities:
        norm_to_node = {_normalize_text(str(n)): str(n) for n in graph.nodes()}
        plain_to_node = {_strip_accents(_normalize_text(str(n))): str(n) for n in graph.nodes()}
        for ent in retrieved_entities:
            ent_norm = _normalize_text(str(ent))
            ent_plain = _strip_accents(ent_norm)
            if ent_norm in norm_to_node:
                matched_scores[norm_to_node[ent_norm]] += 10.0
            elif ent_plain in plain_to_node:
                matched_scores[plain_to_node[ent_plain]] += 8.0

    ranked_matches = sorted(matched_scores.items(), key=lambda x: (-x[1], -graph.degree(x[0]), x[0]))
    matched_nodes = [n for n, score in ranked_matches if score >= 1.5][:8]

    # Fallback: nếu câu hỏi hoàn toàn không khớp tên thực thể nào, chọn top-2 hub theo PageRank
    if not matched_nodes:
        fallback_ppr = run_personalized_pagerank(graph, seed_nodes=[], top_k=min(2, graph.number_of_nodes()))
        matched_nodes = [n for n, _ in fallback_ppr]

    # 3. Chạy Personalized PageRank từ matched_nodes (HippoRAG-style)
    ppr_scores = run_personalized_pagerank(
        graph,
        seed_nodes=matched_nodes,
        alpha=0.85,
        top_k=max(max_nodes, 20),
    )

    # 4. Mở rộng k-hop quanh matched_nodes, giữ ưu tiên theo PPR nếu vượt quá max_nodes
    hop_nodes: set[str] = set(matched_nodes)
    frontier: set[str] = set(matched_nodes)
    for _ in range(max(1, hops)):
        next_frontier: set[str] = set()
        for u in frontier:
            if graph.has_node(u):
                for v in graph.neighbors(u):
                    v_str = str(v)
                    if v_str not in hop_nodes:
                        next_frontier.add(v_str)
        hop_nodes.update(next_frontier)
        frontier = next_frontier

    ppr_rank_map = {n: s for n, s in ppr_scores}
    selected_nodes: list[str] = list(matched_nodes)
    candidates = [n for n in hop_nodes if n not in set(matched_nodes)]
    candidates.sort(key=lambda n: (-ppr_rank_map.get(n, 0.0), -graph.degree(n), n))
    remaining_slots = max(0, max_nodes - len(selected_nodes))
    selected_nodes.extend(candidates[:remaining_slots])

    selected_set = set(selected_nodes)
    neighbor_nodes = [n for n in selected_nodes if n not in set(matched_nodes)]
    subgraph = graph.subgraph(selected_set).copy()

    # 5. Trích xuất các quan hệ nổi bật (ưu tiên cạnh chạm tới matched_nodes)
    matched_set = set(matched_nodes)
    edge_records: list[tuple[int, float, str]] = []
    for u, v, attrs in subgraph.edges(data=True):
        touch_score = int(str(u) in matched_set) + int(str(v) in matched_set)
        rel = str(attrs.get("relation") or attrs.get("keywords") or "LIÊN_QUAN").strip()
        desc = str(attrs.get("description") or "").strip()
        weight = float(attrs.get("weight", 1.0)) if attrs.get("weight") is not None else 1.0
        text = f"{u} —[{rel}]→ {v}" + (f": {desc}" if desc else "")
        edge_records.append((touch_score, weight, text))

    edge_records.sort(key=lambda x: (-x[0], -x[1], x[2]))
    paths = [item[2] for item in edge_records[:25]]

    return {
        "matched_nodes": matched_nodes,
        "query_matched_nodes": query_matched_nodes,
        "neighbor_nodes": neighbor_nodes,
        "subgraph": subgraph,
        "ppr_scores": ppr_scores[:20],
        "paths": paths,
    }


def render_graph_analysis_markdown(analysis: dict[str, Any], graph_name: str) -> str:
    """Xuất báo cáo Markdown tóm tắt chỉ số cấu trúc đồ thị & đối chiếu với bài báo."""
    m = analysis["metrics"]
    leiden = analysis["leiden"]
    deg = analysis["degree_stats"]

    lines = [
        f"# Phân tích cấu trúc đồ thị tri thức: `{graph_name}`",
        "",
        "## 1. Chỉ số tổng quan (Data Mining)",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---:|",
        f"| Số đỉnh (Nodes) | {m['num_nodes']:,} |",
        f"| Số cạnh (Edges) | {m['num_edges']:,} |",
        f"| Bậc trung bình (Avg Degree) | {m['avg_degree']:.4f} |",
        f"| Trung vị / P90 / Max bậc | {deg['median']} / {deg['p90']} / {deg['max']} |",
        f"| Hệ số phân cụm TB (Avg Clustering) | {m['avg_clustering']:.4f} |",
        f"| Mật độ đồ thị (Density) | {m['density']:.6f} |",
        f"| Đỉnh cô lập | {m.get('isolated_nodes', 0):,} ({m.get('isolated_nodes', 0)/max(1, m['num_nodes']):.2%}) |",
        f"| Số thành phần liên thông | {m['num_connected_components']} |",
        f"| Thành phần liên thông lớn nhất | {m['largest_component_nodes']} ({m['largest_component_ratio'] * 100:.1f}%) |",
        f"| Thuật toán phát hiện cộng đồng | `{leiden['algorithm']}` |",
        f"| Số cộng đồng | {leiden['num_communities']} |",
        f"| Modularity | {leiden['modularity']:.4f} |",
        "",
        "## 2. Đối chiếu với bài báo *When to use Graphs in RAG* (ICLR 2026)",
        "",
        "| Phương pháp / Bộ dữ liệu | Bậc TB | Hệ số phân cụm TB | Tỉ lệ Token so với RAG |",
        "|---|---:|---:|---:|",
        f"| **`{graph_name}` (Tiếng Việt - Nhà Nguyễn)** | **{m['avg_degree']:.2f}** | **{m['avg_clustering']:.3f}** | — |",
    ]

    for method, ref in analysis["paper_comparison"].items():
        lines.append(
            f"| {method} (Novel / Medical) | {ref['avg_degree_novel']:.2f} / {ref['avg_degree_medical']:.2f} | "
            f"{ref['avg_clustering_novel']:.3f} / {ref['avg_clustering_medical']:.3f} | "
            f"×{ref['token_ratio_vs_rag']} |"
        )

    lines.extend(["", "## 3. Các thực thể trung tâm", "",
                  "| Hạng | Theo bậc | Theo PageRank | Theo trung tâm trung gian |",
                  "|---:|---|---|---|"])
    for rank, rows in enumerate(zip(analysis["top_by_degree"], analysis["top_by_pagerank"],
                                    analysis["top_by_betweenness"]), 1):
        if rank > 10:
            break
        lines.append(f"| {rank} | " + " | ".join(f"{r['node']} ({r['score']})" for r in rows) + " |")
    if m["num_nodes"] > 300:
        lines.extend(["", "Trung tâm trung gian được ước lượng từ 200 đỉnh, seed 42."])
    lines.extend(["", "## 4. Mức độ phân mảnh", "",
                  "| Loại thực thể | Tổng | Cô lập | Tỷ lệ trong loại |", "|---|---:|---:|---:|"])
    for name, n in analysis["entity_type_counts"].items():
        count = analysis["isolated_types"].get(name, 0)
        lines.append(f"| {name} | {n} | {count} | {count/n:.1%} |")
    for title, key in [("Kích thước thành phần → số thành phần", "component_sizes"),
                       ("Chỉ số lõi k → số đỉnh có chỉ số đó", "core_numbers")]:
        lines.extend(["", title, "", ", ".join(f"{k} → {v}" for k,v in analysis.get(key, {}).items())])
    lines.extend(["", "Đỉnh cô lập không tham gia đường đi qua cạnh. Truy xuất vector vẫn có thể tìm được nội dung liên quan.",
                  "Cộng đồng và thành phần liên thông là hai khái niệm khác nhau. So sánh với bài báo chỉ mang tính mô tả.", ""])
    return "\n".join(lines)
