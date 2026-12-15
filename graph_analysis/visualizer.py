"""Trực quan hóa đồ thị tương tác (PyVis) và xuất biểu đồ báo cáo 300 DPI (Matplotlib) theo phong cách FreeHand."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from pyvis.network import Network

COMMUNITY_PALETTE = [
    "#38bdf8",  # sky
    "#f59e0b",  # amber
    "#10b981",  # emerald
    "#8b5cf6",  # violet
    "#ec4899",  # pink
    "#14b8a6",  # teal
    "#6366f1",  # indigo
    "#f97316",  # orange
    "#06b6d4",  # cyan
    "#84cc16",  # lime
    "#64748b",  # slate
    "#ef4444",  # red
]

INK_COLOR = "#25282e"
MUTED_COLOR = "#636872"
HAIR_COLOR = "#d5d9df"
GRID_COLOR = "#e3ebf6"
FH_MAGENTA = "#d92a5e"
FH_CORAL = "#f8436f"
FH_YELLOW = "#ffe872"
GRAY_BAR = "#c7ccd3"
DARK_GRAY_BAR = "#8b919b"


def _community_color(comm_id: int) -> str:
    if comm_id < 0:
        return "#94a3b8"
    return COMMUNITY_PALETTE[comm_id % len(COMMUNITY_PALETTE)]


def _select_display_nodes(
    graph: nx.Graph,
    highlight_set: set[str],
    neighbor_set: set[str],
    max_nodes: int,
) -> list[str]:
    """Chọn danh sách đỉnh hiển thị ưu tiên nút highlight, lân cận và hub bậc cao."""
    all_nodes = [str(n) for n in graph.nodes()]
    if len(all_nodes) <= max_nodes:
        return all_nodes

    selected: list[str] = []
    seen: set[str] = set()

    for group in (highlight_set, neighbor_set):
        for n in sorted(group, key=lambda x: (-graph.degree(x) if graph.has_node(x) else 0, x)):
            if graph.has_node(n) and n not in seen:
                selected.append(n)
                seen.add(n)
                if len(selected) >= max_nodes:
                    return selected

    remaining = [n for n in all_nodes if n not in seen]
    remaining.sort(key=lambda x: (-graph.degree(x), x))
    selected.extend(remaining[: max(0, max_nodes - len(selected))])
    return selected


def build_pyvis_html(
    graph: nx.Graph,
    node_to_community: dict[str, int],
    highlight_nodes: Optional[set[str] | list[str]] = None,
    neighbor_nodes: Optional[set[str] | list[str]] = None,
    pagerank_scores: Optional[dict[str, float]] = None,
    height: str = "580px",
    max_nodes: int = 120,
    physics: bool = True,
    theme: str = "light",
) -> str:
    """Sinh HTML đồ thị tương tác PyVis (tô màu theo cộng đồng Leiden và highlight câu hỏi)."""
    highlight_set = {str(n) for n in (highlight_nodes or [])}
    neighbor_set = {str(n) for n in (neighbor_nodes or [])} - highlight_set
    has_focus = bool(highlight_set or neighbor_set)
    is_light = theme.lower() != "dark"

    display_nodes = _select_display_nodes(graph, highlight_set, neighbor_set, max_nodes=max_nodes)
    sub = graph.subgraph(display_nodes)

    bgcolor = "#ffffff" if is_light else "#0e1117"
    font_color = INK_COLOR if is_light else "#f8fafc"

    net = Network(
        height=height,
        width="100%",
        bgcolor=bgcolor,
        font_color=font_color,
        directed=False,
        cdn_resources="in_line",
    )

    pr_map = pagerank_scores or {}
    degrees = dict(sub.degree())

    for node in sub.nodes():
        node_str = str(node)
        attrs = sub.nodes[node]
        comm_id = node_to_community.get(node_str, -1)
        base_color = _community_color(comm_id)
        deg = int(degrees.get(node, 0))
        etype = str(attrs.get("entity_type") or "ENTITY")
        desc = str(attrs.get("description") or "").strip()
        ppr_val = pr_map.get(node_str)

        is_hit = node_str in highlight_set
        is_nbr = node_str in neighbor_set

        base_size = 14 + min(26, deg * 2.4)
        if is_hit:
            size = base_size + 12
            color = {
                "background": FH_CORAL,
                "border": INK_COLOR,
                "highlight": {"background": FH_MAGENTA, "border": INK_COLOR},
            }
            border_width = 3.5
            font_size = 16
            node_font_color = INK_COLOR if is_light else "#f8fafc"
        elif is_nbr:
            size = base_size + 5
            color = {
                "background": base_color,
                "border": FH_MAGENTA,
                "highlight": {"background": base_color, "border": INK_COLOR},
            }
            border_width = 2.5
            font_size = 13
            node_font_color = INK_COLOR if is_light else "#f8fafc"
        else:
            size = base_size
            if has_focus:
                bg = "#eef0f3" if is_light else base_color
                bd = "#cbd5e1" if is_light else "#334155"
                color = {"background": bg, "border": bd}
                border_width = 1.0
                font_size = 11
                node_font_color = MUTED_COLOR if is_light else "#94a3b8"
            else:
                bd = INK_COLOR if is_light else "#e2e8f0"
                color = {"background": base_color, "border": bd}
                border_width = 1.4
                font_size = 13
                node_font_color = INK_COLOR if is_light else "#f8fafc"

        tooltip_parts = [
            f"<b>{html.escape(node_str)}</b>",
            f"Loại: {html.escape(etype)} | Cộng đồng Leiden: C{comm_id}",
            f"Bậc: {deg}",
        ]
        if ppr_val is not None:
            tooltip_parts.append(f"HippoRAG PPR: {ppr_val:.5f}")
        if desc:
            tooltip_parts.append(html.escape(desc[:220]))

        net.add_node(
            node_str,
            label=node_str,
            title="<br>".join(tooltip_parts),
            size=size,
            color=color,
            borderWidth=border_width,
            font={
                "size": font_size,
                "color": node_font_color,
                "face": "Newsreader, Georgia, serif",
                "bold": {"color": INK_COLOR if is_light else "#ffffff"},
            },
        )

    focus_nodes = highlight_set | neighbor_set
    for u, v, attrs in sub.edges(data=True):
        u_str, v_str = str(u), str(v)
        rel = str(attrs.get("relation") or attrs.get("keywords") or "").strip()
        desc = str(attrs.get("description") or "").strip()
        weight = float(attrs.get("weight", 1.0)) if attrs.get("weight") is not None else 1.0

        touches_hit = u_str in highlight_set or v_str in highlight_set
        both_focus = u_str in focus_nodes and v_str in focus_nodes

        if touches_hit and both_focus:
            edge_color = FH_MAGENTA
            width = max(2.4, min(4.8, weight * 1.6))
        elif has_focus:
            edge_color = "rgba(148, 163, 184, 0.25)" if is_light else "rgba(148, 163, 184, 0.25)"
            width = 1.0
        else:
            edge_color = "rgba(99, 104, 114, 0.45)" if is_light else "rgba(148, 163, 184, 0.55)"
            width = max(1.0, min(3.0, weight))

        edge_title = f"{u_str} —[{rel}]→ {v_str}" if rel else f"{u_str} ↔ {v_str}"
        if desc:
            edge_title += f"<br>{html.escape(desc[:180])}"

        net.add_edge(
            u_str,
            v_str,
            title=edge_title,
            label=rel if (touches_hit and both_focus and rel) else "",
            color=edge_color,
            width=width,
            font={
                "size": 10,
                "color": INK_COLOR if is_light else "#fde68a",
                "background": FH_YELLOW if is_light else "rgba(15, 23, 42, 0.75)",
                "strokeWidth": 0,
            },
        )

    options = {
        "layout": {"randomSeed": 42},
        "physics": {
            "enabled": physics,
            "barnesHut": {
                "gravitationalConstant": -6500,
                "centralGravity": 0.25,
                "springLength": 140,
                "springConstant": 0.04,
                "damping": 0.12,
            },
            "stabilization": {"iterations": 120},
        },
        "interaction": {
            "hover": True,
            "tooltipDelay": 120,
            "navigationButtons": True,
            "keyboard": True,
        },
    }
    net.set_options(json.dumps(options))
    raw_html = net.generate_html()

    if is_light:
        notebook_css = """
        <style>
          body { margin: 0; background: #ffffff; font-family: 'Newsreader', Georgia, serif; }
          .card { border: none !important; background: transparent !important; }
          #mynetwork {
            background-color: #ffffff !important;
            background-image:
              linear-gradient(#e3ebf6 1px, transparent 1px),
              linear-gradient(90deg, #e3ebf6 1px, transparent 1px) !important;
            background-size: 26px 26px !important;
            border: 1px solid #d5d9df !important;
            border-radius: 8px !important;
          }
        </style>
        """
        raw_html = raw_html.replace("</head>", f"{notebook_css}</head>", 1)

    return raw_html


def _apply_freehand_axes_style(ax: plt.Axes) -> None:
    """Chuẩn hóa trục biểu đồ theo phong cách vở kẻ ô FreeHand (nền trắng, mực #25282e)."""
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK_COLOR)
    ax.spines["bottom"].set_color(INK_COLOR)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.tick_params(colors=INK_COLOR)


def export_slide_figures(
    graph: nx.Graph,
    analysis: dict[str, Any],
    output_dir: str | Path,
    prefix: str = "kg",
) -> list[Path]:
    """Xuất bộ 3 biểu đồ phân tích đồ thị 300 DPI phục vụ báo cáo và slide (style FreeHand)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    metrics = analysis["metrics"]
    leiden = analysis["leiden"]
    node_to_comm = leiden["node_to_community"]

    # ------------------------------------------------------------------
    # Hình 1: Đồ thị tri thức tô màu theo cộng đồng Leiden
    # ------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(11, 7.5), dpi=300, facecolor="#ffffff")
    ax1.set_facecolor("#ffffff")
    display_nodes = _select_display_nodes(graph, set(), set(), max_nodes=120)
    sub = graph.subgraph(display_nodes)

    if sub.number_of_nodes() > 0:
        pos = nx.spring_layout(sub, k=1.2 / np.sqrt(max(1, sub.number_of_nodes())), iterations=80, seed=42)
        node_colors = [_community_color(node_to_comm.get(str(n), -1)) for n in sub.nodes()]
        node_sizes = [120 + sub.degree(n) * 45 for n in sub.nodes()]

        nx.draw_networkx_edges(sub, pos, ax=ax1, alpha=0.4, width=0.95, edge_color=MUTED_COLOR)
        nx.draw_networkx_nodes(
            sub,
            pos,
            ax=ax1,
            node_color=node_colors,
            node_size=node_sizes,
            edgecolors=INK_COLOR,
            linewidths=1.1,
            alpha=0.94,
        )

        top_label_nodes = sorted(sub.nodes(), key=lambda n: (-sub.degree(n), str(n)))[:15]
        labels = {n: str(n) for n in top_label_nodes}
        nx.draw_networkx_labels(
            sub,
            pos,
            labels=labels,
            ax=ax1,
            font_size=8,
            font_weight="bold",
            font_color=INK_COLOR,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "alpha": 0.85, "edgecolor": HAIR_COLOR},
        )

    info_text = (
        f"Đỉnh: {metrics['num_nodes']} | Cạnh: {metrics['num_edges']}\n"
        f"Bậc TB: {metrics['avg_degree']:.2f} | Clustering TB: {metrics['avg_clustering']:.3f}\n"
        f"Leiden: {leiden['num_communities']} cụm (Modularity={leiden['modularity']:.3f})"
    )
    ax1.text(
        0.02,
        0.02,
        info_text,
        transform=ax1.transAxes,
        fontsize=9,
        color=INK_COLOR,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#ffffff", "edgecolor": INK_COLOR, "linewidth": 1.1},
    )
    ax1.set_title("Đồ thị tri thức tiếng Việt — Phân cụm cộng đồng Leiden", fontsize=13, fontweight="bold", color=INK_COLOR)
    ax1.axis("off")
    fig1.tight_layout()
    path1 = out_dir / f"{prefix}_communities.png"
    fig1.savefig(path1, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig1)
    generated.append(path1)

    # ------------------------------------------------------------------
    # Hình 2: Phân bố bậc và Top thực thể trung tâm
    # ------------------------------------------------------------------
    fig2, (ax_hist, ax_hub) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300, facecolor="#ffffff")
    _apply_freehand_axes_style(ax_hist)
    _apply_freehand_axes_style(ax_hub)

    deg_hist = analysis["degree_stats"]["histogram"]
    if deg_hist:
        xs = list(deg_hist.keys())
        ys = list(deg_hist.values())
        ax_hist.bar(xs, ys, color=GRAY_BAR, edgecolor=INK_COLOR, linewidth=1.25)
        ax_hist.axvline(
            metrics["avg_degree"],
            color=FH_MAGENTA,
            linestyle="--",
            linewidth=1.8,
            label=f"Bậc TB = {metrics['avg_degree']:.2f}",
        )
        ax_hist.legend(frameon=True, facecolor="#ffffff", edgecolor=HAIR_COLOR)
    ax_hist.set_title("Phân bố bậc đỉnh (Degree Distribution)", fontsize=11, fontweight="bold", color=INK_COLOR)
    ax_hist.set_xlabel("Bậc (số quan hệ)", color=INK_COLOR)
    ax_hist.set_ylabel("Số lượng thực thể", color=INK_COLOR)
    ax_hist.grid(axis="y", color=GRID_COLOR, linewidth=0.9)

    top_hubs = analysis["top_by_degree"][:12][::-1]
    if top_hubs:
        names = [r["node"][:26] + ("…" if len(r["node"]) > 26 else "") for r in top_hubs]
        vals = [r["degree"] for r in top_hubs]
        colors = [FH_CORAL if i >= len(top_hubs) - 3 else GRAY_BAR for i in range(len(top_hubs))]
        ax_hub.barh(names, vals, color=colors, edgecolor=INK_COLOR, linewidth=1.2)
    ax_hub.set_title("Top 12 thực thể trung tâm (theo Bậc)", fontsize=11, fontweight="bold", color=INK_COLOR)
    ax_hub.set_xlabel("Bậc", color=INK_COLOR)
    ax_hub.grid(axis="x", color=GRID_COLOR, linewidth=0.9)

    fig2.tight_layout()
    path2 = out_dir / f"{prefix}_degree_and_hubs.png"
    fig2.savefig(path2, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig2)
    generated.append(path2)

    # ------------------------------------------------------------------
    # Hình 3: Đối chiếu chỉ số đồ thị với bài báo When to use Graphs in RAG
    # ------------------------------------------------------------------
    fig3, (ax_deg, ax_clu) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=300, facecolor="#ffffff")
    _apply_freehand_axes_style(ax_deg)
    _apply_freehand_axes_style(ax_clu)

    paper_ref = analysis["paper_comparison"]
    methods = list(paper_ref.keys()) + ["Đồ thị nhóm (VN)"]
    deg_novel = [paper_ref[m]["avg_degree_novel"] for m in paper_ref] + [metrics["avg_degree"]]
    deg_med = [paper_ref[m]["avg_degree_medical"] for m in paper_ref] + [np.nan]

    clu_novel = [paper_ref[m]["avg_clustering_novel"] for m in paper_ref] + [metrics["avg_clustering"]]
    clu_med = [paper_ref[m]["avg_clustering_medical"] for m in paper_ref] + [np.nan]

    x_idx = np.arange(len(methods))
    width = 0.36

    bars1 = ax_deg.bar(
        x_idx[:-1] - width / 2,
        deg_novel[:-1],
        width,
        label="Novel (bài báo)",
        color=GRAY_BAR,
        edgecolor=INK_COLOR,
        linewidth=1.3,
    )
    bars2 = ax_deg.bar(
        x_idx[:-1] + width / 2,
        deg_med[:-1],
        width,
        label="Medical (bài báo)",
        color=DARK_GRAY_BAR,
        edgecolor=INK_COLOR,
        linewidth=1.3,
    )
    bar_vn1 = ax_deg.bar(
        [x_idx[-1]],
        [deg_novel[-1]],
        width * 1.35,
        label="Nhà Nguyễn (VN)",
        color=FH_CORAL,
        edgecolor=INK_COLOR,
        linewidth=1.5,
    )
    ax_deg.set_xticks(x_idx)
    ax_deg.set_xticklabels(methods, rotation=22, ha="right", fontsize=9, color=INK_COLOR)
    ax_deg.set_ylabel("Bậc trung bình", color=INK_COLOR)
    ax_deg.set_title("So sánh Bậc trung bình với bài báo", fontsize=11, fontweight="bold", color=INK_COLOR)
    ax_deg.legend(fontsize=8.5, frameon=True, facecolor="#ffffff", edgecolor=HAIR_COLOR)
    ax_deg.grid(axis="y", color=GRID_COLOR, linewidth=0.9)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        if not np.isnan(h):
            ax_deg.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color=MUTED_COLOR)
    for bar in bar_vn1:
        h = bar.get_height()
        ax_deg.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=FH_MAGENTA)

    bars3 = ax_clu.bar(
        x_idx[:-1] - width / 2,
        clu_novel[:-1],
        width,
        label="Novel (bài báo)",
        color=GRAY_BAR,
        edgecolor=INK_COLOR,
        linewidth=1.3,
    )
    bars4 = ax_clu.bar(
        x_idx[:-1] + width / 2,
        clu_med[:-1],
        width,
        label="Medical (bài báo)",
        color=DARK_GRAY_BAR,
        edgecolor=INK_COLOR,
        linewidth=1.3,
    )
    bar_vn2 = ax_clu.bar(
        [x_idx[-1]],
        [clu_novel[-1]],
        width * 1.35,
        label="Nhà Nguyễn (VN)",
        color=FH_CORAL,
        edgecolor=INK_COLOR,
        linewidth=1.5,
    )
    ax_clu.set_xticks(x_idx)
    ax_clu.set_xticklabels(methods, rotation=22, ha="right", fontsize=9, color=INK_COLOR)
    ax_clu.set_ylabel("Hệ số phân cụm trung bình", color=INK_COLOR)
    ax_clu.set_title("So sánh Hệ số phân cụm TB với bài báo", fontsize=11, fontweight="bold", color=INK_COLOR)
    ax_clu.legend(fontsize=8.5, frameon=True, facecolor="#ffffff", edgecolor=HAIR_COLOR)
    ax_clu.grid(axis="y", color=GRID_COLOR, linewidth=0.9)
    for bar in list(bars3) + list(bars4):
        h = bar.get_height()
        if not np.isnan(h):
            ax_clu.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, color=MUTED_COLOR)
    for bar in bar_vn2:
        h = bar.get_height()
        ax_clu.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=FH_MAGENTA)

    fig3.tight_layout()
    path3 = out_dir / f"{prefix}_vs_paper.png"
    fig3.savefig(path3, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig3)
    generated.append(path3)

    return generated
