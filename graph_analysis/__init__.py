"""Package phân tích đồ thị tri thức (Data Mining) và trực quan hóa cho đồ án GraphRAG."""

from __future__ import annotations

from .analyzer import (
    PAPER_GRAPH_BENCHMARK,
    compute_extended_graph_analysis,
    detect_leiden_communities,
    extract_query_subgraph,
    render_graph_analysis_markdown,
    run_personalized_pagerank,
)
from .mock_data import (
    SAMPLE_GRAPH_PATH,
    build_sample_eval_report,
    build_sample_nguyen_graph,
    ensure_sample_graph_file,
)
from .visualizer import (
    COMMUNITY_PALETTE,
    build_pyvis_html,
    export_slide_figures,
)

__all__ = [
    "COMMUNITY_PALETTE",
    "PAPER_GRAPH_BENCHMARK",
    "SAMPLE_GRAPH_PATH",
    "build_pyvis_html",
    "build_sample_eval_report",
    "build_sample_nguyen_graph",
    "compute_extended_graph_analysis",
    "detect_leiden_communities",
    "ensure_sample_graph_file",
    "export_slide_figures",
    "extract_query_subgraph",
    "render_graph_analysis_markdown",
    "run_personalized_pagerank",
]
