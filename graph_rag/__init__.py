"""Module GraphRAG (LightRAG) của Cường — tích hợp vào hệ thống đánh giá và Demo Streamlit."""

from __future__ import annotations

from typing import Any, Dict, Optional

from .config import GraphRAGConfig, get_default_config
from .graph_exporter import (
    compute_graph_stats,
    export_graph_for_analysis,
    extract_query_subgraph,
    load_lightrag_graph,
)
from .pipeline import GraphRAGPipeline, load_corpus_documents
from .tracker import UsageTracker

_DEFAULT_PIPELINE: Optional[GraphRAGPipeline] = None


def query_graph_rag(
    question: str,
    mode: Optional[str] = None,
    top_k: Optional[int] = None,
    config: Optional[GraphRAGConfig] = None,
) -> Dict[str, Any]:
    """Hàm entrypoint cho demo_app.adapters.GraphRAGAdapter._run_live()."""
    global _DEFAULT_PIPELINE
    if config is not None:
        pipeline = GraphRAGPipeline(config=config)
    else:
        if _DEFAULT_PIPELINE is None:
            _DEFAULT_PIPELINE = GraphRAGPipeline()
        pipeline = _DEFAULT_PIPELINE
    return pipeline.query(question=question, mode=mode, top_k=top_k)


def reset_cached_pipeline() -> None:
    """Xóa singleton cache khi cấu hình hoặc index thay đổi."""
    global _DEFAULT_PIPELINE
    _DEFAULT_PIPELINE = None


__all__ = [
    "GraphRAGConfig",
    "GraphRAGPipeline",
    "UsageTracker",
    "get_default_config",
    "query_graph_rag",
    "reset_cached_pipeline",
    "load_corpus_documents",
    "load_lightrag_graph",
    "export_graph_for_analysis",
    "compute_graph_stats",
    "extract_query_subgraph",
]
