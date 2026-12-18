"""Module GraphRAG (LightRAG) của Cường — tích hợp vào hệ thống đánh giá và Demo Streamlit."""

from __future__ import annotations

import json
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


def _default_pipeline_config() -> GraphRAGConfig:
    """Create default config, aligning embedding settings with index_meta.json when present."""
    cfg = GraphRAGConfig()
    meta_path = cfg.index_dir / "index_meta.json"
    if meta_path.is_file():
        try:
            meta_cfg = json.loads(meta_path.read_text(encoding="utf-8")).get("config") or {}
            if meta_cfg.get("embed_mode") and meta_cfg.get("embed_model"):
                cfg = GraphRAGConfig(
                    embed_mode=str(meta_cfg["embed_mode"]),
                    embed_model=str(meta_cfg["embed_model"]),
                    embed_dim=int(meta_cfg.get("embed_dim") or 0),
                )
        except Exception:
            pass
    return cfg


def query_graph_rag(
    question: str,
    mode: Optional[str] = None,
    top_k: Optional[int] = None,
    config: Optional[GraphRAGConfig] = None,
    history: Optional[list[dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Hàm entrypoint cho demo_app.adapters.GraphRAGAdapter._run_live()."""
    global _DEFAULT_PIPELINE
    if config is not None:
        pipeline = GraphRAGPipeline(config=config)
    else:
        if _DEFAULT_PIPELINE is None:
            _DEFAULT_PIPELINE = GraphRAGPipeline(config=_default_pipeline_config())
        pipeline = _DEFAULT_PIPELINE
    return pipeline.query(question=question, mode=mode, top_k=top_k, history=history)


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
