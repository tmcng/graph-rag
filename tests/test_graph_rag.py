"""Kiểm thử tích hợp end-to-end cho module graph_rag với demo_app, evaluation và graph_analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import graph_rag
from demo_app.adapters import GraphRAGAdapter
from evaluation.evaluate import evaluate_systems
from evaluation.graph_metrics import compute_graph_metrics, load_graph_file
from graph_analysis.analyzer import compute_extended_graph_analysis
from graph_rag.config import GraphRAGConfig
from graph_rag.pipeline import (
    GraphRAGPipeline,
    _extract_retry_delay_seconds,
    _is_daily_quota_error,
)
from graph_rag.run_batch import run_batch


def test_daily_quota_fallback_detection() -> None:
    daily_err = RuntimeError(
        "Error code: 429 - GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded. Please retry in 22h53m9s."
    )
    rpm_err = RuntimeError(
        "Error code: 429 - RateLimitError: limit per minute exceeded. Please retry in 18.5s."
    )
    assert _is_daily_quota_error(daily_err) is True
    assert _extract_retry_delay_seconds(daily_err, attempt=0) is None
    assert _is_daily_quota_error(rpm_err) is False
    assert _extract_retry_delay_seconds(rpm_err, attempt=0) == 20.5


def test_build_graph_on_nha_nguyen_corpus_and_analyze(tmp_path: Path) -> None:
    index_dir = tmp_path / "index_store"
    exported_graphml = tmp_path / "exported_nha_nguyen.graphml"

    cfg = GraphRAGConfig(
        data_path=PROJECT_ROOT / "data" / "corpus_nha_nguyen" / "wiki_nha_nguyen.json",
        index_dir=index_dir,
        llm_mode="mock",
        embed_mode="mock",
        embed_dim=384,
        enable_llm_cache=False,
    )
    pipeline = GraphRAGPipeline(config=cfg)
    meta = pipeline.build_index(
        limit_articles=5,
        export_graph_path=exported_graphml,
        reset=True,
    )

    assert meta["indexing_cost"]["num_articles"] == 5
    assert meta["indexing_cost"]["corpus_tokens"] > 0
    assert exported_graphml.exists()

    # Tương thích trực tiếp với evaluation/graph_metrics.py
    loaded_graph = load_graph_file(exported_graphml)
    gm = compute_graph_metrics(loaded_graph)
    assert gm["num_nodes"] >= 10
    assert gm["num_edges"] >= 10
    assert gm["avg_degree"] > 0.0

    # Tương thích trực tiếp với graph_analysis/analyzer.py
    ext = compute_extended_graph_analysis(loaded_graph, top_k=5)
    assert ext["metrics"]["num_nodes"] == gm["num_nodes"]
    assert ext["leiden"]["num_communities"] >= 1
    assert len(ext["top_by_degree"]) >= 1

    # Kiểm tra ngoại suy chi phí 5 -> 74 bài + 80 câu hỏi
    proj = pipeline.tracker.extrapolate_cost(sample_articles=5, target_articles=(74,))
    assert proj["projections"]["74_articles_80_queries"]["projected_indexing_tokens"] > 0


def test_demo_adapter_live_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index_dir = tmp_path / "live_index"
    cfg = GraphRAGConfig(
        data_path=PROJECT_ROOT / "data" / "corpus_nha_nguyen" / "wiki_nha_nguyen.json",
        index_dir=index_dir,
        llm_mode="mock",
        embed_mode="mock",
        embed_dim=384,
        enable_llm_cache=False,
    )
    pipeline = GraphRAGPipeline(config=cfg)
    pipeline.build_index(limit_articles=5, reset=True)

    # Trỏ singleton của graph_rag.query_graph_rag sang pipeline vừa build trong tmp_path
    monkeypatch.setattr(graph_rag, "_DEFAULT_PIPELINE", pipeline)

    adapter = GraphRAGAdapter(PROJECT_ROOT)
    assert adapter.is_live_module_available() is True

    g = load_graph_file(index_dir / "graph_chunk_entity_relation.graphml")
    resp = adapter.query(
        "Vua Gia Long ban hành bộ luật nào và Minh Mạng cải cách hành chính ra sao?",
        graph=g,
        mode="live",
    )
    assert resp.mode == "live"
    assert resp.error is None
    assert resp.answer
    assert len(resp.contexts) >= 1
    assert len(resp.entities) >= 1
    assert resp.token_usage["total_tokens"] > 0
    assert resp.latency_seconds >= 0.0


def test_run_batch_and_evaluation_integration(tmp_path: Path) -> None:
    index_dir = tmp_path / "batch_index"
    exported_graphml = tmp_path / "lightrag_nha_nguyen.graphml"
    batch_out = tmp_path / "lightrag_results.json"
    eval_out = tmp_path / "eval_report.json"
    eval_md = tmp_path / "eval_summary.md"

    cfg = GraphRAGConfig(
        data_path=PROJECT_ROOT / "data" / "corpus_nha_nguyen" / "wiki_nha_nguyen.json",
        index_dir=index_dir,
        llm_mode="mock",
        embed_mode="mock",
        embed_dim=384,
        enable_llm_cache=False,
    )
    pipeline = GraphRAGPipeline(config=cfg)
    pipeline.build_index(limit_articles=5, export_graph_path=exported_graphml, reset=True)

    # Chạy 5 câu đầu trong bộ câu hỏi thật data/questions_fact_retrieval.json
    batch_report = run_batch(
        questions_path=PROJECT_ROOT / "data" / "questions_fact_retrieval.json",
        output_path=batch_out,
        config=cfg,
        query_mode="hybrid",
        limit=5,
        resume=False,
    )
    assert batch_report["summary"]["succeeded"] == 5
    assert batch_report["indexing_cost"]["num_articles"] == 5
    assert batch_out.exists()

    # Tương thích trực tiếp với evaluation/evaluate.py (chế độ lexical không gọi LLM Judge)
    eval_report = evaluate_systems(
        questions_path=PROJECT_ROOT / "data" / "questions_fact_retrieval.json",
        system_paths={"lightrag": batch_out},
        output_path=eval_out,
        markdown_out=eval_md,
        graph_paths={"lightrag": exported_graphml},
        use_llm=False,
        limit=5,
    )
    assert "lightrag" in eval_report["overall_comparison"]
    assert eval_report["overall_comparison"]["lightrag"]["count"] == 5
    assert "indexing_cost" in eval_report["overall_comparison"]["lightrag"]
    assert "lightrag" in eval_report["graph_metrics"]
    assert eval_out.exists() and eval_md.exists()
