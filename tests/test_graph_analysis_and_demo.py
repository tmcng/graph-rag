"""Kiểm thử toàn diện cho package graph_analysis và demo_app."""

from __future__ import annotations

from pathlib import Path

from demo_app.adapters import (
    BaselineRAGAdapter,
    GraphRAGAdapter,
    discover_eval_report,
    discover_graph_files,
    load_all_benchmark_questions,
)
from evaluation.graph_metrics import load_graph_file
from graph_analysis.analyzer import (
    compute_extended_graph_analysis,
    detect_leiden_communities,
    extract_query_subgraph,
    render_graph_analysis_markdown,
    run_personalized_pagerank,
)
from graph_analysis.mock_data import (
    build_sample_eval_report,
    build_sample_nguyen_graph,
    ensure_sample_graph_file,
)
from graph_analysis.visualizer import build_pyvis_html, export_slide_figures

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_sample_graph_file_roundtrip(tmp_path: Path) -> None:
    graph_path = tmp_path / "sample_nha_nguyen.graphml"
    created_path = ensure_sample_graph_file(graph_path)
    assert created_path.exists()

    loaded = load_graph_file(created_path)
    assert loaded.number_of_nodes() >= 40
    assert loaded.number_of_edges() >= 70


def test_leiden_community_detection_covers_all_nodes() -> None:
    graph = build_sample_nguyen_graph()
    leiden = detect_leiden_communities(graph)

    assert leiden["algorithm"] == "leiden"
    assert leiden["num_communities"] >= 3
    assert leiden["modularity"] > 0.2
    assert len(leiden["node_to_community"]) == graph.number_of_nodes()


def test_extended_graph_analysis_and_markdown() -> None:
    graph = build_sample_nguyen_graph()
    analysis = compute_extended_graph_analysis(graph, top_k=10)

    assert analysis["metrics"]["num_nodes"] == graph.number_of_nodes()
    assert analysis["metrics"]["avg_degree"] > 2.0
    assert len(analysis["top_by_degree"]) == 10
    assert len(analysis["top_by_pagerank"]) == 10
    assert len(analysis["top_by_betweenness"]) == 10
    assert "HippoRAG2" in analysis["paper_comparison"]
    assert "LightRAG" in analysis["paper_comparison"]

    md = render_graph_analysis_markdown(analysis, graph_name="Sample_Nha_Nguyen")
    assert "Phân tích cấu trúc đồ thị tri thức" in md
    assert "HippoRAG2" in md


def test_extract_query_subgraph_and_ppr() -> None:
    graph = build_sample_nguyen_graph()

    res_q1 = extract_query_subgraph(
        graph,
        "Trong bộ Hoàng Việt luật lệ (Luật Gia Long), tổng cộng có bao nhiêu điều luật?",
        hops=1,
    )
    assert "Hoàng Việt luật lệ" in res_q1["matched_nodes"]
    assert len(res_q1["paths"]) >= 1

    res_q13 = extract_query_subgraph(
        graph,
        "Cuộc nổi dậy của Lê Văn Khôi ở thành Phiên An năm 1833 bắt nguồn từ vụ án đại thần nào?",
        hops=1,
    )
    assert any(
        node in res_q13["matched_nodes"]
        for node in ("Cuộc nổi dậy Lê Văn Khôi", "Thành Phiên An", "Lê Văn Duyệt")
    )

    ppr = run_personalized_pagerank(graph, seed_nodes=["Lê Văn Duyệt"], top_k=10)
    assert len(ppr) == 10
    assert ppr[0][0] == "Lê Văn Duyệt"


def test_pyvis_html_and_slide_figures(tmp_path: Path) -> None:
    graph = build_sample_nguyen_graph()
    analysis = compute_extended_graph_analysis(graph)

    html = build_pyvis_html(
        graph=graph,
        node_to_community=analysis["leiden"]["node_to_community"],
        highlight_nodes=["Minh Mạng", "Cải cách hành chính 1831–1832"],
        neighbor_nodes=["Nhà Nguyễn", "Thành Phiên An"],
        max_nodes=50,
    )
    assert "<html" in html.lower()
    assert ("Minh Mạng" in html or r"Minh M\u1ea1ng" in html)

    figs = export_slide_figures(graph, analysis, output_dir=tmp_path, prefix="test_kg")
    assert len(figs) == 3
    for fig_path in figs:
        assert fig_path.exists()
        assert fig_path.stat().st_size > 10_000


def test_adapters_and_benchmark_questions() -> None:
    questions = load_all_benchmark_questions(PROJECT_ROOT / "data")
    assert len(questions) == 80

    graphs = discover_graph_files(PROJECT_ROOT)
    assert len(graphs) >= 1
    assert any(is_sample for _, _, is_sample in graphs)

    report, _ = discover_eval_report(PROJECT_ROOT)
    assert "overall_comparison" in report
    assert "by_category" in report
    assert len(report["by_category"]) == 5

    sample_report = build_sample_eval_report()
    assert sample_report["eval_info"]["is_sample"] is True

    graph = build_sample_nguyen_graph()
    baseline = BaselineRAGAdapter(PROJECT_ROOT)
    graphrag = GraphRAGAdapter(PROJECT_ROOT)

    q_sample = questions[0]["question"]
    rag_out = baseline.query(q_sample, mode="demo_offline", use_rerank=True)
    gr_out = graphrag.query(q_sample, graph=graph, mode="demo_ppr", hops=1)

    for out in (rag_out, gr_out):
        assert out.answer
        assert len(out.contexts) >= 1
        assert out.latency_seconds >= 0.0
        assert out.token_usage["total_tokens"] > 0
