"""CLI dựng đồ thị tri thức LightRAG (hỗ trợ chạy thử 5 bài ước chi phí -> chạy đủ 74 bài)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import PROJECT_ROOT, GraphRAGConfig
from .pipeline import GraphRAGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dựng đồ thị tri thức LightRAG trên dữ liệu tiếng Việt (Nhà Nguyễn)."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=PROJECT_ROOT / "data" / "corpus_nha_nguyen" / "wiki_nha_nguyen.json",
        help="Đường dẫn tới wiki_nha_nguyen.json hoặc thư mục tài liệu.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=PROJECT_ROOT / "graph_rag" / "index_store",
        help="Thư mục lưu LightRAG storages và index_meta.json.",
    )
    parser.add_argument(
        "--export-graph",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "graph_rag" / "graph_chunk_entity_relation.graphml",
        help="Đường dẫn xuất file .graphml cho Mạnh & Hưng.",
    )
    parser.add_argument(
        "--cost-report",
        type=Path,
        default=None,
        help="Đường dẫn lưu báo cáo chi phí + ngoại suy 5 -> 74 bài + 80 câu (JSON).",
    )
    parser.add_argument(
        "--limit-articles",
        type=int,
        default=None,
        help="Giới hạn số bài đầu (VD: --limit-articles 5 để ước chi phí trước khi chạy toàn bộ).",
    )
    parser.add_argument(
        "--llm-mode",
        choices=["api", "ollama", "mock"],
        default=None,
        help="Ghi đè chế độ LLM (mặc định đọc từ .env).",
    )
    parser.add_argument(
        "--embed-mode",
        choices=["openai", "ollama", "hf", "mock"],
        default=None,
        help="Ghi đè chế độ Embedding (mặc định đọc từ .env).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Xóa index cũ trong --index-dir trước khi dựng lại.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GraphRAGConfig()
    cfg.data_path = args.corpus
    cfg.index_dir = args.index_dir
    if args.llm_mode is not None:
        cfg.llm_mode = args.llm_mode
    if args.embed_mode is not None:
        cfg.embed_mode = args.embed_mode
        if args.embed_mode == "mock":
            cfg.embed_dim = 384
    cfg.validate()

    pipeline = GraphRAGPipeline(config=cfg)
    meta = pipeline.build_index(
        corpus_path=args.corpus,
        limit_articles=args.limit_articles,
        export_graph_path=args.export_graph,
        reset=args.reset,
    )

    n_articles = meta["indexing_cost"]["num_articles"]
    projection = pipeline.tracker.extrapolate_cost(
        sample_articles=n_articles,
        target_articles=(30, 50, 74),
    )

    if args.cost_report is not None:
        args.cost_report.parent.mkdir(parents=True, exist_ok=True)
        payload = {**meta, "cost_projection": projection}
        args.cost_report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ic = meta["indexing_cost"]
    gs = meta["graph_stats"]
    print(f"Da dung xong do thi tu {n_articles} bai -> {meta['graphml_path']}")
    print(
        f"Chi phi indexing: calls={ic['llm_calls']}, total_tokens={ic['total_tokens']}, "
        f"cost=${ic['cost_usd']}, time={ic['build_seconds']}s"
    )
    print(
        f"Chi so do thi: nodes={gs['num_nodes']}, edges={gs['num_edges']}, "
        f"avg_degree={gs['avg_degree']}, avg_clustering={gs['avg_clustering']}"
    )
    if args.export_graph:
        print(f"Da xuat file .graphml cho graph_analysis & evaluation -> {args.export_graph}")


if __name__ == "__main__":
    main()
