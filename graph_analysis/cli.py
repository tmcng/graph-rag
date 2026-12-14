"""CLI chạy phân tích cấu trúc đồ thị tri thức và xuất hình cho báo cáo/slide."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from evaluation.graph_metrics import load_graph_file

from .analyzer import compute_extended_graph_analysis, render_graph_analysis_markdown
from .mock_data import SAMPLE_GRAPH_PATH, ensure_sample_graph_file
from .visualizer import export_slide_figures

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_default_graph() -> Path:
    """Ưu tiên file đồ thị thật trong artifacts/graph_rag/, nếu chưa có thì dùng đồ thị mẫu."""
    graph_dir = PROJECT_ROOT / "artifacts" / "graph_rag"
    if graph_dir.exists():
        for ext in ("*.graphml", "*.gml", "*.json"):
            candidates = sorted(graph_dir.glob(ext))
            # Bỏ qua các file batch result JSON không phải graph node-link
            for path in candidates:
                if ext == "*.json" and "result" in path.stem.lower():
                    continue
                return path
    return ensure_sample_graph_file(SAMPLE_GRAPH_PATH)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phân tích đồ thị tri thức (Data Mining: bậc, phân cụm, Leiden) và xuất hình 300 DPI."
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=None,
        help="Đường dẫn file đồ thị (.graphml/.gml/.json). Mặc định tự tìm trong artifacts/graph_rag/.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Tên hiển thị của đồ thị trong báo cáo.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "figures",
        help="Thư mục lưu bộ hình PNG 300 DPI.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "evaluation" / "graph_analysis.json",
        help="Đường dẫn file JSON lưu chi tiết phân tích đồ thị.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "evaluation" / "graph_analysis.md",
        help="Đường dẫn file Markdown lưu bảng phân tích đồ thị.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="kg",
        help="Tiền tố tên file hình PNG xuất ra (mặc định: kg).",
    )
    return parser.parse_args()


def run_cli(
    graph_path: Optional[Path] = None,
    name: Optional[str] = None,
    figures_dir: Path = PROJECT_ROOT / "artifacts" / "figures",
    report_json: Path = PROJECT_ROOT / "artifacts" / "evaluation" / "graph_analysis.json",
    report_md: Path = PROJECT_ROOT / "artifacts" / "evaluation" / "graph_analysis.md",
    prefix: str = "kg",
) -> dict:
    resolved_path = graph_path if graph_path is not None else _resolve_default_graph()
    graph_name = name or resolved_path.stem

    graph = load_graph_file(resolved_path)
    analysis = compute_extended_graph_analysis(graph)

    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")

    md_text = render_graph_analysis_markdown(analysis, graph_name=graph_name)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(md_text, encoding="utf-8")

    figures = export_slide_figures(graph, analysis, output_dir=figures_dir, prefix=prefix)

    print(f"Đã phân tích đồ thị: {resolved_path} ({graph_name})")
    print(f"- Số đỉnh: {analysis['metrics']['num_nodes']}, Số cạnh: {analysis['metrics']['num_edges']}")
    print(f"- Bậc TB: {analysis['metrics']['avg_degree']:.4f}, Hệ số phân cụm TB: {analysis['metrics']['avg_clustering']:.4f}")
    print(f"- Cộng đồng ({analysis['leiden']['algorithm']}): {analysis['leiden']['num_communities']} cụm, Modularity={analysis['leiden']['modularity']:.4f}")
    print(f"- Báo cáo JSON: {report_json}")
    print(f"- Báo cáo MD  : {report_md}")
    for fig_path in figures:
        print(f"- Hình xuất   : {fig_path}")

    return analysis


def main() -> None:
    args = parse_args()
    run_cli(
        graph_path=args.graph,
        name=args.name,
        figures_dir=args.figures_dir,
        report_json=args.report_json,
        report_md=args.report_md,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
