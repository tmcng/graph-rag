"""Web App Demo Streamlit: So sánh RAG thường vs. GraphRAG theo phong cách Microsoft FreeHand."""

from __future__ import annotations

import html
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo_app.adapters import (
    BaselineRAGAdapter,
    GraphRAGAdapter,
    discover_eval_report,
    discover_graph_files,
    load_all_benchmark_questions,
)
from demo_app.theme import (
    inject_freehand_css,
    make_category_benchmark_figure,
    make_cost_comparison_figure,
    make_degree_distribution_figure,
    render_booktabs_table,
    render_closing_quote,
    render_hero,
    render_kpi_strip,
    render_masthead,
    render_section_heading,
    render_status_pills,
)
from evaluation.graph_metrics import load_graph_file
from graph_analysis.analyzer import (
    compute_extended_graph_analysis,
    extract_query_subgraph,
    render_graph_analysis_markdown,
    run_personalized_pagerank,
)
from graph_analysis.visualizer import (
    COMMUNITY_PALETTE,
    build_pyvis_html,
    export_slide_figures,
)

CATEGORY_LABELS = {
    "all": "Tất cả (80 câu)",
    "fact_retrieval": "1. Truy xuất sự kiện (Fact Retrieval)",
    "complex_reasoning": "2. Suy luận phức tạp (Complex Reasoning)",
    "contextual_summarization": "3. Tóm tắt theo ngữ cảnh",
    "creative_generation": "4. Sáng tạo nội dung",
    "unanswerable": "5. Câu hỏi không có đáp án (Unanswerable)",
}

st.set_page_config(
    page_title="RAG vs. GraphRAG — FreeHand Lab Notebook",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_adapters() -> tuple[BaselineRAGAdapter, GraphRAGAdapter]:
    return BaselineRAGAdapter(PROJECT_ROOT), GraphRAGAdapter(PROJECT_ROOT)


@st.cache_data
def get_benchmark_questions() -> list[dict[str, Any]]:
    return load_all_benchmark_questions(PROJECT_ROOT / "data")


@st.cache_data
def load_and_analyze_graph(graph_path_str: str) -> tuple[Any, dict[str, Any]]:
    graph = load_graph_file(graph_path_str)
    analysis = compute_extended_graph_analysis(graph)
    return graph, analysis


def _render_community_legend(leiden_info: dict[str, Any], max_show: int = 8) -> None:
    communities = leiden_info.get("communities", [])[:max_show]
    if not communities:
        return
    badges = []
    for comm in communities:
        cid = comm["community_id"]
        color = COMMUNITY_PALETTE[cid % len(COMMUNITY_PALETTE)]
        badges.append(
            f"<span style='display:inline-block;margin:2px 7px 4px 0;padding:2px 9px;"
            f"border-radius:999px;background:#ffffff;border:1px solid {color};"
            f"font-family:var(--mono);font-size:11.5px;color:#25282e;'>"
            f"<b style='color:{color};'>● C{cid}</b> ({comm['size']} đỉnh)</span>"
        )
    st.markdown(f"<div style='margin-bottom:8px;'>{''.join(badges)}</div>", unsafe_allow_html=True)


def _render_sidebar() -> dict[str, Any]:
    baseline_adapter, graphrag_adapter = get_adapters()
    st.sidebar.markdown("### 📓 Sổ tay cấu hình")

    st.sidebar.markdown("**1. Đồ thị tri thức (.graphml)**")
    graph_options = discover_graph_files(PROJECT_ROOT)
    option_labels = [item[0] for item in graph_options]
    selected_label = st.sidebar.selectbox("Chọn file đồ thị", option_labels, index=0)
    selected_entry = next(item for item in graph_options if item[0] == selected_label)
    graph_path: Path = selected_entry[1]
    is_sample_graph: bool = selected_entry[2]

    uploaded_graph = st.sidebar.file_uploader(
        "Hoặc tải lên (.graphml / .gml / .json)",
        type=["graphml", "gml", "json"],
    )
    if uploaded_graph is not None:
        tmp_dir = Path(tempfile.gettempdir()) / "graph_rag_demo_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / uploaded_graph.name
        tmp_path.write_bytes(uploaded_graph.getvalue())
        graph_path = tmp_path
        is_sample_graph = False

    st.sidebar.markdown("**2. Hai Pipeline đối chứng**")
    rag_mode_choice = st.sidebar.selectbox(
        "Chế độ RAG thường",
        ["auto", "live", "batch_cache", "demo_offline"],
        format_func=lambda m: {
            "auto": "Tự động (Live → Cache → Demo)",
            "live": "Live BaselineRAG (FAISS + LLM)",
            "batch_cache": "Batch Cache (JSON)",
            "demo_offline": "Demo Offline (74 bài Wiki)",
        }[m],
    )
    use_rerank = st.sidebar.toggle("Bật Reranker (bge-reranker-v2-m3)", value=True)

    graphrag_mode_choice = st.sidebar.selectbox(
        "Chế độ GraphRAG",
        ["auto", "live", "batch_cache", "demo_ppr"],
        format_func=lambda m: {
            "auto": "Tự động (Live → Cache → Demo PPR)",
            "live": "Live GraphRAG (module của Cường)",
            "batch_cache": "Batch Cache (JSON)",
            "demo_ppr": "Demo Graph-PPR (trên đồ thị)",
        }[m],
    )

    st.sidebar.markdown("**3. Hiển thị đồ thị**")
    max_nodes = st.sidebar.slider("Số đỉnh tối đa (PyVis)", 25, 200, 80, step=5)
    hops = st.sidebar.radio("Độ sâu mở rộng (hops)", [1, 2], index=0, horizontal=True)
    physics = st.sidebar.checkbox("Hiệu ứng vật lý (Physics)", value=True)

    st.sidebar.divider()
    st.sidebar.markdown("**Trạng thái hệ thống**")
    pills: list[tuple[str, str]] = [
        (
            "ok" if baseline_adapter.is_index_available() else "warn",
            "● FAISS Index: Sẵn sàng" if baseline_adapter.is_index_available() else "○ FAISS: Demo Offline (74 Wiki)",
        ),
        (
            "ok" if graphrag_adapter.is_live_module_available() else "rose",
            "● GraphRAG: Module thật" if graphrag_adapter.is_live_module_available() else "○ GraphRAG: Demo Graph-PPR",
        ),
        (
            "warn" if is_sample_graph else "ok",
            f"○ Đồ thị: Mẫu Nhà Nguyễn" if is_sample_graph else f"● Đồ thị: {graph_path.name}",
        ),
    ]
    render_status_pills(pills)

    return {
        "graph_path": graph_path,
        "is_sample_graph": is_sample_graph,
        "rag_mode": rag_mode_choice,
        "use_rerank": use_rerank,
        "graphrag_mode": graphrag_mode_choice,
        "max_nodes": max_nodes,
        "hops": hops,
        "physics": physics,
    }


def _render_tab_qa(cfg: dict[str, Any], graph: Any, analysis: dict[str, Any]) -> None:
    baseline_adapter, graphrag_adapter = get_adapters()
    questions = get_benchmark_questions()

    render_section_heading(
        "1. Hỏi đáp song song: RAG thường vs. GraphRAG",
        "Chọn từ bộ 80 câu benchmark Nhà Nguyễn (5 loại) hoặc tự đặt câu hỏi để kiểm chứng sự khác biệt.",
    )

    col_filter, col_select = st.columns([1, 2])
    with col_filter:
        cat_choice = st.selectbox(
            "Lọc nhóm câu hỏi",
            list(CATEGORY_LABELS.keys()),
            format_func=lambda c: CATEGORY_LABELS[c],
        )

    filtered_qs = (
        questions
        if cat_choice == "all"
        else [q for q in questions if q["category"] == cat_choice]
    )

    selected_q_obj: Optional[dict[str, Any]] = None
    with col_select:
        if filtered_qs:
            q_labels = ["— Tự nhập câu hỏi tự do —"] + [
                f"[{q['id']} | {q['category']}] {q['question'][:90]}" for q in filtered_qs
            ]
            chosen_idx = st.selectbox(
                "Chọn nhanh từ bộ câu hỏi benchmark",
                range(len(q_labels)),
                format_func=lambda idx: q_labels[idx],
            )
            if chosen_idx > 0:
                selected_q_obj = filtered_qs[chosen_idx - 1]

    default_q = (
        selected_q_obj["question"]
        if selected_q_obj
        else "Cuộc nổi dậy của Lê Văn Khôi năm 1833 bắt nguồn từ vụ án liên quan đến đại thần nào và dẫn đến thay đổi gì?"
    )
    user_question = st.text_area("Câu hỏi kiểm thử", value=default_q, height=84)
    run_clicked = st.button("Chạy đối chứng RAG vs. GraphRAG", type="primary", use_container_width=True)

    if run_clicked or "last_qa_result" not in st.session_state:
        if user_question.strip():
            with st.spinner("Đang truy xuất song song từ hai pipeline..."):
                rag_res = baseline_adapter.query(
                    question=user_question.strip(),
                    mode=cfg["rag_mode"],
                    use_rerank=cfg["use_rerank"],
                    benchmark_item=selected_q_obj,
                )
                graph_res = graphrag_adapter.query(
                    question=user_question.strip(),
                    graph=graph,
                    mode=cfg["graphrag_mode"],
                    hops=cfg["hops"],
                    max_nodes=min(40, cfg["max_nodes"]),
                    benchmark_item=selected_q_obj,
                )
                sub_res = extract_query_subgraph(
                    graph=graph,
                    query_text=user_question.strip(),
                    retrieved_entities=graph_res.entities or None,
                    hops=cfg["hops"],
                    max_nodes=min(45, cfg["max_nodes"]),
                )
                st.session_state["last_qa_result"] = {
                    "question": user_question.strip(),
                    "rag": rag_res,
                    "graphrag": graph_res,
                    "subgraph": sub_res,
                    "benchmark": selected_q_obj,
                }

    state = st.session_state.get("last_qa_result")
    if not state:
        return

    rag_res = state["rag"]
    graph_res = state["graphrag"]
    sub_res = state["subgraph"]
    bench = state["benchmark"]

    # Phần 2: Chi phí Token & Latency
    render_section_heading(
        "2. Chi phí Token & Thời gian phản hồi",
        "So sánh trực tiếp tài nguyên tiêu thụ — bài báo ghi nhận GraphRAG có thể tốn gấp nhiều lần RAG thường.",
    )
    rag_tok = rag_res.token_usage.get("total_tokens", 0)
    gr_tok = graph_res.token_usage.get("total_tokens", 0)
    ratio = (gr_tok / rag_tok) if rag_tok > 0 else 0.0

    render_kpi_strip(
        [
            {
                "label": "Token — RAG thường",
                "value": f"{rag_tok:,}",
                "sub": f"Prompt {rag_res.token_usage.get('prompt_tokens', 0):,} · Comp {rag_res.token_usage.get('completion_tokens', 0):,}",
            },
            {
                "label": "Token — GraphRAG",
                "value": f"{gr_tok:,}",
                "sub": f"×{ratio:.2f} so với RAG thường" if ratio > 0 else "",
                "accent": True,
                "rose_sub": True,
            },
            {
                "label": "Thời gian — RAG thường",
                "value": f"{rag_res.latency_seconds:.3f}s",
                "sub": f"Chế độ: {rag_res.mode}",
            },
            {
                "label": "Thời gian — GraphRAG",
                "value": f"{graph_res.latency_seconds:.3f}s",
                "sub": f"{len(sub_res['matched_nodes'])} đỉnh khớp · {len(sub_res['paths'])} quan hệ",
                "accent": True,
            },
        ]
    )

    c_chart, c_tbl = st.columns([1.25, 1.0])
    with c_chart:
        fig_cost = make_cost_comparison_figure(
            rag_prompt=rag_res.token_usage.get("prompt_tokens", 0),
            rag_comp=rag_res.token_usage.get("completion_tokens", 0),
            gr_prompt=graph_res.token_usage.get("prompt_tokens", 0),
            gr_comp=graph_res.token_usage.get("completion_tokens", 0),
            rag_lat=rag_res.latency_seconds,
            gr_lat=graph_res.latency_seconds,
        )
        st.pyplot(fig_cost)
        plt.close(fig_cost)

    with c_tbl:
        render_booktabs_table(
            headers=["Hệ thống", "Prompt", "Comp.", "Tổng Token", "Latency"],
            rows=[
                [
                    "RAG thường",
                    f"{rag_res.token_usage.get('prompt_tokens', 0):,}",
                    f"{rag_res.token_usage.get('completion_tokens', 0):,}",
                    f"{rag_tok:,}",
                    f"{rag_res.latency_seconds:.3f}s",
                ],
                [
                    "GraphRAG",
                    f"{graph_res.token_usage.get('prompt_tokens', 0):,}",
                    f"{graph_res.token_usage.get('completion_tokens', 0):,}",
                    f"{gr_tok:,}",
                    f"{graph_res.latency_seconds:.3f}s",
                ],
            ],
            highlight_rows={1},
        )

    # Hai cột trả lời song song trên thẻ giấy trắng
    left_col, right_col = st.columns(2)
    with left_col:
        if rag_res.error:
            st.error(rag_res.error)
        else:
            st.markdown(
                f"<div class='fh-paper-card baseline'>"
                f"<div class='fh-card-title'>📄 {html.escape(rag_res.system_name)}</div>"
                f"<div class='fh-card-note'>{html.escape(rag_res.note)}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(rag_res.answer)
            with st.expander(f"Xem ngữ cảnh RAG đã lấy ({len(rag_res.contexts)} đoạn)"):
                for i, ctx in enumerate(rag_res.contexts, start=1):
                    v_score = ctx.get("vector_score")
                    r_score = ctx.get("rerank_score")
                    score_str = f"vec={v_score}" if v_score is not None else ""
                    if r_score is not None:
                        score_str += f" | rerank={r_score}"
                    st.markdown(f"**{i}. [{ctx.get('title', 'Nguồn')}]** `{score_str}`")
                    st.write(ctx.get("text", ""))

    with right_col:
        if graph_res.error:
            st.error(graph_res.error)
        else:
            tags_html = "".join(
                f"<span class='fh-tag rose'>{html.escape(str(n))}</span>"
                for n in sub_res["matched_nodes"][:6]
            )
            st.markdown(
                f"<div class='fh-paper-card graphrag'>"
                f"<div class='fh-card-title'>🕸️ {html.escape(graph_res.system_name)}</div>"
                f"<div class='fh-card-note'>{html.escape(graph_res.note)}</div>"
                f"<div>{tags_html}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(graph_res.answer)
            with st.expander(
                f"Xem đường đi đồ thị & điểm PPR ({len(sub_res['paths'])} cạnh)"
            ):
                if sub_res["paths"]:
                    for p in sub_res["paths"][:12]:
                        st.markdown(f"- {p}")
                if sub_res["ppr_scores"]:
                    render_booktabs_table(
                        headers=["Thực thể", "Điểm HippoRAG PPR"],
                        rows=[[n, f"{s:.5f}"] for n, s in sub_res["ppr_scores"][:8]],
                        highlight_rows={0, 1},
                    )

    if bench and bench.get("ground_truth"):
        with st.expander("✅ Đối chiếu Đáp án chuẩn (Ground Truth) & Nguồn Wikipedia"):
            st.markdown(
                f"<div class='fh-paper-card groundtruth'>"
                f"<div class='fh-card-note'>Mã câu: <b>{html.escape(bench['id'])}</b> · Nhóm: <b>{html.escape(bench['category'])}</b></div>"
                f"<p style='margin:0;'>{html.escape(bench['ground_truth'])}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if bench.get("source_titles"):
                st.markdown("**Bài Wikipedia nguồn:** " + ", ".join(f"`{t}`" for t in bench["source_titles"]))
            for idx, ev in enumerate(bench.get("evidences", []), start=1):
                st.markdown(f"- *Bằng chứng {idx}:* {ev}")

    # Đồ thị con tương tác ngay dưới câu hỏi
    render_section_heading(
        "3. Vùng đồ thị tri thức được kích hoạt",
        "Nút hồng san hô = thực thể khớp trực tiếp câu hỏi · Viền hồng = hàng xóm mở rộng · Nền ô ly = vở ghi chép.",
    )
    _render_community_legend(analysis["leiden"])

    ppr_dict = {n: s for n, s in sub_res["ppr_scores"]}
    html_str = build_pyvis_html(
        graph=graph,
        node_to_community=analysis["leiden"]["node_to_community"],
        highlight_nodes=sub_res["matched_nodes"],
        neighbor_nodes=sub_res["neighbor_nodes"],
        pagerank_scores=ppr_dict,
        height="520px",
        max_nodes=cfg["max_nodes"],
        physics=cfg["physics"],
        theme="light",
    )
    components.html(html_str, height=540, scrolling=False)


def _render_tab_graph_explorer(cfg: dict[str, Any], graph: Any, analysis: dict[str, Any]) -> None:
    render_section_heading(
        "Khám phá đồ thị: Cộng đồng Leiden & HippoRAG PPR",
        "Chọn cộng đồng Leiden hoặc chọn 1–4 thực thể hạt giống để quan sát cơ chế lan truyền Personalized PageRank.",
    )
    leiden = analysis["leiden"]
    node_to_comm = leiden["node_to_community"]
    _render_community_legend(leiden, max_show=12)

    all_nodes = sorted(str(n) for n in graph.nodes())
    c1, c2 = st.columns([1, 1.8])
    with c1:
        comm_options = ["Tất cả cộng đồng"] + [
            f"Cộng đồng C{c['community_id']} ({c['size']} đỉnh)" for c in leiden["communities"]
        ]
        selected_comm_label = st.selectbox("Lọc theo cộng đồng Leiden", comm_options)
        seed_entities = st.multiselect(
            "Thực thể hạt giống cho Personalized PageRank",
            all_nodes,
            default=[all_nodes[0]] if all_nodes else [],
            max_selections=4,
        )

    highlight_nodes: list[str] = []
    neighbor_nodes: list[str] = []
    ppr_map: dict[str, float] = {}

    if seed_entities:
        ppr_ranked = run_personalized_pagerank(graph, seed_nodes=seed_entities, top_k=25)
        ppr_map = {n: s for n, s in ppr_ranked}
        highlight_nodes = seed_entities
        neighbor_nodes = [n for n, _ in ppr_ranked if n not in set(seed_entities)][:15]
    elif selected_comm_label != "Tất cả cộng đồng":
        cid = int(selected_comm_label.split("C")[1].split(" ")[0])
        highlight_nodes = [n for n, c in node_to_comm.items() if c == cid]

    with c2:
        if seed_entities and ppr_map:
            st.markdown("**Top 8 thực thể nhận điểm Personalized PageRank cao nhất:**")
            render_booktabs_table(
                headers=["Thực thể", "Điểm PPR", "Cụm", "Bậc"],
                rows=[
                    [n, f"{s:.5f}", f"C{node_to_comm.get(n, -1)}", str(graph.degree(n))]
                    for n, s in list(ppr_map.items())[:8]
                ],
                highlight_rows=set(range(min(len(seed_entities), 8))),
            )
        else:
            render_booktabs_table(
                headers=["Cụm Leiden", "Số đỉnh", "Thực thể tiêu biểu"],
                rows=[
                    [f"C{c['community_id']}", str(c["size"]), ", ".join(c["top_nodes"][:5])]
                    for c in leiden["communities"][:8]
                ],
            )

    html_str = build_pyvis_html(
        graph=graph,
        node_to_community=node_to_comm,
        highlight_nodes=highlight_nodes,
        neighbor_nodes=neighbor_nodes,
        pagerank_scores=ppr_map,
        height="610px",
        max_nodes=cfg["max_nodes"],
        physics=cfg["physics"],
        theme="light",
    )
    components.html(html_str, height=630, scrolling=False)


def _render_tab_data_mining(cfg: dict[str, Any], graph: Any, analysis: dict[str, Any]) -> None:
    render_section_heading(
        "Phân tích cấu trúc đồ thị (Data Mining)",
        "Thống kê bậc, hệ số phân cụm, cộng đồng Leiden và đối chiếu với Kết quả 3 & 4 trong bài báo ICLR 2026.",
    )
    m = analysis["metrics"]
    leiden = analysis["leiden"]
    deg_stats = analysis["degree_stats"]

    render_kpi_strip(
        [
            {"label": "Số đỉnh |V|", "value": f"{m['num_nodes']:,}", "sub": f"Cô lập: {m.get('isolated_nodes', 0)}"},
            {"label": "Số cạnh |E|", "value": f"{m['num_edges']:,}", "sub": f"Density {m['density']:.4f}"},
            {"label": "Bậc trung bình", "value": f"{m['avg_degree']:.2f}", "sub": f"Max {deg_stats['max']} · P90 {deg_stats['p90']}", "accent": True, "rose_sub": True},
            {"label": "Hệ số phân cụm TB", "value": f"{m['avg_clustering']:.4f}", "sub": "Clustering Coeff.", "accent": True},
            {"label": "Cộng đồng Leiden", "value": f"{leiden['num_communities']}", "sub": f"Modularity {leiden['modularity']:.3f}"},
            {"label": "Thành phần lớn nhất", "value": f"{m['largest_component_ratio'] * 100:.1f}%", "sub": f"{m['largest_component_nodes']} đỉnh"},
        ]
    )

    render_section_heading("Đối chiếu với bảng số liệu bài báo When to use Graphs in RAG")
    paper_rows: list[list[str]] = [
        [
            f"Đồ thị hiện tại ({cfg['graph_path'].stem})",
            f"{m['avg_degree']:.2f}",
            "—",
            f"{m['avg_clustering']:.3f}",
            "—",
            "Theo thực nghiệm",
        ]
    ]
    for method, ref in analysis["paper_comparison"].items():
        paper_rows.append(
            [
                method,
                f"{ref['avg_degree_novel']:.2f}",
                f"{ref['avg_degree_medical']:.2f}",
                f"{ref['avg_clustering_novel']:.3f}",
                f"{ref['avg_clustering_medical']:.3f}",
                f"×{ref['token_ratio_vs_rag']}",
            ]
        )
    render_booktabs_table(
        headers=["Hệ thống / Bộ dữ liệu", "Bậc TB (Novel/VN)", "Bậc TB (Medical)", "Phân cụm (Novel/VN)", "Phân cụm (Medical)", "Token vs RAG"],
        rows=paper_rows,
        highlight_rows={0},
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Phân bố bậc đỉnh (Degree Distribution)**")
        fig_deg = make_degree_distribution_figure(
            deg_stats.get("histogram", {}),
            avg_degree=m["avg_degree"],
        )
        st.pyplot(fig_deg)
        plt.close(fig_deg)

    with c_right:
        st.markdown("**Top 10 thực thể trung tâm (Degree & PageRank)**")
        pr_lookup = {r["node"]: r["score"] for r in analysis["top_by_pagerank"]}
        hub_rows = [
            [
                r["node"],
                r["entity_type"],
                str(r["degree"]),
                f"{pr_lookup.get(r['node'], 0.0):.4f}",
                f"C{r['community_id']}",
            ]
            for r in analysis["top_by_degree"][:10]
        ]
        render_booktabs_table(
            headers=["Thực thể", "Loại", "Bậc", "PageRank", "Cụm"],
            rows=hub_rows,
            highlight_rows={0, 1, 2},
        )

    st.divider()
    col_btn, col_dl = st.columns(2)
    with col_btn:
        if st.button("Xuất bộ 3 hình 300 DPI & báo cáo Markdown vào artifacts/", use_container_width=True):
            fig_dir = PROJECT_ROOT / "artifacts" / "figures"
            figs = export_slide_figures(graph, analysis, output_dir=fig_dir, prefix=cfg["graph_path"].stem)
            md_text = render_graph_analysis_markdown(analysis, graph_name=cfg["graph_path"].stem)
            md_path = PROJECT_ROOT / "artifacts" / "evaluation" / "graph_analysis.md"
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md_text, encoding="utf-8")
            st.success(f"Đã xuất {len(figs)} hình PNG vào `artifacts/figures/` và báo cáo vào `artifacts/evaluation/graph_analysis.md`.")
    with col_dl:
        md_report = render_graph_analysis_markdown(analysis, graph_name=cfg["graph_path"].stem)
        st.download_button(
            "Tải báo cáo phân tích (.md)",
            data=md_report,
            file_name=f"graph_analysis_{cfg['graph_path'].stem}.md",
            mime="text/markdown",
            use_container_width=True,
        )


def _render_tab_benchmark() -> None:
    render_section_heading(
        "4. Bảng điểm Mini-Benchmark (80 câu Nhà Nguyễn)",
        "Bảng tổng hợp chuẩn học thuật và phân tích hiệu năng theo 5 loại câu hỏi.",
    )

    report, is_sample = discover_eval_report(PROJECT_ROOT)
    uploaded_eval = st.file_uploader(
        "Tải lên file `eval_report.json` khác (tùy chọn)",
        type=["json"],
        key="eval_report_uploader",
    )
    if uploaded_eval is not None:
        try:
            loaded = json.loads(uploaded_eval.getvalue().decode("utf-8-sig"))
            if isinstance(loaded, dict) and "overall_comparison" in loaded:
                report = loaded
                is_sample = bool(loaded.get("eval_info", {}).get("is_sample", False))
        except Exception as exc:
            st.error(f"File JSON không hợp lệ: {exc}")

    if is_sample:
        st.info(
            "Chưa có `artifacts/evaluation/eval_report.json` từ bước đánh giá thật — "
            "đang hiển thị dữ liệu mẫu minh họa theo xu hướng bài báo để kiểm thử giao diện."
        )
    else:
        st.success("Đang hiển thị kết quả đánh giá thật từ `artifacts/evaluation/eval_report.json`.")

    overall = report.get("overall_comparison", {})
    if overall:
        rows = []
        hl_rows: set[int] = set()
        for idx, (sys_name, stats) in enumerate(overall.items()):
            if any(k in sys_name.lower() for k in ("lightrag", "graph", "hippo")):
                hl_rows.add(idx)
            fmt_pct = lambda k: f"{stats[k] * 100:.1f}%" if stats.get(k) is not None else "—"
            lat = f"{stats['latency_seconds']:.2f}s" if stats.get("latency_seconds") is not None else "—"
            tok = f"{stats['total_tokens']:,.0f}" if stats.get("total_tokens") is not None else "—"
            rows.append(
                [
                    sys_name,
                    str(stats.get("count", 0)),
                    fmt_pct("accuracy"),
                    fmt_pct("faithfulness"),
                    fmt_pct("evidence_coverage"),
                    fmt_pct("rouge_l"),
                    fmt_pct("evidence_recall"),
                    fmt_pct("context_relevance"),
                    fmt_pct("source_hit"),
                    lat,
                    tok,
                ]
            )
        render_booktabs_table(
            headers=["Hệ thống", "Số câu", "Accuracy", "Faithfulness", "Ev. Cov.", "ROUGE-L", "Ev. Recall", "Ctx. Rel.", "Source Hit", "Latency", "Token TB"],
            rows=rows,
            highlight_rows=hl_rows,
        )

    by_cat = report.get("by_category", {})
    if by_cat:
        metric_pick = st.selectbox(
            "Chọn thước đo so sánh theo 5 nhóm câu hỏi",
            ["accuracy", "evidence_recall", "faithfulness", "rouge_l", "total_tokens"],
            format_func=lambda k: {
                "accuracy": "Accuracy (%)",
                "evidence_recall": "Evidence Recall (%)",
                "faithfulness": "Faithfulness (%)",
                "rouge_l": "ROUGE-L (%)",
                "total_tokens": "Token trung bình mỗi câu",
            }[k],
        )
        metric_labels = {
            "accuracy": "Accuracy (%)",
            "evidence_recall": "Evidence Recall (%)",
            "faithfulness": "Faithfulness (%)",
            "rouge_l": "ROUGE-L (%)",
            "total_tokens": "Token trung bình",
        }
        fig_cat = make_category_benchmark_figure(by_cat, metric_pick, metric_labels[metric_pick])
        st.pyplot(fig_cat)
        plt.close(fig_cat)

    g_metrics = report.get("graph_metrics", {})
    if g_metrics:
        render_section_heading("Chỉ số đồ thị đi kèm trong báo cáo đánh giá")
        g_rows = [
            [
                g_name,
                str(gm.get("num_nodes", "—")),
                str(gm.get("num_edges", "—")),
                f"{gm['avg_degree']:.2f}" if gm.get("avg_degree") is not None else "—",
                f"{gm['avg_clustering']:.4f}" if gm.get("avg_clustering") is not None else "—",
                str(gm.get("num_communities", "—")),
                str(gm.get("community_algorithm", "—")),
                f"{gm['modularity']:.4f}" if gm.get("modularity") is not None else "—",
            ]
            for g_name, gm in g_metrics.items()
        ]
        render_booktabs_table(
            headers=["Đồ thị", "Đỉnh", "Cạnh", "Bậc TB", "Phân cụm TB", "Số cụm", "Thuật toán", "Modularity"],
            rows=g_rows,
        )

    render_closing_quote()


def main() -> None:
    inject_freehand_css()
    cfg = _render_sidebar()
    render_masthead()
    render_hero()

    try:
        graph, analysis = load_and_analyze_graph(str(cfg["graph_path"]))
    except Exception as exc:
        st.error(f"Không đọc được file đồ thị `{cfg['graph_path']}`: {exc}")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "⚖️ Hỏi đáp song song & Chi phí",
            "🌐 Đồ thị tương tác (Leiden & PPR)",
            "📊 Phân tích đồ thị (Data Mining)",
            "🏆 Bảng điểm Mini-Benchmark",
        ]
    )

    with tab1:
        _render_tab_qa(cfg, graph, analysis)
    with tab2:
        _render_tab_graph_explorer(cfg, graph, analysis)
    with tab3:
        _render_tab_data_mining(cfg, graph, analysis)
    with tab4:
        _render_tab_benchmark()


if __name__ == "__main__":
    main()
