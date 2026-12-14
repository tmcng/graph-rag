"""Web App Demo Streamlit: So sánh RAG thường vs. GraphRAG theo phong cách Microsoft FreeHand."""

from __future__ import annotations

import html
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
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
from demo_app.dashboard_state import (
    new_live_state,
    normalized_question,
    record_eligible_question,
    top1_relevance,
)
from demo_app.theme import (
    inject_freehand_css,
    make_category_benchmark_figure,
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
            f"<span style='display:inline-flex;align-items:center;flex:0 0 auto;"
            f"padding:2px 8px;border-right:1px solid #d5d9df;"
            f"font-family:var(--mono);font-size:11px;color:#25282e;white-space:nowrap;'>"
            f"<b style='color:{color};margin-right:4px;'>● C{cid}</b> {comm['size']} đỉnh</span>"
        )
    st.markdown(
        f"<div style='display:flex;flex-wrap:nowrap;gap:0;align-items:center;"
        f"height:28px;overflow-x:auto;overflow-y:hidden;margin:0 0 4px;padding:0 6px;"
        f"background:#fff;border:1px solid #e5e7eb;border-radius:3px;'>"
        f"{''.join(badges)}</div>",
        unsafe_allow_html=True,
    )


def _render_community_header(leiden_info: dict[str, Any]) -> None:
    """Place a compact community key in Streamlit's top header, beside its toolbar."""
    communities = leiden_info.get("communities", [])
    if not communities:
        return
    badges = []
    for comm in communities:
        cid = comm["community_id"]
        color = COMMUNITY_PALETTE[cid % len(COMMUNITY_PALETTE)]
        badges.append(
            f"<span style='display:inline-block;flex:0 0 auto;margin:2px 7px 4px 0;padding:2px 9px;"
            f"border-radius:999px;background:#ffffff;border:1px solid {color};"
            f"font-family:JetBrains Mono,monospace;font-size:11.5px;color:#25282e;'>"
            f"<b style='color:{color};'>● C{cid}</b> ({comm['size']} đỉnh)</span>"
        )
    st.markdown(
        f"<style>.fh-community-header{{position:fixed!important;top:4px!important;right:125px!important;z-index:2147483000!important;"
        "display:flex!important;flex-wrap:nowrap;align-items:center;width:max-content;max-width:calc(100vw - 420px);overflow:visible;"
        "white-space:nowrap;scrollbar-width:none;background:#fff;padding:2px 4px;border-radius:3px;"
        "box-shadow:0 0 0 1px #e5e7eb}}</style>"
        f"<div class='fh-community-header'>{''.join(badges)}</div>",
        unsafe_allow_html=True,
    )


def _render_sidebar() -> dict[str, Any]:
    baseline_adapter, graphrag_adapter = get_adapters()
    st.sidebar.markdown(
        """
        <div class="chatrag-brand">
          <svg viewBox="0 0 40 40" aria-hidden="true">
            <path d="M9 11 20 5l11 6v13L20 31 9 24zM9 11l11 7 11-7M20 18v13M9 24l11-6 11 6"
              fill="none" stroke="#315d91" stroke-width="2.2" stroke-linejoin="round"/>
            <circle cx="9" cy="11" r="2.5" fill="#315d91"/><circle cx="20" cy="5" r="2.5" fill="#315d91"/>
            <circle cx="31" cy="11" r="2.5" fill="#315d91"/><circle cx="20" cy="18" r="2.5" fill="#d92a5e"/>
            <circle cx="9" cy="24" r="2.5" fill="#315d91"/><circle cx="20" cy="31" r="2.5" fill="#315d91"/>
            <circle cx="31" cy="24" r="2.5" fill="#315d91"/>
          </svg>
          <span>ChatRAG</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "",
        ["Dashboard", "Hỏi đáp", "Khám phá đồ thị", "Phân tích đồ thị"],
        key="demo_page",
        label_visibility="collapsed",
    )
    graph_options = discover_graph_files(PROJECT_ROOT)
    selected_label = st.session_state.get("sidebar_graph_select", graph_options[0][0])
    selected_entry = next((item for item in graph_options if item[0] == selected_label), graph_options[0])
    graph_path, is_sample_graph = selected_entry[1], selected_entry[2]
    with st.sidebar.expander("📓 Sổ tay cấu hình", expanded=False):
        _render_sidebar_settings()

    return st.session_state["sidebar_cfg"] | {"page": page}


def _render_sidebar_settings() -> None:
    baseline_adapter, graphrag_adapter = get_adapters()

    st.sidebar.markdown("**RAG thường**")
    rag_ready = baseline_adapter.is_index_available()
    rag_mode_choice = st.sidebar.selectbox(
        f"{'🟢' if rag_ready else '🟡'} Chế độ RAG thường",
        ["auto", "live", "batch_cache", "demo_offline"],
        format_func=lambda m: {
            "auto": "Tự động (Live → Cache → Demo)",
            "live": "Live BaselineRAG (FAISS + LLM)",
            "batch_cache": "Batch Cache (JSON)",
            "demo_offline": "Demo Offline (74 bài Wiki)",
        }[m],
        filter_mode=None,
    )
    use_rerank = st.sidebar.toggle("Bật Reranker (bge-reranker-v2-m3)", value=True)

    st.sidebar.markdown("**GraphRAG**")
    graph_options = discover_graph_files(PROJECT_ROOT)
    option_labels = [item[0] for item in graph_options]
    selected_label = st.sidebar.selectbox("Chọn file đồ thị", option_labels, index=0, key="sidebar_graph_select", filter_mode=None)
    selected_entry = next(item for item in graph_options if item[0] == selected_label)
    graph_path: Path = selected_entry[1]
    is_sample_graph: bool = selected_entry[2]
    graph_dot = "🟡" if is_sample_graph else "🟢"
    st.sidebar.markdown(f"**{graph_dot} Đồ thị tri thức**")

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

    graphrag_mode_choice = st.sidebar.selectbox(
        f"{'🟢' if graphrag_adapter.is_live_module_available() else '🟡'} Chế độ GraphRAG",
        ["auto", "live", "batch_cache", "demo_ppr"],
        format_func=lambda m: {
            "auto": "Tự động (Live → Cache → Demo PPR)",
            "live": "Live GraphRAG (module của Cường)",
            "batch_cache": "Batch Cache (JSON)",
            "demo_ppr": "Demo Graph-PPR (trên đồ thị)",
        }[m],
        filter_mode=None,
    )

    max_nodes = st.sidebar.slider("Số đỉnh tối đa (PyVis)", 25, 200, 80, step=5)
    hops = st.sidebar.radio("Độ sâu mở rộng (hops)", [1, 2], index=0, horizontal=True)
    physics = True

    st.session_state["sidebar_cfg"] = {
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
    st.markdown(
        "<style>.block-container{padding-top:2rem!important}.qa-section-heading{margin-top:-26px!important}</style>",
        unsafe_allow_html=True,
    )
    baseline_adapter, graphrag_adapter = get_adapters()
    questions = get_benchmark_questions()
    benchmark_by_text = {normalized_question(q["question"]): q for q in questions}

    st.markdown(
        "<div class='fh-sec-head qa-section-heading'><h2 class='fh-h2'><span>Hỏi đáp song song: RAG thường vs. GraphRAG</span></h2>"
        "<div class='fh-sec-sub'>Chọn từ bộ 80 câu benchmark Nhà Nguyễn (5 loại) hoặc tự đặt câu hỏi để kiểm chứng sự khác biệt.</div></div>",
        unsafe_allow_html=True,
    )

    col_filter, col_select = st.columns([1, 2])
    with col_filter:
        cat_choice = st.selectbox(
            "Lọc nhóm câu hỏi",
            list(CATEGORY_LABELS.keys()),
            format_func=lambda c: CATEGORY_LABELS[c],
            filter_mode=None,
        )

    filtered_qs = (
        questions
        if cat_choice == "all"
        else [q for q in questions if q["category"] == cat_choice]
    )

    selected_q_obj: Optional[dict[str, Any]] = None
    with col_select:
        if filtered_qs:
            q_labels = [
                f"[{q['id']} | {q['category']}] {q['question'][:90]}" for q in filtered_qs
            ]
            chosen_idx = st.selectbox(
                "Chọn nhanh từ bộ câu hỏi benchmark",
                range(len(q_labels)),
                index=None,
                format_func=lambda idx: q_labels[idx],
                placeholder="Tìm kiếm dựa trên bộ lọc",
            )
            if chosen_idx is not None:
                selected_q_obj = filtered_qs[chosen_idx]

    default_q = selected_q_obj["question"] if selected_q_obj else ""
    user_question = st.text_area(
        "Câu hỏi kiểm thử",
        value=default_q,
        height=84,
        placeholder="Nhập câu hỏi tự do hoặc chọn một câu trong bộ 80 ở phía trên",
    )
    run_clicked = st.button("Chạy đối chứng RAG vs. GraphRAG", type="primary", use_container_width=True)

    if run_clicked:
        if user_question.strip():
            with st.spinner("Đang truy xuất song song từ hai pipeline..."):
                active_benchmark = benchmark_by_text.get(normalized_question(user_question))
                rag_res = baseline_adapter.query(
                    question=user_question.strip(),
                    mode=cfg["rag_mode"],
                    use_rerank=cfg["use_rerank"],
                    benchmark_item=active_benchmark,
                )
                graph_res = graphrag_adapter.query(
                    question=user_question.strip(),
                    graph=graph,
                    mode=cfg["graphrag_mode"],
                    hops=cfg["hops"],
                    max_nodes=min(40, cfg["max_nodes"]),
                    benchmark_item=active_benchmark,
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
                    "benchmark": active_benchmark,
                }

                if active_benchmark:
                    decision_text = "Câu thuộc bộ 80; dashboard đánh giá cố định được giữ nguyên."
                elif rag_res.error or graph_res.error:
                    decision_text = "Chưa tính vào dashboard: một pipeline trả về lỗi."
                else:
                    decision = top1_relevance(rag_res.mode, rag_res.contexts)
                    if not sub_res["query_matched_nodes"]:
                        decision_text = (
                            "Không tính vào dashboard: câu hỏi chưa khớp thực thể nào của đồ thị "
                            f"đang chọn. {decision['reason']}"
                        )
                    elif not decision["eligible"]:
                        decision_text = f"Không tính vào dashboard: {decision['reason']}"
                    else:
                        live_state = st.session_state.setdefault("live_dashboard", new_live_state())
                        outcome = record_eligible_question(
                            live_state,
                            question=user_question.strip(),
                            rag_tokens=rag_res.token_usage.get("total_tokens", 0),
                            graph_tokens=graph_res.token_usage.get("total_tokens", 0),
                            rag_latency=rag_res.latency_seconds,
                            graph_latency=graph_res.latency_seconds,
                        )
                        if outcome == "duplicate":
                            decision_text = f"Câu đã được tính trước đó; không đếm lại. {decision['reason']}"
                        elif outcome == "published":
                            decision_text = f"Đã đủ 5 câu hợp lệ; Dashboard vừa cập nhật. {decision['reason']}"
                        else:
                            decision_text = (
                                f"Được tính vào nhóm chờ "
                                f"({len(live_state['pending'])}/5). {decision['reason']}"
                            )
                st.session_state["last_dashboard_decision"] = decision_text
        else:
            st.warning("Hãy nhập một câu hỏi trước khi chạy đối chứng.")

    state = st.session_state.get("last_qa_result")
    if not state:
        return

    st.caption(f"Kết quả cho: {state['question']}")
    st.info(st.session_state.get("last_dashboard_decision", ""))

    rag_res = state["rag"]
    graph_res = state["graphrag"]
    sub_res = state["subgraph"]
    bench = state["benchmark"]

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
        "2. Vùng đồ thị tri thức được kích hoạt",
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
    st.markdown(
        "<style>"
        ".block-container{padding-top:2.45rem!important;padding-bottom:.25rem!important}"
        "[data-testid='stMain']{overflow-y:hidden!important}"
        "</style>",
        unsafe_allow_html=True,
    )
    leiden = analysis["leiden"]
    node_to_comm = leiden["node_to_community"]
    _render_community_header(leiden)

    all_nodes = sorted(str(n) for n in graph.nodes())
    c1, c2 = st.columns([1, 1.8])
    with c1:
        comm_options = ["Tất cả cộng đồng"] + [
            f"Cộng đồng C{c['community_id']} ({c['size']} đỉnh)" for c in leiden["communities"]
        ]
        selected_comm_label = st.selectbox("Lọc theo cộng đồng Leiden", comm_options, filter_mode=None)
        seed_entities = st.multiselect(
            "Thực thể hạt giống",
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
            render_booktabs_table(
                headers=["Thực thể", "Điểm PPR", "Cụm", "Bậc"],
                rows=[
                    [n, f"{s:.5f}", f"C{node_to_comm.get(n, -1)}", str(graph.degree(n))]
                    for n, s in list(ppr_map.items())[:8]
                ],
                highlight_rows=set(range(min(len(seed_entities), 8))),
                fixed_height=120,
                top_margin=26,
            )
        else:
            render_booktabs_table(
                headers=["Cụm Leiden", "Số đỉnh", "Thực thể tiêu biểu"],
                rows=[
                    [f"C{c['community_id']}", str(c["size"]), ", ".join(c["top_nodes"][:5])]
                    for c in leiden["communities"]
                ],
                fixed_height=120,
                top_margin=26,
            )

    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
    _, stats_col, _ = st.columns([1, 4, 1])
    with stats_col:
        stats = st.columns(4, gap="small")
        stats[0].metric("Nodes", f"{analysis['metrics']['num_nodes']:,}")
        stats[1].metric("Edges", f"{analysis['metrics']['num_edges']:,}")
        stats[2].metric("Average Degree", f"{analysis['metrics']['avg_degree']:.2f}")
        stats[3].metric("Communities", f"{leiden['num_communities']:,}")

    html_str = build_pyvis_html(
        graph=graph,
        node_to_community=node_to_comm,
        highlight_nodes=highlight_nodes,
        neighbor_nodes=neighbor_nodes,
        pagerank_scores=ppr_map,
        height="400px",
        max_nodes=cfg["max_nodes"],
        physics=cfg["physics"],
        theme="light",
    )
    components.html(html_str, height=420, scrolling=False)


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


def _render_dashboard(graph_analysis: dict[str, Any]) -> None:
    st.markdown("""
    <style>
      [data-testid="stMain"] {height:calc(100vh - 39px)!important;overflow:hidden!important;background:#F0F2F5!important;color:#202124!important;font-family:"Segoe UI",Arial,sans-serif!important}
      [data-testid="stMain"] .block-container {max-width:none!important;height:100%!important;overflow:hidden!important;padding:58px 12px 6px!important}
      [data-testid="stHeader"] {display:flex!important;align-items:center;height:39px!important;min-height:39px!important;background:#F0F2F5!important;padding:0 12px}
      [data-testid="stHeader"]::after {content:"LightRAG Evaluation Dashboard  |  Benchmarking · Retrieval Quality · Live Monitoring";display:block;margin-left:12px;color:#24364b;font:600 15px "Segoe UI",Arial,sans-serif;white-space:nowrap}
      [data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 {font-family:"Segoe UI",Arial,sans-serif!important}
      [data-testid="stMain"] h1 {font-size:22px!important;margin:0 0 8px!important}
      [data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:4px!important}
      [data-testid="stMain"] [data-testid="stHorizontalBlock"] {gap:6px!important}
      [data-testid="stMain"] [data-testid="stMetric"] {background:#fff;border:1px solid #E5E7EB;border-radius:2px;padding:7px 10px}
      [data-testid="stMain"] [data-testid="stMetricLabel"] p {font-size:12px!important;color:#5f6368!important}
      [data-testid="stMain"] [data-testid="stMetricValue"] {font-size:25px!important;color:#244a78!important}
      [data-testid="stMain"] [data-testid="stAlert"] {padding:6px 10px!important;border-radius:2px!important}
      [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border:1px solid #E5E7EB;border-radius:2px;padding:8px 10px}
      [data-testid="stMain"] h2 {font-size:16px!important;margin:2px 0 4px!important}
    </style>
    """, unsafe_allow_html=True)
    report, is_sample = discover_eval_report(PROJECT_ROOT)

    graph_metrics = graph_analysis["metrics"]
    overall = report.get("overall_comparison", {})
    preferred = next((v for k, v in overall.items() if "light" in k.lower()), next(iter(overall.values()), {}))
    kpis = [
        ("Accuracy", f"{preferred['accuracy']:.1%}" if preferred.get("accuracy") is not None else "—"),
        ("Faithfulness", f"{preferred['faithfulness']:.1%}" if preferred.get("faithfulness") is not None else "—"),
        ("Evidence Recall", f"{preferred['evidence_recall']:.1%}" if preferred.get("evidence_recall") is not None else "—"),
        ("Avg Latency", f"{preferred['latency_seconds']:.2f} s" if preferred.get("latency_seconds") is not None else "—"),
        ("Avg Tokens / Query", f"{preferred['total_tokens']:,.0f}" if preferred.get("total_tokens") is not None else "—"),
        ("Context Relevance", f"{preferred['context_relevance']:.1%}" if preferred.get("context_relevance") is not None else "—"),
    ]
    kpi_cols = st.columns(6, gap="small")
    for col, (label, value) in zip(kpi_cols, kpis):
        with col:
            st.metric(label, value)

    st.caption("DỮ LIỆU MẪU" if is_sample else "BÁO CÁO THẬT")
    by_cat = report.get("by_category", {})
    if by_cat:
        st.markdown("#### Benchmark Performance by Question Type")
        metrics = [("accuracy", "Accuracy (%)"), ("evidence_recall", "Evidence Recall (%)"),
                   ("faithfulness", "Faithfulness (%)"), ("rouge_l", "ROUGE-L (%)")]
        for row_start in (0, 2):
            cols = st.columns(2)
            for col, (metric_key, metric_label) in zip(cols, metrics[row_start:row_start + 2]):
                with col:
                    with st.container(border=True):
                        fig_cat = make_category_benchmark_figure(by_cat, metric_key, metric_label)
                        fig_cat.set_size_inches(6.0, 1.6)
                        st.pyplot(fig_cat, width="stretch")
                        plt.close(fig_cat)

def main() -> None:
    inject_freehand_css()
    cfg = _render_sidebar()

    if cfg["page"] == "Dashboard":
        try:
            _, dashboard_analysis = load_and_analyze_graph(str(cfg["graph_path"]))
            _render_dashboard(dashboard_analysis)
        except Exception as exc:
            st.error(f"Không tải được dữ liệu Dashboard: {exc}")
        return

    if cfg["page"] != "Khám phá đồ thị":
        render_masthead()
        render_hero()

    try:
        graph, analysis = load_and_analyze_graph(str(cfg["graph_path"]))
    except Exception as exc:
        st.error(f"Không đọc được file đồ thị `{cfg['graph_path']}`: {exc}")
        return

    if cfg["page"] == "Hỏi đáp":
        _render_tab_qa(cfg, graph, analysis)
    elif cfg["page"] == "Khám phá đồ thị":
        _render_tab_graph_explorer(cfg, graph, analysis)
    else:
        _render_tab_data_mining(cfg, graph, analysis)


if __name__ == "__main__":
    main()
