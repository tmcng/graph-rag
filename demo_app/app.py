"""Web App Demo Streamlit: So sánh RAG thường vs. GraphRAG theo phong cách Microsoft FreeHand."""

from __future__ import annotations

import html
import hashlib
import json
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo_app.adapters import (
    BaselineRAGAdapter,
    GraphRAGAdapter,
    discover_graph_files,
    load_all_benchmark_questions,
)
from demo_app.dashboard import render_dashboard
from demo_app.dashboard_state import normalized_question
from demo_app.live import run_queries
from demo_app.theme import (
    inject_freehand_css,
    make_degree_distribution_figure,
    render_booktabs_table,
    render_closing_quote,
    render_hero,
    render_kpi_strip,
    render_masthead,
    render_section_heading,
    pipeline_status_html,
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


@st.cache_data(show_spinner=False, max_entries=8)
def load_and_analyze_graph(graph_path_str: str, modified_ns: int) -> tuple[Any, dict[str, Any]]:
    graph = load_graph_file(graph_path_str)
    analysis = compute_extended_graph_analysis(graph)
    return graph, analysis


@st.cache_data(show_spinner=False, max_entries=12)
def _graph_html(version: tuple, _graph: Any, **options: Any) -> str:
    # The file path and modification time identify the graph without hashing NetworkX.
    return build_pyvis_html(graph=_graph, **options)


def _figure_png(fig: plt.Figure) -> bytes:
    try:
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
        return buffer.getvalue()
    finally:
        plt.close(fig)


@st.cache_data(show_spinner=False, max_entries=8)
def _degree_png(histogram: dict, avg_degree: float) -> bytes:
    return _figure_png(make_degree_distribution_figure(histogram, avg_degree))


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
    if st.session_state.pop("open_graph", False):
        st.session_state["demo_page"] = "Đồ thị tri thức"
    page = st.sidebar.radio(
        "Trang",
        ["Dashboard", "Hỏi đáp", "Đồ thị tri thức"],
        key="demo_page",
        label_visibility="collapsed",
    )
    with st.sidebar.expander("📓 Sổ tay cấu hình", expanded=False):
        rag_status_slot, graphrag_status_slot = _render_sidebar_settings()

    cfg = st.session_state["sidebar_cfg"] | {"page": page}
    cfg["rag_status_slot"] = rag_status_slot
    cfg["graphrag_status_slot"] = graphrag_status_slot
    baseline_adapter, graphrag_adapter = get_adapters()
    prior = st.session_state.get("pipeline_status", {})
    for key, adapter, mode in (
        ("rag", baseline_adapter, cfg["rag_mode"]),
        ("graphrag", graphrag_adapter, cfg["graphrag_mode"]),
    ):
        same_graph = key != "graphrag" or prior.get(key, {}).get("graph_path") == str(cfg["graph_path"])
        if not cfg[f"{key}_enabled"]:
            _show_pipeline_status(cfg, key, "off")
        elif prior.get(key, {}).get("mode") == mode and same_graph and prior[key]["state"] != "off":
            saved = prior[key]
            _show_pipeline_status(cfg, key, saved["state"], saved.get("detail", ""))
        elif key == "rag" and mode == "live" and (reason := adapter.live_unavailable_reason()):
            _show_pipeline_status(cfg, key, "error", reason)
        elif key == "graphrag" and mode == "live" and not adapter.is_live_module_available():
            _show_pipeline_status(cfg, key, "error", "Thiếu module graph_rag")
        else:
            _show_pipeline_status(cfg, key, "ready")
    return cfg


def _show_pipeline_status(cfg: dict[str, Any], key: str, state: str, detail: str = "") -> None:
    name = "RAG thường" if key == "rag" else "GraphRAG"
    detail = {
        "live": "Live",
        "batch_cache": "Batch Cache",
        "demo_offline": "Demo Offline",
        "demo_ppr": "Demo Graph-PPR",
    }.get(detail, detail)
    cfg[f"{key}_status_slot"].markdown(
        pipeline_status_html(name, state, detail), unsafe_allow_html=True
    )
    st.session_state.setdefault("pipeline_status", {})[key] = {
        "mode": cfg["rag_mode" if key == "rag" else "graphrag_mode"],
        "state": state,
        "detail": detail,
        "graph_path": str(cfg["graph_path"]) if key == "graphrag" else "",
    }


def _status_slot(key: str, name: str) -> Any:
    saved = st.session_state.get("pipeline_status", {}).get(key, {})
    return st.markdown(
        pipeline_status_html(name, saved.get("state", "starting"), saved.get("detail", "")),
        unsafe_allow_html=True,
    )


def _render_sidebar_settings() -> tuple[Any, Any]:
    rag_title, rag_switch = st.columns([4, 1])
    with rag_title:
        rag_status_slot = _status_slot("rag", "RAG thường")
    with rag_switch:
        rag_enabled = st.toggle("Bật RAG thường", value=True, key="rag_enabled", label_visibility="collapsed")

    graph_title, graph_switch = st.columns([4, 1])
    with graph_title:
        graphrag_status_slot = _status_slot("graphrag", "GraphRAG")
    with graph_switch:
        graphrag_enabled = st.toggle("Bật GraphRAG", value=True, key="graphrag_enabled", label_visibility="collapsed")
    graph_options = discover_graph_files(PROJECT_ROOT)
    real_graphs = [path for _, path, sample in graph_options if not sample]
    if len(real_graphs) > 1:
        graph_path = st.selectbox(
            "Chọn file đồ thị", real_graphs, format_func=lambda path: path.name,
            key="sidebar_graph_select", filter_mode=None,
        )
    else:
        graph_path = graph_options[0][1]
    is_sample_graph = not real_graphs
    uploaded_file = st.file_uploader(
        "Tải tài liệu hoặc đồ thị",
        type=["txt", "md", "json", "graphml", "gml"],
        help="Tài liệu nguồn: TXT, MD, JSON. Đồ thị đã dựng: GraphML, GML, JSON.",
    )

    st.session_state["sidebar_cfg"] = {
        "graph_path": graph_path,
        "is_sample_graph": is_sample_graph,
        "rag_mode": "live",
        "graphrag_mode": "auto",
        "rag_enabled": rag_enabled,
        "graphrag_enabled": graphrag_enabled,
        "uploaded_file": uploaded_file,
        "max_nodes": 80,
        "hops": 1,
        "physics": True,
    }
    return rag_status_slot, graphrag_status_slot


def _prepare_uploaded_data(cfg: dict[str, Any]) -> None:
    uploaded = cfg["uploaded_file"]
    if uploaded is None:
        return

    payload = uploaded.getvalue()
    suffix = Path(uploaded.name).suffix.lower()
    kind = "graph" if suffix in {".graphml", ".gml"} else "document"
    if suffix == ".json":
        try:
            data = json.loads(payload.decode("utf-8-sig"))
            if isinstance(data, dict) and "nodes" in data and ("links" in data or "edges" in data):
                kind = "graph"
            elif not (
                isinstance(data, list) and any(isinstance(item, dict) and (item.get("content") or item.get("text")) for item in data)
                or isinstance(data, dict) and (data.get("content") or data.get("text"))
            ):
                raise ValueError("JSON phải chứa tài liệu có content/text hoặc đồ thị nodes/links.")
        except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
            cfg["rag_enabled"] = False
            cfg["graphrag_enabled"] = False
            _show_pipeline_status(cfg, "rag", "error", "JSON không hợp lệ")
            _show_pipeline_status(cfg, "graphrag", "error", "JSON không hợp lệ")
            st.sidebar.error(f"Không đọc được file JSON: {exc}")
            return

    digest = hashlib.sha256(suffix.encode() + b"\0" + payload).hexdigest()[:20]
    upload_root = Path(tempfile.gettempdir()) / "graph_rag_demo_uploads" / digest

    if kind == "document":
        if cfg["rag_enabled"]:
            source_dir = upload_root / "source"
            index_dir = upload_root / "rag_index"
            adapter = BaselineRAGAdapter(PROJECT_ROOT, data_dir=source_dir, index_dir=index_dir)
            try:
                if not adapter.is_index_available():
                    _show_pipeline_status(cfg, "rag", "starting", "Đang lập chỉ mục file tải lên")
                    source_dir.mkdir(parents=True, exist_ok=True)
                    (source_dir / f"source{suffix}").write_bytes(payload)
                    from rag_baseline.config import RAGConfig
                    from rag_baseline.rag_pipeline import BaselineRAG

                    config = RAGConfig()
                    config.data_dir = source_dir
                    config.index_dir = index_dir
                    config.embedding_provider = "local"
                    config.embedding_model = adapter.EMBEDDING_MODEL
                    config.device = "cpu"
                    config.use_fp16 = False
                    config.validate()
                    BaselineRAG(config=config).build_index(show_progress=False)
                cfg["rag_adapter"] = adapter
                _show_pipeline_status(cfg, "rag", "ready", "File tải lên")
            except Exception as exc:
                cfg["rag_enabled"] = False
                _show_pipeline_status(cfg, "rag", "error", str(exc))
                st.sidebar.error(f"Không tạo được FAISS index: {exc}")
        if cfg["graphrag_enabled"]:
            cfg["graphrag_enabled"] = False
            _show_pipeline_status(cfg, "graphrag", "off", "Chưa có pipeline tạo đồ thị từ tài liệu")
            st.sidebar.info("GraphRAG chưa hỗ trợ tài liệu tải lên; công tắc GraphRAG chỉ áp dụng cho đồ thị đã có.")
        return

    if cfg["graphrag_enabled"]:
        upload_root.mkdir(parents=True, exist_ok=True)
        graph_path = upload_root / f"graph{suffix}"
        if not graph_path.exists():
            graph_path.write_bytes(payload)
        cfg["graph_path"] = graph_path
        cfg["is_sample_graph"] = False
        _show_pipeline_status(cfg, "graphrag", "ready", "Đồ thị tải lên")
    if cfg["rag_enabled"]:
        cfg["rag_enabled"] = False
        _show_pipeline_status(cfg, "rag", "off", "File đồ thị không phải tài liệu RAG")


@st.fragment
def _question_inputs(questions: list[dict[str, Any]]) -> None:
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
    if st.session_state.get("qa_default") != default_q:
        st.session_state["qa_default"] = default_q
        st.session_state["qa_question"] = default_q
    st.text_area(
        "Câu hỏi kiểm thử",
        key="qa_question",
        height=84,
        placeholder="Nhập câu hỏi tự do hoặc chọn một câu trong bộ 80 ở phía trên",
    )


def _render_tab_qa(cfg: dict[str, Any], graph: Any, analysis: dict[str, Any]) -> None:
    questions = get_benchmark_questions()
    benchmark_by_text = {normalized_question(q["question"]): q for q in questions}

    st.markdown(
        "<div class='fh-sec-head qa-section-heading'><h2 class='fh-h2'><span>Hỏi đáp song song: RAG thường vs. GraphRAG</span></h2>"
        "<div class='fh-sec-sub'>Chọn từ bộ 80 câu benchmark Nhà Nguyễn (5 loại) hoặc tự đặt câu hỏi để kiểm chứng sự khác biệt.</div></div>",
        unsafe_allow_html=True,
    )

    _question_inputs(questions)
    user_question = st.session_state["qa_question"]
    run_clicked = st.button("Chạy đối chứng RAG vs. GraphRAG", type="primary", use_container_width=True)

    if run_clicked:
        if not cfg["rag_enabled"] and not cfg["graphrag_enabled"]:
            st.warning("Hãy bật ít nhất một pipeline trong sidebar.")
        elif user_question.strip():
            with st.spinner("Đang truy xuất song song từ hai pipeline..."):
                active_benchmark = benchmark_by_text.get(normalized_question(user_question))
                for key in ("rag", "graphrag"):
                    if cfg[f"{key}_enabled"]:
                        _show_pipeline_status(cfg, key, "starting")
                rag_res, graph_res = run_queries(
                    cfg, user_question.strip(), active_benchmark, get_adapters(), graph,
                )
                for key, result in (("rag", rag_res), ("graphrag", graph_res)):
                    if result:
                        _show_pipeline_status(cfg, key, "error" if result.error else "ready",
                                              "Xem lỗi bên dưới" if result.error else result.mode)
                sub_res = None
                if graph_res and not graph_res.error:
                    sub_res = extract_query_subgraph(
                        graph=graph, query_text=user_question.strip(),
                        retrieved_entities=graph_res.entities or None,
                        hops=cfg["hops"], max_nodes=min(45, cfg["max_nodes"]),
                    )
                st.session_state["last_qa_result"] = {
                    "question": user_question.strip(),
                    "rag": rag_res,
                    "graphrag": graph_res,
                    "subgraph": sub_res,
                    "benchmark": active_benchmark,
                    "data_key": cfg["data_key"],
                }

        else:
            st.warning("Hãy nhập một câu hỏi trước khi chạy đối chứng.")

    state = st.session_state.get("last_qa_result")
    if not state or state.get("data_key") != cfg["data_key"]:
        return

    st.caption(f"Kết quả cho: {state['question']}")
    st.caption("Xem số đo Live trong Dashboard · Phân tích lỗi & Live. Điểm benchmark chỉ cập nhật sau khi chấm theo đợt.")

    rag_res = state["rag"]
    graph_res = state["graphrag"]
    sub_res = state["subgraph"]
    bench = state["benchmark"]

    # Hai cột trả lời song song trên thẻ giấy trắng
    left_col, right_col = st.columns(2)
    with left_col:
        if rag_res is None:
            st.info("RAG thường đã tắt.")
        elif rag_res.error:
            st.error(rag_res.error)
        else:
            if rag_res.mode != "live":
                st.warning(
                    "RAG đang dùng kết quả lưu sẵn hoặc Demo Offline; "
                    "đây không phải kết quả truy vấn FAISS + Reranker + LLM trực tiếp."
                )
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
        if graph_res is None:
            st.info("GraphRAG chưa xử lý tài liệu này hoặc đã tắt.")
        elif graph_res.error:
            st.error(graph_res.error)
        else:
            if graph_res.mode != "live":
                st.warning("GraphRAG đang dùng dữ liệu Demo hoặc Cache; đây chưa phải kết quả Live.")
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
    if sub_res is None:
        return
    render_section_heading(
        "2. Vùng đồ thị tri thức được kích hoạt",
    )
    _render_community_legend(analysis["leiden"])

    ppr_dict = {n: s for n, s in sub_res["ppr_scores"]}
    html_str = _graph_html(
        cfg["graph_version"], graph,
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


@st.fragment
def _render_tab_graph_explorer(cfg: dict[str, Any], graph: Any, analysis: dict[str, Any]) -> None:
    leiden = analysis["leiden"]
    node_to_comm = leiden["node_to_community"]
    _render_community_header(leiden)

    controls, depth = st.columns([1, 1])
    max_nodes = controls.slider("Số đỉnh tối đa (PyVis)", 25, 200, 80, step=5)
    hops = depth.radio("Độ sâu mở rộng (hops)", [1, 2], horizontal=True,
                       help="Số cạnh tối đa tính từ thực thể hạt giống. Bỏ hết hạt giống để xem toàn bộ phạm vi đã chọn.")
    c1, c2 = st.columns([1, 1.8])
    with c1:
        community = st.selectbox(
            "Lọc theo cộng đồng Leiden", [None, *sorted(set(node_to_comm.values()))],
            format_func=lambda cid: "Tất cả cộng đồng" if cid is None else f"Cộng đồng C{cid}",
            filter_mode=None,
        )
        scope = graph if community is None else graph.subgraph(
            [node for node in graph if node_to_comm.get(node) == community]
        )
        nodes = sorted(scope.nodes(), key=str)
        seed_entities = st.multiselect(
            "Thực thể hạt giống", nodes, default=nodes[:1] if community is None else [], max_selections=4,
        )

    ppr_map = {}
    neighbor_nodes = []
    if seed_entities:
        nearby = nx.multi_source_dijkstra_path_length(scope, seed_entities, cutoff=hops, weight=None)
        scope = scope.subgraph(nearby)
        ppr_map = dict(run_personalized_pagerank(scope, seed_nodes=seed_entities, top_k=max_nodes))
        neighbor_nodes = [n for n in ppr_map if n not in seed_entities][:15]

    with c2:
        if seed_entities and ppr_map:
            render_booktabs_table(
                headers=["Thực thể", "Điểm PPR", "Cụm", "Bậc"],
                rows=[
                    [n, f"{s:.5f}", f"C{node_to_comm.get(n, -1)}", str(scope.degree(n))]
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

    st.caption(f"Hiển thị {min(len(scope), max_nodes)} / {len(scope)} đỉnh trong phạm vi đã chọn.")
    html_str = _graph_html(
        (cfg["graph_version"], community, tuple(seed_entities), hops), scope,
        node_to_community=node_to_comm,
        highlight_nodes=seed_entities,
        neighbor_nodes=neighbor_nodes,
        pagerank_scores=ppr_map,
        height="400px",
        max_nodes=max_nodes,
        physics=cfg["physics"],
        theme="light",
    )
    components.html(html_str, height=420, scrolling=False)


def _render_tab_data_mining(cfg: dict[str, Any], graph: Any, analysis: dict[str, Any]) -> None:
    m = analysis["metrics"]
    leiden = analysis["leiden"]
    deg_stats = analysis["degree_stats"]
    render_kpi_strip([
        {"label": "Đỉnh cô lập", "value": str(m.get("isolated_nodes", 0)), "sub": f"Mật độ {m['density']:.4f}"},
        {"label": "Bậc lớn nhất", "value": str(deg_stats["max"]), "sub": f"P90 {deg_stats['p90']}"},
        {"label": "Cộng đồng Leiden", "value": str(leiden["num_communities"]), "sub": f"Modularity {leiden['modularity']:.3f}"},
        {"label": "Thành phần lớn nhất", "value": f"{m['largest_component_ratio']:.1%}", "sub": f"{m['largest_component_nodes']} đỉnh"},
    ])
    st.markdown("#### Cộng đồng và thực thể tiêu biểu")
    render_booktabs_table(
        ["Cộng đồng", "Số đỉnh", "Thực thể tiêu biểu"],
        [[f"C{c['community_id']}", str(c["size"]), ", ".join(c["top_nodes"][:5])] for c in leiden["communities"]],
        max_height=220,
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Phân bố bậc đỉnh (Degree Distribution)**")
        st.image(_degree_png(deg_stats.get("histogram", {}), m["avg_degree"]), width="stretch")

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
            on_click="ignore",
            use_container_width=True,
        )


def main() -> None:
    inject_freehand_css()
    cfg = _render_sidebar()
    _prepare_uploaded_data(cfg)
    uploaded = cfg["uploaded_file"]
    upload_key = (
        hashlib.sha256(Path(uploaded.name).suffix.lower().encode() + b"\0" + uploaded.getvalue()).hexdigest()
        if uploaded is not None else "default"
    )
    cfg["data_key"] = (
        upload_key, cfg["rag_enabled"], cfg["graphrag_enabled"], str(cfg["graph_path"])
    )

    if cfg["page"] == "Dashboard":
        try:
            render_dashboard(PROJECT_ROOT, cfg["graph_path"], cfg["is_sample_graph"])
        except Exception as exc:
            st.error(f"Không tải được dữ liệu Dashboard: {exc}")
        return

    if cfg["page"] == "Hỏi đáp":
        render_masthead()
        render_hero()

    if cfg["page"] == "Hỏi đáp" and not cfg["graphrag_enabled"]:
        _render_tab_qa(cfg, None, {})
        return

    try:
        cfg["graph_version"] = (str(cfg["graph_path"]), cfg["graph_path"].stat().st_mtime_ns)
        graph, analysis = load_and_analyze_graph(*cfg["graph_version"])
    except Exception as exc:
        st.error(f"Không đọc được file đồ thị `{cfg['graph_path']}`: {exc}")
        _show_pipeline_status(cfg, "graphrag", "error", "Không đọc được đồ thị")
        return

    if cfg["page"] == "Hỏi đáp":
        _render_tab_qa(cfg, graph, analysis)
    else:
        st.markdown("## Đồ thị tri thức")
        source = "Đồ thị mẫu" if cfg["is_sample_graph"] else cfg["graph_path"].name
        st.caption(f"{source} · {graph.number_of_nodes():,} đỉnh · {graph.number_of_edges():,} cạnh")
        explore, analyze = st.tabs(["Khám phá", "Phân tích chuyên sâu"], key="graph_tab", on_change="rerun")
        if explore.open:
            with explore:
                _render_tab_graph_explorer(cfg, graph, analysis)
        if analyze.open:
            with analyze:
                _render_tab_data_mining(cfg, graph, analysis)


if __name__ == "__main__":
    main()
