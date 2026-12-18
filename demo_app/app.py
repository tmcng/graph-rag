"""Web App Demo Streamlit: So sánh RAG thường vs. GraphRAG theo phong cách Microsoft FreeHand."""

from __future__ import annotations

import html
import hashlib
import json
import re
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo_app.runtime import refresh_chat_imports

refresh_chat_imports()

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


@st.cache_resource(max_entries=1)
def _cached_adapters(class_ids: tuple[int, int], source_versions: tuple[int, int]) -> tuple[BaselineRAGAdapter, GraphRAGAdapter]:
    # Reuse expensive models only while the imported adapter classes stay the same.
    return BaselineRAGAdapter(PROJECT_ROOT), GraphRAGAdapter(PROJECT_ROOT)


def get_adapters() -> tuple[BaselineRAGAdapter, GraphRAGAdapter]:
    versions = ((PROJECT_ROOT / "demo_app/adapters.py").stat().st_mtime_ns,
                (PROJECT_ROOT / "rag_baseline/rag_pipeline.py").stat().st_mtime_ns)
    return _cached_adapters((id(BaselineRAGAdapter), id(GraphRAGAdapter)), versions)


def _restart_pipelines() -> None:
    refresh_chat_imports()
    _cached_adapters.clear()
    if "graph_rag" in sys.modules:
        sys.modules["graph_rag"].reset_cached_pipeline()
    st.session_state.pop("pipeline_status", None)
    st.session_state["rag_enabled"] = True
    st.session_state["graphrag_enabled"] = True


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


def _render_community_header(sizes: dict[int, int]) -> None:
    """Keep the full size-ordered Leiden legend in a five-column scroll area."""
    if not sizes:
        return
    badges = []
    for cid, size in sizes.items():
        color = COMMUNITY_PALETTE[cid % len(COMMUNITY_PALETTE)]
        badges.append(
            f'<span class="fh-community-chip" style="--community-color:{color}" '
            f'title="C{cid} ({size} đỉnh)"><b>C{cid}</b><span>({size} đỉnh)</span></span>'
        )
    st.markdown(
        '<div class="fh-community-header" tabindex="0" role="region" '
        'aria-label="Cộng đồng Leiden theo số đỉnh giảm dần. Cuộn ngang để xem thêm.">'
        + "".join(badges) + "</div>",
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
    if page != "Hỏi đáp":
        # Keep the user's choices while Streamlit removes inactive widgets.
        for key in ("rag_enabled", "graphrag_enabled", "qa_graph_backend", "sidebar_graph_select"):
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
        if "active_graph" in st.session_state:
            graph_path, is_sample = st.session_state["active_graph"]
        else:
            _, graph_path, is_sample = discover_graph_files(PROJECT_ROOT)[0]
        return {"page": page, "graph_path": graph_path, "is_sample_graph": is_sample, "physics": True}

    with st.sidebar.expander("📓 Sổ tay cấu hình", expanded=True):
        rag_status_slot, graphrag_status_slot = _render_sidebar_settings()

    cfg = st.session_state["sidebar_cfg"] | {"page": page}
    cfg["rag_status_slot"] = rag_status_slot
    cfg["graphrag_status_slot"] = graphrag_status_slot
    baseline_adapter, graphrag_adapter = get_adapters()
    for key in ("rag", "graphrag"):
        if not cfg[f"{key}_enabled"]:
            _show_pipeline_status(cfg, key, "off")
        elif key == "rag" and cfg["rag_mode"] == "live" and (reason := baseline_adapter.live_unavailable_reason()):
            _show_pipeline_status(cfg, key, "error", reason)
        elif key == "graphrag" and cfg["graphrag_mode"] == "live" and (reason := graphrag_adapter.lightrag_unavailable_reason()):
            _show_pipeline_status(cfg, key, "error", reason)
        else:
            _show_pipeline_status(cfg, key, "ready", cfg[f"{key}_mode"])
    return cfg


def _show_pipeline_status(cfg: dict[str, Any], key: str, state: str, detail: str = "") -> None:
    name = "RAG thường" if key == "rag" else "GraphRAG"
    detail = {
        "live": "Live",
        "graph_live": "GraphML + LLM",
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
    graph_modes = {
        "graph_live": "Live · GraphML + LLM",
        "live": "Live · LightRAG",
        "demo_ppr": "Demo · Graph-PPR",
    }
    reason = get_adapters()[1].lightrag_unavailable_reason()
    if reason:
        del graph_modes["live"]
    graph_mode = st.selectbox("Chế độ GraphRAG", list(graph_modes), format_func=graph_modes.get,
                              key="qa_graph_backend", disabled=not graphrag_enabled)
    if reason and graphrag_enabled:
        st.caption(f"LightRAG chưa khả dụng vì {reason}.")
    st.button("Kích hoạt lại cả hai", key="restart_pipelines", icon=":material/refresh:",
              width="stretch", on_click=_restart_pipelines)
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
        "graphrag_mode": graph_mode,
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
        # An uploaded graph has no matching native index or associated corpus.
        cfg["graphrag_mode"] = "demo_ppr"
        _show_pipeline_status(cfg, "graphrag", "ready", "Đồ thị tải lên")
    if cfg["rag_enabled"]:
        cfg["rag_enabled"] = False
        _show_pipeline_status(cfg, "rag", "off", "File đồ thị không phải tài liệu RAG")


def _open_chat(history: dict, index: int | None, *, clear: bool = False) -> None:
    if clear:
        history["chats"].clear()
    history["active"] = index
    if index is None:
        st.session_state["qa_history_search"] = ""
    st.session_state["qa_benchmark"] = None
    st.session_state["qa_question"] = ""


def _render_chat_history(history: dict) -> None:
    chats = history["chats"]
    with st.sidebar.container(key="qa_history_panel"):
        st.divider()
        st.button("Đoạn chat mới", icon=":material/add:", key="qa_new", width="stretch",
                  on_click=_open_chat, args=(history, None))
        st.markdown("**Lịch sử trò chuyện**")
        if not chats:
            st.caption("Các cuộc trò chuyện trong phiên này sẽ xuất hiện ở đây.")
            return
        search = normalized_question(st.text_input(
            "Tìm trong lịch sử", placeholder="Tìm trong đoạn chat…", label_visibility="collapsed",
            icon=":material/search:", key="qa_history_search",
        ))
        matches = [i for i in reversed(range(len(chats)))
                   if not search or any(search in normalized_question(t["question"]) for t in chats[i])]
        with st.container(key="qa_turns"):
            if not matches:
                st.caption("Không tìm thấy đoạn chat phù hợp.")
            for i in matches:
                title = " ".join(chats[i][0]["question"].split())
                label = re.sub(r"([\\`*_{}\[\]()<>!~|$])", r"\\\1", title)
                st.button(
                    label, type="tertiary", width="stretch", key=f"qa_chat_{i}",
                    icon=":material/chat_bubble:" if history["active"] == i else None,
                    help=f"{len(chats[i])} lượt · {label}", on_click=_open_chat, args=(history, i),
                )
        with st.popover("Xóa lịch sử", icon=":material/delete_outline:", type="tertiary"):
            st.write("Xóa tất cả đoạn chat của nguồn dữ liệu này trong phiên hiện tại?")
            st.button("Xác nhận xóa", key="qa_clear", on_click=_open_chat,
                      args=(history, None), kwargs={"clear": True})


def _fill_question() -> None:
    st.session_state["qa_question"] = st.session_state["qa_benchmark"] or ""


def _benchmark_picker(questions: list[dict[str, Any]], compact: bool) -> None:
    col_filter, col_select = (st.container(), st.container()) if compact else st.columns([1, 2])
    with col_filter:
        category = st.selectbox(
            "Lọc nhóm câu hỏi", list(CATEGORY_LABELS),
            format_func=CATEGORY_LABELS.get, filter_mode=None,
        )
    labels = {q["question"]: f"[{q['id']}] {q['question'][:90]}" for q in questions
              if category == "all" or q["category"] == category}
    with col_select:
        st.selectbox(
            "Chọn nhanh từ bộ câu hỏi benchmark", list(labels), index=None,
            format_func=labels.get, placeholder="Chọn để điền vào ô chat",
            key="qa_benchmark", on_change=_fill_question,
        )


def _turn_failed(turn: dict) -> bool:
    return all(result is None or result.error for result in (turn["rag"], turn["graphrag"]))


def _render_tab_qa(cfg: dict[str, Any], graph: Any, analysis: dict[str, Any]) -> None:
    questions = get_benchmark_questions()
    benchmark_by_text = {normalized_question(q["question"]): q for q in questions}
    histories = st.session_state.setdefault("qa_histories", {})
    history = histories.setdefault(cfg["data_key"], {"chats": [], "active": None})
    if "turns" in history:
        # Existing independent queries must not become one conversation on hot reload.
        history["chats"] = [[turn] for turn in history.pop("turns")]
    if st.session_state.get("qa_source") != cfg["data_key"]:
        st.session_state["qa_source"] = cfg["data_key"]
        _open_chat(history, history["active"])
    chats = history["chats"]
    active = history["active"]
    turns = chats[active] if active is not None else []

    user_question = (st.chat_input(
        "Nhập câu hỏi hoặc hỏi tiếp trong đoạn chat này…", key="qa_question"
    ) or "").strip()
    if turns or user_question:
        with st.container(key="qa_toolbar", horizontal=True, vertical_alignment="center"):
            st.markdown("**RAG thường & GraphRAG**")
            jump = st.empty()
            with st.popover("Bộ câu hỏi", icon=":material/quiz:"):
                _benchmark_picker(questions, compact=True)
    else:
        render_masthead()
        render_hero()
        render_section_heading("Hỏi đáp song song: RAG thường vs. GraphRAG")
        _benchmark_picker(questions, compact=False)
    retry = bool(turns and _turn_failed(turns[-1]) and not user_question
                 and st.button("Thử lại câu hỏi vừa lỗi", icon=":material/refresh:", key="qa_retry"))
    if retry:
        user_question = turns[-1]["question"]
    if user_question:
        if not cfg["rag_enabled"] and not cfg["graphrag_enabled"]:
            st.warning("Hãy bật ít nhất một pipeline trong sidebar.")
        else:
            with st.spinner("Đang truy xuất và trả lời…"):
                active_benchmark = benchmark_by_text.get(normalized_question(user_question))
                for key in ("rag", "graphrag"):
                    if cfg[f"{key}_enabled"]:
                        _show_pipeline_status(cfg, key, "starting")
                rag_res, graph_res = run_queries(
                    cfg, user_question, active_benchmark, get_adapters(), graph, turns=turns,
                )
                for key, result in (("rag", rag_res), ("graphrag", graph_res)):
                    if result:
                        _show_pipeline_status(cfg, key, "error" if result.error else "ready",
                                              "Xem lỗi bên dưới" if result.error else result.mode)
                sub_res = None
                if graph_res and not graph_res.error:
                    sub_res = extract_query_subgraph(
                        graph=graph, query_text=user_question,
                        retrieved_entities=graph_res.entities or None,
                        hops=cfg["hops"], max_nodes=min(45, cfg["max_nodes"]),
                    )
                    sub_res.pop("subgraph", None)
                if retry:
                    turns.pop()
                turns.append({
                    "question": user_question, "rag": rag_res, "graphrag": graph_res,
                    "subgraph": sub_res, "benchmark": active_benchmark,
                    "graph_version": cfg.get("graph_version"),
                })
                if active is not None:
                    chats.pop(active)
                chats.append(turns)
                history["active"] = len(chats) - 1
                st.session_state["qa_history_search"] = ""

    _render_chat_history(history)
    if not turns:
        return

    latest = turns[-1]
    has_graph = (latest["subgraph"] is not None and graph is not None
                 and latest["graph_version"] == cfg.get("graph_version"))
    if has_graph:
        jump.markdown('<a class="qa-jump" href="#qa-activated">↓ Đồ thị kích hoạt</a>', unsafe_allow_html=True)

    # ChatGPT-style chronological order: older turns above, latest turn pinned in view below.
    view_id = f"{id(turns)}_{len(turns)}"
    last_idx = len(turns) - 1
    with st.container(key=f"qa_pages_{view_id}", autoscroll=False):
        with st.container(key=f"qa_thread_{view_id}", border=False, autoscroll=False):
            for idx, turn in enumerate(turns):
                is_latest = idx == last_idx
                if is_latest and last_idx > 0:
                    st.divider()
                turn_box = st.container(key=f"qa_latest_{view_id}") if is_latest else st.container()
                with turn_box:
                    if idx == 0 and last_idx > 0:
                        st.markdown(f"**Các lượt trước** · {last_idx}")
                    elif idx > 0 and not is_latest:
                        st.divider()
                    with st.chat_message("user"):
                        st.text(turn["question"])
                    if _turn_failed(turn):
                        with st.expander("Lượt hỏi chưa thành công · Xem lỗi", expanded=is_latest):
                            _render_answer(turn)
                    else:
                        _render_answer(turn)
            if last_idx > 0:
                st.html(
                    f"""<script>
                    (function() {{
                      const viewId = {json.dumps(view_id)};
                      const thread = document.querySelector('[class*="st-key-qa_thread_' + viewId + '"]');
                      if (!thread || thread.dataset.pinned === viewId) return;
                      thread.dataset.pinned = viewId;
                      const pin = () => {{
                        const latest = document.querySelector('[class*="st-key-qa_latest_' + viewId + '"]');
                        if (!latest) return;
                        thread.scrollTop = Math.max(
                          0,
                          latest.getBoundingClientRect().top - thread.getBoundingClientRect().top + thread.scrollTop
                        );
                      }};
                      requestAnimationFrame(pin);
                      setTimeout(pin, 80);
                    }})();
                    </script>""",
                    unsafe_allow_javascript=True,
                )

        if has_graph:
            _render_activated_graph(latest, cfg, graph, analysis)


def _render_answer(state: dict) -> None:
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
            if rag_res.mode == "demo_offline":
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
                    st.markdown(f"**{i}. [{ctx.get('title') or (ctx.get('metadata') or {}).get('title', 'Nguồn')}]** `{score_str}`")
                    st.write(ctx.get("text", ""))

    with right_col:
        if graph_res is None:
            st.info("GraphRAG chưa xử lý tài liệu này hoặc đã tắt.")
        elif graph_res.error:
            st.error(graph_res.error)
        else:
            if graph_res.mode == "demo_ppr":
                st.warning("GraphRAG đang dùng dữ liệu Demo hoặc Cache; đây chưa phải kết quả Live.")
            tags_html = "".join(
                f"<span class='fh-tag rose'>{html.escape(str(n))}</span>"
                for n in sub_res["matched_nodes"][:6]
            )
            st.markdown(
                f"<div class='fh-paper-card graphrag'>"
                f"<div class='fh-card-title'>🕸️ {html.escape(graph_res.system_name)}</div>"
                f"<div class='fh-card-note'>{html.escape(graph_res.note)}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(graph_res.answer)
            if tags_html:
                st.markdown(tags_html, unsafe_allow_html=True)
            if graph_res.contexts:
                with st.expander(f"Xem ngữ cảnh GraphRAG đã lấy ({len(graph_res.contexts)} đoạn)"):
                    for i, ctx in enumerate(graph_res.contexts, 1):
                        st.write(f"{i}. {ctx.get('title', 'GraphRAG')}")
                        st.text(ctx.get("text", ""))
            with st.expander(
                f"Xem đường đi đồ thị & điểm PPR ({len(sub_res['paths'])} cạnh)"
            ):
                if sub_res["paths"]:
                    for p in sub_res["paths"][:12]:
                        st.markdown(f"- {p}")
                if sub_res["ppr_scores"]:
                    render_booktabs_table(
                        headers=["Thực thể", "Điểm PPR"],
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


def _render_activated_graph(state: dict, cfg: dict, graph: Any, analysis: dict) -> None:
    sub_res = state["subgraph"]
    st.subheader("Đồ thị được kích hoạt", anchor="qa-activated")
    _render_community_legend(analysis["leiden"])

    ppr_dict = {n: s for n, s in sub_res["ppr_scores"]}
    html_str = _graph_html(
        cfg["graph_version"], graph,
        node_to_community=analysis["leiden"]["node_to_community"],
        highlight_nodes=sub_res["matched_nodes"],
        neighbor_nodes=sub_res["neighbor_nodes"],
        pagerank_scores=ppr_dict,
        height="calc(100vh - 12px)",
        max_nodes=cfg["max_nodes"],
        physics=cfg["physics"],
        theme="light",
    )
    components.html(html_str, height=540, scrolling=False)


@st.fragment
def _render_tab_graph_explorer(cfg: dict[str, Any], graph: Any, analysis: dict[str, Any]) -> None:
    leiden = analysis["leiden"]
    node_to_comm = leiden["node_to_community"]
    sizes = {c["community_id"]: c["size"] for c in leiden["communities"]}
    _render_community_header(sizes)

    controls, depth = st.columns([1, 1])
    max_nodes = controls.slider("Số đỉnh tối đa (PyVis)", 25, 200, 75, step=5)
    hops = depth.radio("Độ sâu mở rộng (hops)", [1, 2], index=1, horizontal=True,
                       help="Số cạnh tối đa tính từ thực thể hạt giống. Bỏ hết hạt giống để xem toàn bộ phạm vi đã chọn.")
    c1, c2 = st.columns([1, 1.8])
    with c1:
        community = st.selectbox(
            "Lọc theo cộng đồng Leiden", [None, *sizes],
            format_func=lambda cid: "Tất cả cộng đồng" if cid is None else f"C{cid} · {sizes[cid]:,} đỉnh",
            help="Nhập mã cộng đồng, ví dụ C12, để tìm nhanh.",
        )
        scope = graph if community is None else graph.subgraph(
            [node for node in graph if node_to_comm.get(node) == community]
        )
        nodes = sorted(scope.nodes(), key=str)
        default_seeds = []
        if community is None:
            default_seeds = ["Hoàng Hoa Thám"] if "Hoàng Hoa Thám" in scope else nodes[:1]
        seed_entities = st.multiselect(
            "Thực thể hạt giống", nodes, default=default_seeds, max_selections=4,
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
        height="calc(100vh - 12px)",
        max_nodes=max_nodes,
        physics=cfg["physics"],
        theme="light",
    )
    st.iframe(html_str, height="stretch")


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
    if cfg["page"] == "Hỏi đáp":
        _prepare_uploaded_data(cfg)
        st.session_state["active_graph"] = (cfg["graph_path"], cfg["is_sample_graph"])
        uploaded = cfg["uploaded_file"]
        upload_key = (
            hashlib.sha256(Path(uploaded.name).suffix.lower().encode() + b"\0" + uploaded.getvalue()).hexdigest()
            if uploaded is not None else "default"
        )
        cfg["data_key"] = (upload_key, str(cfg["graph_path"]), cfg["rag_mode"])

    if cfg["page"] == "Dashboard":
        try:
            render_dashboard(PROJECT_ROOT, cfg["graph_path"], cfg["is_sample_graph"])
        except Exception as exc:
            st.error(f"Không tải được dữ liệu Dashboard: {exc}")
        return

    if cfg["page"] == "Hỏi đáp" and not cfg["graphrag_enabled"]:
        _render_tab_qa(cfg, None, {})
        return

    try:
        cfg["graph_version"] = (str(cfg["graph_path"]), cfg["graph_path"].stat().st_mtime_ns)
        graph, analysis = load_and_analyze_graph(*cfg["graph_version"])
    except Exception as exc:
        st.error(f"Không đọc được file đồ thị `{cfg['graph_path']}`: {exc}")
        if cfg["page"] == "Hỏi đáp":
            _show_pipeline_status(cfg, "graphrag", "error", "Không đọc được đồ thị")
        if cfg["page"] == "Hỏi đáp" and cfg["rag_enabled"]:
            cfg["graphrag_enabled"] = False
            _render_tab_qa(cfg, None, {})
        return

    if cfg["page"] == "Hỏi đáp":
        _render_tab_qa(cfg, graph, analysis)
    else:
        explore, analyze = st.tabs(["Khám phá", "Phân tích chuyên sâu"], key="graph_tab", on_change="rerun")
        if explore.open:
            with explore, st.container(key="graph_explore", gap="xsmall", border=False):
                _render_tab_graph_explorer(cfg, graph, analysis)
        if analyze.open:
            with analyze, st.container(key="graph_analyze", gap="xsmall", border=False):
                _render_tab_data_mining(cfg, graph, analysis)


if __name__ == "__main__":
    main()
