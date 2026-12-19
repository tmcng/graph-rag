"""Keep batch evaluation and explicit live queries separate."""

import json

from collections import defaultdict
from pathlib import Path
from statistics import mean

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from demo_app.adapters import discover_eval_report
from evaluation.mining import paired_answers
from demo_app.research import research_panel
from demo_app.experiments import experiments
from graph_analysis.analyzer import PAPER_GRAPH_BENCHMARK
from demo_app.theme import render_booktabs_table

METHODS = {
    "rag_no_rerank": "RAG không rerank",
    "rag_rerank": "RAG + rerank",
    "lightrag": "LightRAG",
}
LEVELS = {
    "fact_retrieval": "L1 · Tra cứu",
    "complex_reasoning": "L2 · Suy luận",
    "contextual_summarization": "L3 · Tóm tắt",
    "creative_generation": "L4 · Sáng tạo",
    "unanswerable": "Không có đáp án",
}
QUALITY = {
    "accuracy": "Accuracy",
    "faithfulness": "Faithfulness",
    "rouge_l": "ROUGE-L",
    "evidence_coverage": "Evidence Coverage",
}
RETRIEVAL = {
    "evidence_recall": "Evidence Recall",
    "context_relevance": "Context Relevance",
    "context_precision": "Context Precision",
    "noise_ratio": "Noise Ratio",
    "source_hit": "Source Hit",
}
COST = {
    "latency_seconds": "Độ trễ TB (s)",
    "p50": "P50 (s)",
    "p95": "P95 (s)",
    "retrieval_seconds": "Truy xuất (s)",
    "graph_retrieval_seconds": "Truy xuất đồ thị (s)",
    "rerank_seconds": "Rerank (s)",
    "llm_seconds": "LLM (s)",
    "prompt_tokens": "Token đầu vào",
    "completion_tokens": "Token đầu ra",
    "total_tokens": "Tổng token",
    "cost_usd": "USD ước tính / câu",
}


def summarize(stats, rows):
    result = dict(stats)
    valid = [r for r in rows if r.get("status", "ok") in ("ok", "success")]
    result["unanswerable_only"] = bool(valid) and all(r["category"] == "unanswerable" for r in valid)
    times = [r["latency_seconds"] for r in valid if r.get("latency_seconds") is not None]
    if times:
        result["p50"], result["p95"] = np.percentile(times, [50, 95])
    for key in (*COST, "context_precision"):
        if result.get(key) is not None:
            continue
        values = [r.get(key, (r.get("timing_breakdown") or {}).get(key)) for r in valid]
        values = [v for v in values if isinstance(v, (int, float)) and np.isfinite(v)]
        if values:
            result[key] = mean(values)
    if result.get("context_precision") is not None:
        result["noise_ratio"] = 1 - result["context_precision"]
    return result


def missing_label(method, key, scores):
    if ((method in ("rag_rerank", "rag_no_rerank") and key == "graph_retrieval_seconds")
            or (method == "rag_no_rerank" and key == "rerank_seconds")
            or (method == "lightrag" and key == "rerank_seconds" and scores.get("rerank_enabled") is False)):
        return "Không áp dụng"
    if method == "lightrag" and key == "retrieval_seconds" and scores.get("graph_retrieval_seconds") is not None:
        return "Gộp trong truy xuất đồ thị"
    if scores.get("unanswerable_only") and key in ("evidence_coverage", "source_hit", "evidence_recall"):
        return "Không áp dụng"
    return "—"


def comparison(stats, metrics):
    baseline = stats.get("rag_rerank", {})
    rows = []
    for key, label in metrics.items():
        row = [label]
        for method, scores in stats.items():
            value = scores.get(key)
            ref = baseline.get(key)
            if value is None:
                row.append(missing_label(method, key, scores))
                continue
            pct = key in QUALITY or key in RETRIEVAL
            fmt = ".1%" if pct else ".6f" if key == "cost_usd" else ",.1f" if key.endswith("tokens") else ".3f"
            cell = format(value, fmt)
            if method != "rag_rerank" and ref is not None:
                if pct:
                    cell += f"  ({(value-ref)*100:+.1f} đpt)"
                elif ref:
                    cell += f"  ({value/ref-1:+.1%})"
            row.append(cell)
        rows.append(row)
    render_booktabs_table(
        ["Chỉ số"] + [f"{METHODS.get(m,m)} · {s.get('count', '—')} câu" for m,s in stats.items()],
        rows,
    )


def chart(groups, key, label):
    pct = key in QUALITY or key in RETRIEVAL
    points = [
        {"Nhóm": LEVELS.get(cat, cat), "Phương pháp": METHODS.get(m, m), "Giá trị": s[key]}
        for cat, systems in groups.items() for m, s in systems.items()
        if s.get(key) is not None
    ]
    st.markdown(f"**{label}**")
    if not points:
        st.caption("Chưa có số liệu theo nhóm câu hỏi.")
        return
    axis = alt.Axis(format=".0%" if pct else "~s")
    methods = list(dict.fromkeys(p["Phương pháp"] for p in points))
    colors = ["#8494aa", "#2167a5", "#c23c62", "#248778", "#9364af"]
    series = alt.Chart(pd.DataFrame(points)).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Nhóm:N", sort=None, title=None, axis=alt.Axis(labelAngle=-25)),
        xOffset=alt.XOffset("Phương pháp:N", sort=methods),
        y=alt.Y("Giá trị:Q", title=None, axis=axis, scale=alt.Scale(domain=[0, 1]) if pct else alt.Scale(zero=True)),
        color=alt.Color("Phương pháp:N", title=None, legend=alt.Legend(orient="bottom", columns=2),
                        scale=alt.Scale(domain=methods, range=colors[:len(methods)])),
        tooltip=["Nhóm:N", "Phương pháp:N", alt.Tooltip("Giá trị:Q", format=".2%" if pct else ",.5~f")],
    ).properties(height=190)
    st.altair_chart(series, width="stretch", theme=None)


def chart_grid(groups, metrics):
    available = [(key, label) for key, label in metrics.items()
                 if any(s.get(key) is not None for g in groups.values() for s in g.values())]
    for i in range(0, len(available), 2):
        for col, (key, label) in zip(st.columns(2), available[i:i+2]):
            with col, st.container(border=True):
                chart(groups, key, label)


def graph_tables(report):
    graphs = report.get("graph_metrics") or {}
    if graphs:
        name = st.selectbox("Đồ thị trong báo cáo", list(graphs), index=list(graphs).index("lightrag") if "lightrag" in graphs else 0)
        graph = graphs[name]
        version = report.get("eval_info", {}).get("versions", {}).get(name, {})
        tokens = graph.get("corpus_tokens") or version.get("corpus_tokens")
        for col, (key, label) in zip(st.columns(4), [
            ("num_nodes", "Số đỉnh"), ("num_edges", "Số cạnh"),
            ("avg_degree", "Bậc trung bình"), ("avg_clustering", "Hệ số phân cụm"),
        ]):
            value = graph.get(key)
            col.metric(label, f"{value:,}" if value is not None else "—")
            if key.startswith("num"):
                density = f"{value * 10000 / tokens:,.1f}" if value is not None and tokens and tokens > 0 else "—"
                col.caption(f"{density} / 10.000 token nguồn")
            else:
                ref = "2,10–2,58" if key == "avg_degree" else "0,139–0,212"
                col.caption(f"LightRAG · slide 27 · {ref}")
        if not tokens:
            st.caption("Chưa có số token văn bản nguồn để chuẩn hóa mật độ.")
        render_booktabs_table(
            ["Đồ thị", "Đỉnh", "Cạnh", "Bậc trung bình", "Hệ số phân cụm"],
            [[name, *[str(g.get(k, "—")) for k in ("num_nodes", "num_edges", "avg_degree", "avg_clustering")]]
             for name, g in graphs.items()],
        )
        total = graph.get("num_nodes")
        isolated = graph.get("isolated_nodes")
        giant = graph.get("largest_component_nodes")
        if total and total > 1 and isolated is not None and giant is not None and giant > 1:
            st.markdown("#### Mức độ liên thông")
            for col, label, size in zip(st.columns(3),
                    ["Thành phần lớn nhất", "Đỉnh cô lập", "Các nhóm nhỏ còn lại"],
                    [giant, isolated, total - giant - isolated]):
                col.metric(label, f"{size/total:.2%}", border=True)
                col.caption(f"{size:,} đỉnh")
        st.caption("Bậc và hệ số phân cụm mô tả cấu trúc. Muốn đánh giá truy xuất, xem Evidence Recall và Context Relevance trên cùng bộ câu hỏi.")
    else:
        st.info("Báo cáo chưa có số liệu đồ thị.")


def indexing_table(report):
    st.markdown("#### Chi phí dựng chỉ mục")
    rows = []
    for name, scores in report["overall_comparison"].items():
        cost = scores.get("indexing_cost") or {}
        if not isinstance(cost, dict):
            continue
        values = [cost.get("build_seconds", cost.get("latency_seconds")),
                  cost.get("prompt_tokens", cost.get("input_tokens")),
                  cost.get("completion_tokens", cost.get("output_tokens")),
                  cost.get("total_tokens"), cost.get("cost_usd")]
        rows.append([METHODS.get(name, name), *[f"{v:,}" if v is not None else "—" for v in values]])
    render_booktabs_table(["Phương pháp", "Thời gian (s)", "Token LLM vào", "Token LLM ra", "Tổng token LLM", "USD ước tính"], rows)
    if (report["overall_comparison"].get("rag_rerank", {}).get("indexing_cost") or {}).get("embedding_provider") == "local":
        st.caption("RAG dựng FAISS bằng MiniLM trên máy, không gọi LLM. Bảng chỉ tính chi phí API, chưa tính điện và phần cứng.")


def errors(rows):
    pairs = paired_answers(rows)
    if not pairs:
        st.info("Chưa có câu nào được chấm Accuracy cho cả RAG + rerank và LightRAG trong nhóm này.")
        return
    options = {
        "Chênh lệch lớn nhất": None,
        "LightRAG đúng, RAG sai": (0, 1),
        "RAG đúng, LightRAG sai": (1, 0),
        "Tất cả câu đã chấm": None,
    }
    choice = st.radio("Lọc kết quả", list(options), horizontal=True)
    target = options[choice]
    matches = [(a,b) for a,b in pairs if target is None or (a["accuracy"], b["accuracy"]) == target]
    if choice == "Chênh lệch lớn nhất":
        matches.sort(key=lambda p: -abs(p[1]["accuracy"] - p[0]["accuracy"]))
    st.caption(f"{len(matches)}/{len(pairs)} cặp · Đúng = 1, sai = 0. Cặp có điểm một phần vẫn được tính khi xếp theo chênh lệch.")
    if not matches:
        return
    st.dataframe([{"ID": a["id"], "Câu hỏi": a["question"], "RAG + rerank": a["accuracy"],
                   "LightRAG": b["accuracy"]} for a,b in matches], hide_index=True, width="stretch")
    idx = st.selectbox("Xem bằng chứng và câu trả lời", range(len(matches)),
                       format_func=lambda i: f"{matches[i][0]['id']} · {matches[i][0]['question']}")
    pair = matches[idx]
    st.markdown("**Đáp án chuẩn**")
    st.write(pair[0].get("ground_truth") or "—")
    for col, row in zip(st.columns(2), pair):
        with col:
            st.markdown(f"#### {METHODS[row['system']]} · {row['accuracy']:.2f}")
            st.write(row.get("answer") or "—")
            if row.get("gen_reason"):
                st.caption(row["gen_reason"])
            with st.expander("Ngữ cảnh và đồ thị con"):
                if row.get("subgraph"):
                    st.write(row["subgraph"])
                labels = row.get("context_labels") or []
                for i, context in enumerate(row.get("contexts") or []):
                    if i < len(labels):
                        verdict = "Hữu ích" if labels[i] else "Không hữu ích"
                        st.caption(f"Đoạn {i + 1} · {verdict}")
                    st.write(context)
                if not row.get("contexts") and not row.get("subgraph"):
                    st.caption("Báo cáo chưa lưu bằng chứng truy xuất.")


def quality_panel(stats, groups):
    st.markdown("#### LightRAG so với RAG + rerank")
    light, base = stats.get("lightrag", {}), stats.get("rag_rerank", {})
    metrics = {
        "evidence_recall": "Evidence Recall", "context_relevance": "Context Relevance",
        "accuracy": "Accuracy", "faithfulness": "Faithfulness",
        "evidence_coverage": "Evidence Coverage", "rouge_l": "ROUGE-L",
    }
    for i, (key, label) in enumerate(metrics.items()):
        if i % 3 == 0:
            cols = st.columns(3)
        value, ref = light.get(key), base.get(key)
        delta = f"{(value-ref)*100:+.1f} đpt" if value is not None and ref is not None else None
        cols[i % 3].metric(label, f"{value:.1%}" if value is not None else "—", delta, border=True)
    st.caption("Chênh lệch tính bằng điểm phần trăm. Accuracy trong báo cáo của nhóm do LLM chấm.")
    with st.expander("Cách tính và mốc tham chiếu của bài báo"):
        st.latex(r"AC=0.75\,FC+0.25\,SS,\qquad FC=\frac{2TP}{2TP+FP+FN}")
        st.write("Slide 19 kết hợp độ đúng sự kiện (FC) và độ tương đồng ngữ nghĩa (SS). "
                 "Slide 26 ghi nhận LightRAG trên Novel L2–L3 có Recall 85,52–87,59% "
                 "nhưng Context Relevance chỉ 33,08–38,48%. Các mốc này thuộc bộ Novel.")
        st.write("Evidence Recall dùng đối chiếu từ vựng khi thiếu điểm LLM. Noise Ratio = 1 − Context Precision khi có tỷ lệ đoạn hữu ích.")
    for key in ("context_precision", "noise_ratio"):
        metrics[key] = RETRIEVAL[key]
    chart_grid(groups, metrics)
    comparison(stats, {**QUALITY, **RETRIEVAL})
    for method, values in stats.items():
        if values.get("contexts_count"):
            st.caption(f"{METHODS.get(method, method)} · {values['useful_contexts']}/{values['contexts_count']} đoạn hữu ích.")
    if any(s.get("contexts_count") for s in stats.values()):
        st.caption("Context Precision là trung bình tỷ lệ đoạn hữu ích của từng câu. Noise Ratio là phần còn lại. Xem nhãn từng đoạn trong Phân tích lỗi & Live.")


def live_panel():
    if "trace_path" not in st.session_state:
        st.info("Chưa có số đo Live trong phiên này. Chạy một câu ở trang Hỏi đáp để xem thời gian và token.")
        return
    st.markdown("#### Số đo Live trong phiên")
    pending = st.session_state.trace_write
    measurements = st.session_state.live_measurements
    if pending.done() and pending.exception():
        st.warning("Không ghi được số đo của lượt vừa chạy.")
    elif pending.done():
        with st.session_state.trace_path.open(encoding="utf-8") as f:
            measurements = [json.loads(line) for line in f]
    st.dataframe(measurements[::-1], hide_index=True, width="stretch")


@st.fragment
def render_dashboard(root: Path, graph_path: Path, is_sample_graph: bool):
    st.markdown("## Khi nào GraphRAG đáng dùng hơn RAG?")
    folder = root / "artifacts" / "evaluation"
    files = sorted(p.name for p in folder.glob("eval_report*.json"))
    names = {"eval_report.json":"80 câu · Hệ thống gốc",
             "paired_gemini-3.5-flash-lite/eval_report_paired.json":"80 câu · Đối chứng 600 ký tự",
             "paired_gemini-3.5-flash-lite/strict/eval_report_paired.json":"80 câu · Đối chứng 600 ký tự · Chấm lại",
             "holdout/eval_report.json":"30 câu mới · Hai pipeline đầy đủ"}
    files += [key for key in names if key not in files and (folder/key).is_file()]
    filename = st.selectbox("Đợt đánh giá", files, format_func=lambda f:names.get(f,f)) if len(files)>1 else next(iter(files),"eval_report.json")
    report, sample = discover_eval_report(root, filename)
    info = report.get("eval_info", {})
    if sample:
        st.warning("Benchmark minh họa · Các số liệu mẫu không phải kết quả thực nghiệm trên bộ Nhà Nguyễn.")
    else:
        st.caption(f"{filename} · {info.get('timestamp_utc', '—')} · {info.get('evaluated_questions', '—')} câu trong bộ đề")
        if info.get("context_judge_model"):
            st.caption(f"Model chấm từng đoạn truy xuất · {info['context_judge_model']}")
        if info.get("use_llm_judge") is False:
            st.caption("Chấm theo từ vựng. Chưa có điểm LLM Judge trong báo cáo này.")
        versions = info.get("versions", {})
        models = info.get("answer_models", {})
        with st.expander("Cấu hình từng phương pháp"):
            for method, counts in models.items():
                if counts:
                    details = ", ".join(f"{model} ({n} câu)" for model, n in counts.items())
                    st.write(f"{METHODS.get(method, method)} dùng {details}.")
            st.dataframe([{"Phương pháp": METHODS.get(m, m), **versions.get(m, {})}
                          for m in report["overall_comparison"]], hide_index=True)
    tabs = st.tabs(["Q1 & Q2 · Chất lượng", "Q3 · Đồ thị", "Q4 · Chi phí", "Phân tích lỗi & Live", "Khai phá dữ liệu", "Thí nghiệm"],
                   key="research_tab", on_change="rerun")
    if tabs[5].open:
        with tabs[5]:
            st.caption("Phần này dùng bộ dữ liệu chọn bên dưới, độc lập với đợt đánh giá ở đầu trang.")
            experiments(folder)
        return
    if filename.startswith("paired_"):
        st.caption("Chỉ đo khâu sinh từ tối đa 5 đoạn × 600 ký tự. Quan hệ đồ thị ngoài các đoạn này không được đưa vào prompt.")
    if info.get("strict_accuracy"):
        st.caption("Với câu có đáp án, từ chối hoàn toàn nhận 0 điểm Accuracy. Nhãn từ chối do LLM chấm.")
    if tabs[4].open:
        with tabs[4]:
            research_panel(folder / filename, report, sample, LEVELS, METHODS)
        return
    if tabs[1].open:
        with tabs[1]:
            graph_tables(report)
            source = "đồ thị mẫu" if is_sample_graph else graph_path.name
            st.caption(f"Trang chi tiết mở {source} theo cấu hình hiện tại. Đồ thị này có thể khác đồ thị của đợt đánh giá.")
            if st.button("Xem đồ thị chi tiết →"):
                st.session_state["open_graph"] = True
                st.rerun(scope="app")
            with st.expander("Đối chiếu với bài báo · Novel và Medical"):
                render_booktabs_table(
                    ["Phương pháp", "Bậc TB Novel", "Bậc TB Medical", "Phân cụm Novel", "Phân cụm Medical", "Token so với RAG"],
                    [[name, f"{v['avg_degree_novel']:.2f}", f"{v['avg_degree_medical']:.2f}",
                      f"{v['avg_clustering_novel']:.3f}", f"{v['avg_clustering_medical']:.3f}",
                      f"×{v['token_ratio_vs_rag']}"] for name, v in PAPER_GRAPH_BENCHMARK.items()],
                )
        return
    systems = report["overall_comparison"]
    order = [m for m in METHODS if m in systems] + [m for m in systems if m not in METHODS]
    by_cat = report.get("by_category", {})
    cats = sorted(by_cat, key=lambda c: list(LEVELS).index(c) if c in LEVELS else len(LEVELS))
    rows = report.get("per_question") or []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["category"], row["system"]].append(row)
        grouped["all", row["system"]].append(row)

    def summary(cat, mapping):
        return {m: summarize(mapping.get(m, {}), grouped[cat, m]) for m in order}

    with next(tab for tab in tabs if tab.open):
        selected = st.selectbox("Nhóm câu hỏi benchmark", ["all", *cats],
                                format_func=lambda c: "Tất cả nhóm" if c == "all" else LEVELS.get(c, c),
                                key="benchmark_category", filter_mode=None)
        if tabs[3].open:
            errors([r for r in rows if selected == "all" or r["category"] == selected])
            st.divider()
            live_panel()
            return
        st.caption("L1–L4 theo GraphRAG-Bench · Nhóm không có đáp án do nhóm bổ sung · Dấu — biểu thị thiếu dữ liệu.")
        if selected == "unanswerable":
            st.caption("Nhóm không có đáp án không có bằng chứng và nguồn chuẩn để tính Evidence Coverage, Evidence Recall hay Source Hit.")
        stats = summary(selected, systems if selected == "all" else by_cat[selected])
        groups = {c: summary(c, by_cat[c]) for c in cats if selected in ("all", c)}
        if tabs[0].open:
            quality_panel(stats, groups)
        else:
            st.markdown("#### Chi phí mỗi câu hỏi")
            st.caption("Chênh lệch so với RAG + rerank. P50 và P95 tính từ thời gian toàn truy vấn từng câu. Các giai đoạn và token là trung bình.")
            comparison(stats, COST)
            if info.get("baseline_rates_usd_per_million"):
                st.caption("USD là ước tính theo đơn giá tham khảo của dự án, không phải hóa đơn. RAG dùng 0,15 USD / triệu token vào và 0,60 USD / triệu token ra. LightRAG dùng ước tính đã ghi trong batch.")
                st.caption("LightRAG ghi thời gian truy xuất chung bằng độ trễ toàn truy vấn trừ thời gian LLM. Bước này bao gồm cả phần xử lý ngoài LLM.")
            if not any(s.get("prompt_tokens") is not None and s.get("latency_seconds") is not None
                       for g in groups.values() for s in g.values()):
                st.caption("Chưa đủ số đo token đầu vào và độ trễ theo nhóm. Biểu đồ chỉ hiển thị các chỉ số đã có.")
            chart_grid(groups, COST)
            st.caption("Slide 28 · Trên Novel, LightRAG dùng khoảng 115 lần tổng token của Vanilla RAG. Tỷ lệ này không áp dụng mặc định cho dữ liệu tiếng Việt.")
            indexing_table(report)
