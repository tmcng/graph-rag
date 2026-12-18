"""Interactive paired comparisons for the selected report."""
import hashlib
import json

import altair as alt
import pandas as pd
import streamlit as st

from evaluation.mining import analyze, route

COLORS = ["#315d91", "#c52155"]
FEATURES = {"nodes": "Số đỉnh", "edges": "Số cạnh", "degree": "Bậc trung bình",
            "density": "Mật độ", "clustering": "Hệ số phân cụm"}


@st.cache_data(max_entries=5, show_spinner=False)
def cached_analysis(digest, _rows):
    return analyze(_rows)


def source_chart(groups, metric, title):
    rows = []
    for group in groups:
        for system, key in zip(["RAG + rerank", "LightRAG"], ["base", "graph"]):
            score = group[metric + key]
            if score is not None:
                rows.append({"Nguồn": group["group"], "Hệ thống": system, "Điểm": score,
                             "Số câu": group["recall_n" if metric else "n"]})
    if not rows:
        return
    chart = alt.Chart(pd.DataFrame(rows)).mark_line(point=alt.OverlayMarkDef(size=85)).encode(
        x=alt.X("Nguồn:O", title="Số tài liệu nguồn chuẩn", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Điểm:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"), title=None),
        color=alt.Color("Hệ thống:N", scale=alt.Scale(domain=["RAG + rerank", "LightRAG"], range=COLORS),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Hệ thống", "Nguồn", "Số câu", alt.Tooltip("Điểm:Q", format=".1%")])
    st.altair_chart(chart.properties(height=235, title=title), width="stretch")


def research_panel(path, report, sample, levels, methods):
    if sample:
        st.info("Chọn báo cáo thực nghiệm để phân tích theo cặp.")
        return
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        result = cached_analysis(digest, report.get("per_question", []))
    except ValueError as exc:
        st.error(str(exc))
        return
    if not result:
        st.info("Chưa đủ cặp câu hỏi có điểm Accuracy.")
        return
    overall = result["overall"]
    st.markdown("#### Khi bằng chứng nằm ở nhiều tài liệu")
    for col, key, title in zip(st.columns(3), ["losses", "ties", "wins"],
                               ["RAG cao hơn", "Bằng điểm", "LightRAG cao hơn"]):
        col.metric(title, f"{overall[key]} / {overall['n']}", border=True)
    groups = result["sources"]
    if groups:
        for col, metric, title in zip(st.columns(2), ["", "recall_"], ["Accuracy", "Evidence Recall"]):
            with col:
                source_chart(groups, metric, title)
        st.caption(" · ".join(f"{g['group']} nguồn ({g['n']} câu)" for g in groups))
    st.markdown("#### Chênh lệch Accuracy theo cặp")
    records = [{"Nhóm": levels.get(g["group"], "Tất cả"), "Số câu": g["n"],
                "Δ": g["delta"]*100, "Thấp": g["low"]*100, "Cao": g["high"]*100}
               for g in [overall, *result["categories"]] if g["low"] is not None]
    if records:
        data = pd.DataFrame(records)
        base = alt.Chart(data).encode(y=alt.Y("Nhóm:N", sort=None, title=None),
            tooltip=["Nhóm", "Số câu", *[alt.Tooltip(k+":Q", format=".2f") for k in ("Δ", "Thấp", "Cao")]])
        bars = base.mark_rule(strokeWidth=3, color="#8ba2b6").encode(
            x=alt.X("Thấp:Q", title="LightRAG − RAG (điểm phần trăm) · Bootstrap 95%"), x2="Cao:Q")
        dots = base.mark_point(filled=True, size=100).encode(x="Δ:Q",
            color=alt.condition("datum['Δ'] > 0", alt.value(COLORS[1]), alt.value(COLORS[0])))
        zero = alt.Chart(pd.DataFrame({"zero":[0]})).mark_rule(strokeDash=[4,4]).encode(x="zero:Q")
        st.altair_chart((zero + bars + dots).properties(height=42*len(records)), width="stretch")
    details = pd.DataFrame(result["details"])
    with st.expander("Loại câu hỏi và số nguồn"):
        st.dataframe(pd.crosstab(details.category.replace(levels), details.sources), width="stretch")
    if result["correlations"]:
        st.markdown("#### Cấu trúc đồ thị con và kết quả LightRAG")
        a,b = st.columns(2)
        feature = a.selectbox("Đặc trưng", list(FEATURES), format_func=FEATURES.get, index=2)
        target = b.radio("Chỉ số", ["recall", "accuracy"], format_func=lambda x: "Evidence Recall" if x=="recall" else "Accuracy",
                         horizontal=True)
        subset = details[(details.sources > 0) & (details.category != "unanswerable")].dropna(subset=[feature,target]).copy()
        subset["Nhóm"] = subset.category.replace(levels)
        for item in result["correlations"]:
            if item["feature"] == feature and item["target"] == target:
                st.write(f"Spearman ρ = {item['rho']:+.3f} · {item['n']} câu")
        chart = alt.Chart(subset).mark_circle(size=90, opacity=.72).encode(
            x=alt.X(feature+":Q", title=FEATURES[feature], scale=alt.Scale(zero=False)),
            y=alt.Y(target+":Q", title="Evidence Recall" if target=="recall" else "Accuracy",
                    axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0,1])),
            color=alt.Color("Nhóm:N", legend=alt.Legend(orient="bottom", columns=2)),
            tooltip=["id","Nhóm",feature,target])
        st.altair_chart(chart.properties(height=275), width="stretch")
    summary = path.parent / "mining_summary.json"
    if summary.exists():
        saved = json.loads(summary.read_text(encoding="utf-8"))
        if saved["report_sha256"] == digest and saved["aliases"]["changes"]:
            with st.expander("Mô phỏng hợp nhất tên nhân vật · Đồ thị Nhà Nguyễn"):
                aliases = saved["aliases"]
                st.dataframe(pd.DataFrame(aliases["changes"]).rename(columns={
                    "alias": "Tên khác", "name": "Nhân vật", "alias_degree": "Bậc tên khác",
                    "degree": "Bậc ban đầu", "merged_degree": "Bậc sau gộp"}), hide_index=True, width="stretch")
                st.write("Đỉnh cô lập", aliases["before"]["isolates"], "→", aliases["after"]["isolates"])
    control = path.parent / "retrieval_control.json"
    if control.exists():
        data = json.loads(control.read_text(encoding="utf-8"))
        if data["report_sha256"] == digest:
            st.markdown("#### Đối chứng truy xuất · 5 đoạn × tối đa 600 ký tự")
            st.dataframe([{"Phương pháp": methods[r["method"]], "Số câu": r["n"],
                           "Recall tiêu đề": f"{r['source_recall']:.1%}",
                           "Recall từ vựng": f"{r['lexical_recall']:.1%}",
                           "Ký tự TB": round(r["characters"])} for r in data["summary"]],
                         hide_index=True, width="stretch")
    st.markdown("#### Mô phỏng lựa chọn hệ thống theo câu hỏi")
    st.dataframe([{"Phương pháp": methods.get(s["method"], "Tự chọn theo từ khóa"),
                   "Lượt LightRAG": s["graph_queries"], "Accuracy": f"{s['accuracy']:.1%}",
                   "Token TB": round(s["tokens"]) if s["tokens"] is not None else None}
                  for s in result["strategies"]], hide_index=True, width="stretch")
    query = st.text_input("Thử phân tuyến ngoại tuyến", placeholder="Vì sao cuộc nổi dậy của Lê Văn Khôi xảy ra?")
    if query.strip():
        st.write("Phương pháp được chọn", methods[route(query)])
    st.download_button("Tải dữ liệu từng câu (CSV)", details.to_csv(index=False).encode("utf-8-sig"),
                       file_name=path.stem+"_mining.csv", mime="text/csv", on_click="ignore")
