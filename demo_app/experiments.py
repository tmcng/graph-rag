"""Read-only diagnostics across the two frozen benchmark splits."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from evaluation.router import digest

LABEL = {"rag_rerank":"RAG + rerank", "lightrag":"LightRAG",
         "keyword":"Từ khóa", "ridge":"TF-IDF + Ridge"}


def clustering_panel(folder):
    path = folder/"clustering.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    with st.expander("Tiền xử lý và phân cụm 74 bài viết"):
        articles = pd.DataFrame(data["articles"])
        best = data["runs"][data["selected"]]
        st.write(f'**{len(articles)} bài** · {articles.tokens.sum():,} đơn vị văn bản · '
                 f'{data["before"]:,} đặc trưng ban đầu → **{data["after"]:,} đặc trưng TF-IDF**')
        st.caption(f'Chuẩn hóa NFC, chữ thường và khoảng trắng, giữ dấu và số. '
                   f'Bỏ {data["rare"]:,} đặc trưng chỉ xuất hiện trong một bài và {data["common"]} '
                   'đặc trưng có mặt trong hơn 85% số bài. Corpus và chỉ mục gốc được giữ nguyên.')
        st.write(f'**{best["method"]} · {best["k"]} cụm** · Silhouette {best["silhouette"]:.4f} · '
                 f'Davies–Bouldin {best["db"]:.3f} · ARI trung bình {best["ari"]:.3f}')
        st.caption("Chọn Silhouette lớn nhất khi phân cụm đủ 74 bài và mỗi cụm có ít nhất 3 bài. "
                   "Điểm DBSCAN bỏ qua nhiễu. ARI đo độ ổn định trên 20 mẫu con, giữ cố định đặc trưng.")
        articles["Cụm"] = articles.cluster + 1
        chart = alt.Chart(articles).mark_circle(size=115,opacity=.8).encode(
            x=alt.X("pc1:Q", title="PC1"), y=alt.Y("pc2:Q",title="PC2"),
            color=alt.Color("Cụm:N",scale=alt.Scale(scheme="tableau10")),
            tooltip=["title:N","Cụm:N","tokens:Q"]).interactive()
        st.altair_chart(chart.properties(height=320),width="stretch",theme=None)
        st.caption(f'Hai trục PCA giữ {sum(data["variance"]):.2%} phương sai. Các thuật toán dùng toàn bộ đặc trưng.')
        st.dataframe([{"Cụm":c["cluster"]+1,"Số bài":c["size"],"Bài gần tâm":c["example"],
                       "Cụm từ nổi bật":", ".join(c["terms"][:5])} for c in data["clusters"]],
                     hide_index=True,width="stretch")
        st.dataframe([{"Thuật toán":r["method"],"k hoặc ε":round(r["param"],4),"Số cụm":r["k"],
                       "Nhiễu":r["noise"],"Cụm nhỏ nhất":r["smallest"],"Silhouette":r["silhouette"],
                       "Davies–Bouldin":r["db"],"Inertia":r["inertia"]} for r in data["runs"]],
                     width="stretch",hide_index=True,height=250)
        for part, title in (("original","Bộ gốc"),("holdout","Bộ mới")):
            result = data["source_check"][part]
            if result:
                st.write(f'{title} · {result["n"]} câu nhiều nguồn · tỷ lệ cặp nguồn cùng cụm '
                         f'**{result["same"]:.1%}** so với {result["random"]:.1%} khi hoán vị nhãn.')
        st.caption("Đây là kiểm tra tính liên quan của nguồn chuẩn. Chưa đo tác động của phân cụm lên Accuracy.")
        st.download_button("Tải bảng 74 bài",articles.to_csv(index=False).encode("utf-8-sig"),
                           "article_audit.csv","text/csv",on_click="ignore")


def context_panel(data):
    audit = data["audit"]
    st.markdown("#### Độ dài ngữ cảnh có làm điểm tăng giả tạo?")
    st.caption(f'{audit["lead"]}/{audit["evidence"]} bằng chứng bắt đầu ngay đầu bài. '
               f'{audit["missing"]} đoạn không khớp nguyên văn sau chuẩn hóa. '
               'Loại câu không có đáp án khỏi phép đo truy xuất.')
    left,right = st.columns(2)
    method = left.radio("Nguồn đoạn văn", ["lightrag","rag_rerank"], format_func=LABEL.get,
                        horizontal=True, key="study_engine")
    metric = right.radio("Phép đo",["phrase","lexical"],horizontal=True,
                        format_func=lambda m:"Cụm 5 từ" if m=="phrase" else "Khớp từ ≥ 65%")
    curves = [r for r in data["curves"] if r["method"]==method]
    points = []
    for row in curves:
        if not row["width"]:
            continue
        for negative in (False,True):
            value = row[("placebo_" if negative else "")+metric]
            policy = "Đầu đoạn" if row["policy"]=="prefix" else "Cửa sổ theo câu hỏi"
            points.append({"Giới hạn":row["width"],"Cách chọn":policy,"Tỷ lệ":value,
                           "Ký tự TB":round(row["chars"]),"Bằng chứng":"Câu khác cùng nhóm" if negative else "Đúng câu"})
    chart = alt.Chart(pd.DataFrame(points)).mark_line(point=True,strokeWidth=2.8).encode(
        x=alt.X("Giới hạn:O",axis=alt.Axis(labelAngle=0), title="Ký tự tối đa mỗi đoạn · 5 đoạn đầu"),
        y=alt.Y("Tỷ lệ:Q",scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format=".0%")),
        color=alt.Color("Cách chọn:N",scale=alt.Scale(range=["#13796c","#c34e27"]),
                        legend=alt.Legend(orient="bottom")),
        strokeDash=alt.StrokeDash("Bằng chứng:N",sort=["Đúng câu","Câu khác cùng nhóm"],
                                  legend=alt.Legend(orient="bottom")),
        tooltip=["Giới hạn","Cách chọn","Bằng chứng","Ký tự TB",alt.Tooltip("Tỷ lệ:Q",format=".2%")])
    st.altair_chart(chart.properties(height=292),width="stretch",theme=None)
    full = next(r for r in curves if r["policy"]=="full")
    st.write(f'Giữ trọn 5 đoạn đầu · {full["n"]} câu · đúng câu **{full[metric]:.1%}** · '
             f'ghép với bằng chứng câu khác **{full["placebo_"+metric]:.1%}**.')
    if "stages" in data:
        labels = {"no_source":"Vắng bài nguồn", "other_passage":"Có bài, thiếu trích đoạn trọn vẹn",
                  "after_top5":"Nằm sau đoạn 5", "clipped":"Bị cắt ở 600 ký tự",
                  "retained":"Còn nguyên", "unmapped":"Không định vị được"}
        with st.expander("Bằng chứng biến mất ở bước nào?"):
            st.caption("Đếm theo trích dẫn nguyên văn sau chuẩn hóa. Ý trả lời vẫn có thể nằm trong một phần trích dẫn hoặc ở nguồn khác.")
            st.dataframe([{"Vị trí":label, **{v:data["stages"][method][part].get(k,0)
                          for k,v in labels.items()}} for part,label in
                          [("lead","Đầu bài"),("body","Trong bài"),("all","Tất cả")]],
                          width="stretch",hide_index=True)
    test = next(t for t in data["tests"] if t["method"]==method)
    st.caption(f'Ở 600 ký tự, thay phần đầu bằng cửa sổ theo câu hỏi làm độ phủ cụm 5 từ thay đổi '
               f'{100*test["delta"]:+.2f} điểm phần trăm. Khoảng 95% [{100*test["low"]:+.2f}, '
               f'{100*test["high"]:+.2f}], p sau hiệu chỉnh Holm = {test["p_holm"]:.4f}. '
               'Đây là mức trùng văn bản. Đúng về ngữ nghĩa vẫn có thể dùng từ khác.')


def network_panel(folder,split,data):
    st.markdown("#### Thêm hai bài nào khi còn thiếu nguồn?")
    s = data["summary"]
    st.caption(f'{s["articles"]} bài · {s["incidences"]:,} liên kết bài–thực thể · '
               f'{s["shared"]:,} thực thể xuất hiện ở nhiều bài. '
               'So sánh hai cách đề xuất cùng ngân sách. Mỗi câu có trọng số ngang nhau.')
    st.dataframe([{"Đầu vào":LABEL[r["method"]],"Recall ban đầu":f'{r["initial"]:.1%}',
                   "Thêm bài nhiều thực thể":f'{r["popular"]:.1%}',"Thêm bài liên quan":f'{r["linked"]:.1%}',
                   "Chênh lệch (đpt)":round(100*r["delta"],2),"p Holm":round(r["p_holm"],4)}
                  for r in data["tests"] if r["split"]==split],hide_index=True,width="stretch")
    table = pd.read_csv(folder/"source_network.csv",keep_default_na=False)
    table = table[table["split"]==split].copy()
    table["Chênh lệch"] = table.linked-table.popular
    choices = table.sort_values(["Chênh lệch","id"],ascending=[False,True]).reset_index(drop=True)
    with st.expander("Thực thể nào nối các bài?"):
        i = st.selectbox("Xem đường nối theo câu",choices.index.tolist(),
                         format_func=lambda j:choices.loc[j,"id"]+" · "+LABEL[choices.loc[j,"method"]],
                         key="source_case_"+split)
        case = choices.loc[i]
        st.write("**Nguồn đầu vào**",case.seeds)
        for reason in case.reasons.split(" | "):
            st.write("→",reason)
        st.caption("Điểm là tổng độ tương đồng cosine có giảm trọng số theo thứ hạng. Mỗi bài hiển thị tối đa 4 thực thể đóng góp nhiều nhất.")
        st.write("**Nguồn chuẩn tìm lại**",case.recovered or "Không có")
    st.caption("Mỗi hàng bắt đầu từ các tiêu đề khác nhau trong 5 đoạn đầu. Mở rộng chỉ ở mức đề xuất bài. Chưa sinh lại câu trả lời.")
    st.dataframe(table.sort_values("Chênh lệch",ascending=False)[
        ["id","method","seeds","missing","extra","control","recovered"]].rename(columns={
        "method":"Hệ thống","seeds":"Bài ban đầu","missing":"Nguồn thiếu","extra":"Theo mạng",
        "control":"Theo số thực thể","recovered":"Tìm lại nhờ mạng"}),hide_index=True,width="stretch",height=280)


def recommendation_panel(folder, split, graph_hash):
    path = folder/"source_rules.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["graph"] != graph_hash or split not in data["splits"]:
        st.warning("Cần chạy lại python -m evaluation.study để đồng bộ luật với đồ thị.")
        return
    with st.expander("Gợi ý tài liệu và luật kết hợp · Apriori"):
        st.caption(f'{data["transactions"]:,} giao dịch, mỗi giao dịch gồm các bài cùng nhắc tới một thực thể. '
                   f'{data["pairs"]} cặp có ít nhất {data["min_count"]} thực thể chung. '
                   f'{len(data["rules"])} luật có confidence ≥ {data["min_confidence"]:.0%} và lift > 1.')
        runs = data["splits"][split]
        names = {"degree":"Nhiều thực thể", "content":"Theo nội dung", "hybrid":"Luật, bổ sung bằng nội dung"}
        st.write("**Hai gợi ý cho mỗi câu còn thiếu nguồn chuẩn**")
        st.dataframe([{"Đầu vào":LABEL[method],"Câu":run["n"],"Gợi ý":names[key],
                       "Precision@2":f'{v["precision"]:.1%}',"Recall@2":f'{v["recall"]:.1%}',
                       "Hit Rate@2":f'{v["hit"]:.1%}',"NDCG@2":round(v["ndcg"],3)}
                      for method,run in runs.items() for key,v in run["scores"].items() if v],
                     hide_index=True,width="stretch")
        st.caption("Recall@2 chỉ tính trên nguồn còn thiếu. NDCG@2 ưu tiên nguồn đúng ở vị trí đầu. "
                   "Bảng phía trên tính Recall sau khi gộp cả nguồn ban đầu.")
        cases = {c["id"]+" · "+LABEL[m]: c for m,run in runs.items() for c in run["cases"]}
        if not cases:
            return
        choice = st.selectbox("Đối chiếu gợi ý theo câu",list(cases),key="rules_case_"+split)
        case = cases[choice]
        for label, key in [("Bài ban đầu","seeds"),("Nguồn còn thiếu","missing"),
                           ("Theo nội dung","content"),("Ưu tiên luật","hybrid")]:
            st.write(f"**{label}**", " · ".join(case[key]) or "Không có")
        used = [r for r in data["rules"] if r["source"] in case["reasons"].get(r["target"],[])]
        if used:
            st.dataframe([{"Tiền đề":r["source"],"Kết luận":r["target"],
                           "Số lần":r["count"],"Support":f'{r["support"]:.3%}',
                           "Confidence":f'{r["confidence"]:.2%}',"Lift":round(r["lift"],2)}
                          for r in used],hide_index=True,width="stretch")
        else:
            st.caption("Không có luật phù hợp. Dùng gợi ý theo nội dung.")
        st.download_button("Tải toàn bộ luật (CSV)",pd.DataFrame(data["rules"]).to_csv(index=False).encode("utf-8-sig"),
                           "source_rules.csv","text/csv",on_click="ignore")


def policy_panel(data,split):
    st.markdown("#### Chọn phương pháp theo ngân sách token")
    if split=="original":
        st.caption("Ridge dự đoán ngoài mẫu qua 5 phần. Quy tắc từ khóa đã được thiết kế trên bộ này. Các model sinh khác nhau.")
    else:
        st.caption("Cả hai bộ dự đoán được cố định trước khi gọi API. Điểm và token được lấy từ kết quả của nhánh đã chọn.")
    cap = st.slider("Ngân sách token trung bình mỗi câu",0,
                    1000*(int(max(r["tokens"] for r in data["methods"])/1000)+1),step=100,value=5000)
    eligible = [r for r in data["methods"] if r["tokens"]<=cap]
    if eligible:
        best = max(eligible,key=lambda r:(r["accuracy"],-r["tokens"]))
        st.write(f'Điểm cao nhất trong ngân sách trên mẫu này · **{LABEL[best["method"]]}** '
                 f'({best["accuracy"]:.1%}, {best["tokens"]:,.0f} token/câu)')
    else:
        st.info("Chưa có phương án trong ngân sách.")
    st.dataframe([{"Phương án":LABEL[r["method"]],"Accuracy":f'{r["accuracy"]:.2%}',
                   "Token TB":round(r["tokens"]),"Lượt đồ thị":r["graph_queries"],
                   "Δ so RAG (đpt)":round(100*r["versus_rag"]["delta"],2),
                   "Khoảng 95% (đpt)":f'[{100*r["versus_rag"]["low"]:+.2f}, {100*r["versus_rag"]["high"]:+.2f}]'}
                  for r in data["methods"]],hide_index=True,width="stretch")
    st.caption(f'Trần nếu biết trước điểm của cả hai bên là {data["oracle"]:.1%}. '
               'Chọn cấu hình sau khi xem kết quả chỉ có giá trị mô tả. Chi phí dựng chỉ mục chưa tính vào token.')
    with st.expander("Dự đoán và kết quả từng câu"):
        st.dataframe(pd.DataFrame(data["rows"])[["id","question","keyword","ridge","predicted_gain","actual_gain"]]
                     .rename(columns={"question":"Câu hỏi","keyword":"Từ khóa","ridge":"Ridge",
                                      "predicted_gain":"Δ dự đoán","actual_gain":"Δ quan sát"}),hide_index=True)


def human_panel(folder, split, report_hash):
    directory = folder/"human"
    if not (directory/"summary.json").exists() or not (directory/"scores.csv").exists():
        return
    review = json.loads((directory/"summary.json").read_text(encoding="utf-8"))[split]
    if review["report"] != report_hash:
        st.warning("Phiếu đã chấm thuộc một phiên bản báo cáo khác.")
        return
    st.markdown("#### Chấm mù · Một người chấm")
    agree = review["agreement"]
    st.caption(f'{review["n"]} câu ghép cặp · Đúng một phần tính là đúng. '
               'Điểm Gemini lớn hơn 0 được quy thành đúng. Bảng này dùng thang nhị phân.')
    rows = []
    for method, stats in review["systems"].items():
        rows.append({"Hệ thống":LABEL[method], "Người chấm đúng":f'{stats["human"]}/{stats["n"]}',
                     "Tỷ lệ đúng":f'{stats["human"]/stats["n"]:.1%}',
                     "Gemini chấm đúng":f'{stats["machine"]}/{stats["n"]}',
                     "Đồng thuận":f'{stats["same"]/stats["n"]:.1%}'})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.write(f'Người và Gemini trùng {agree["same"]}/{agree["n"]} lượt · '
             f'Kappa = {agree["kappa"]:.3f} · McNemar giữa hai hệ thống theo điểm người, p = {review["p_exact"]:.3f}.')
    with st.expander("Các lượt người và máy chấm khác nhau"):
        scores = pd.read_csv(directory/"scores.csv")
        diff = scores[(scores.split==split) & (scores.disagreement==1)]
        st.dataframe(diff[["id","system","human","accuracy"]].rename(columns={
            "system":"Hệ thống","human":"Người (0/1)","accuracy":"Điểm Gemini gốc"}),hide_index=True)
        st.download_button("Tải 100 lượt chấm đã giải mã", (directory/"scores.csv").read_bytes(),
                           "human_scores.csv","text/csv",on_click="ignore")


def experiments(folder):
    files = ["context_study.json","policy_study.json","source_network.json","source_network.csv"]
    if not all((folder/name).is_file() for name in files):
        st.info("Chạy python -m evaluation.study để tạo các bảng thí nghiệm.")
        return
    context,policy,network = [json.loads((folder/name).read_text(encoding="utf-8")) for name in files[:3]]
    options = [s for s in ("original","holdout") if s in policy and s in context["splits"]]
    split = st.radio("Bộ dữ liệu thí nghiệm",options,horizontal=True,key="study_split",
                     format_func=lambda s:"80 câu gốc" if s=="original" else "30 câu mới")
    report = folder/("eval_report.json" if split=="original" else "holdout/eval_report.json")
    if not report.exists() or digest(report)!=policy[split]["report"]:
        st.warning("Báo cáo đã thay đổi. Chạy lại python -m evaluation.study trước khi so sánh.")
        return
    clustering_panel(folder)
    human_panel(folder,split,policy[split]["report"])
    context_panel(context["splits"][split])
    st.divider()
    network_panel(folder,split,network)
    recommendation_panel(folder,split,network["graph"])
    st.divider()
    policy_panel(policy[split],split)
    for col,name in zip(st.columns(4),["context_study","evidence_trace","source_network","policy_predictions"]):
        path = folder/(name+".csv")
        if path.is_file():
            col.download_button("CSV · "+name,path.read_bytes(),path.name,"text/csv",on_click="ignore")
