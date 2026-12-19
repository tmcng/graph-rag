"""Reproduce benchmark diagnostics and the short report. No API calls."""
import csv
import random

from evaluation.mining import paired_answers
from evaluation import context_study, policy_study, source_network, source_rules
from evaluation.router import OUT, WORK, read

LABEL = {"rag_rerank":"RAG + rerank","lightrag":"LightRAG","keyword":"Từ khóa","ridge":"TF-IDF + Ridge"}


def delta(row):
    return f'{row["delta"]*100:+.2f} [{row["low"]*100:+.2f}, {row["high"]*100:+.2f}]'


def render():
    context = read(OUT/"context_study.json")["splits"]
    policy = read(OUT/"policy_study.json")
    network = read(OUT/"source_network.json")
    lines = ["# Kiểm tra thực nghiệm trên dữ liệu Nhà Nguyễn", "",
             "Tái tạo bằng `python -m evaluation.study`. Mỗi câu có trọng số ngang nhau. Chênh lệch tính bằng điểm phần trăm, kèm khoảng bootstrap ghép cặp 95% với 20.000 lần lấy mẫu, seed 42. Các p hai phía dùng 20.000 lần đổi dấu hiệu số theo câu, giả định hai nhãn có thể hoán đổi dưới giả thuyết không. Hiệu chỉnh Holm riêng cho mỗi nhóm phép so sánh cửa sổ, mở rộng nguồn và phân tuyến. Khoảng tin cậy chưa hiệu chỉnh đa kiểm định.", ""]
    for name,study in context.items():
        audit = study["audit"]
        summary = policy[name]
        title = "Bộ gốc" if name=="original" else "Bộ câu hỏi mới"
        lines += [f'## {title} · {summary["n"]} câu', "",
                  f'{audit["lead"]}/{audit["evidence"]} đoạn bằng chứng nằm ngay đầu bài. Có {audit["missing"]} đoạn không khớp nguồn sau chuẩn hóa. Trung bình {audit["mean_words"]:.1f} đơn vị tách theo từ và dấu câu mỗi câu hỏi. Các bảng truy xuất loại câu không có đáp án.',"",
                  "### Phân tuyến", "",
                  "| Phương án | Accuracy | Token/câu | Lượt đồ thị | Δ so với RAG [95%] | Δ so với LightRAG [95%] |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in summary["methods"]:
            lines.append(f'| {LABEL[row["method"]]} | {row["accuracy"]:.2%} | {row["tokens"]:,.0f} | '
                         f'{row["graph_queries"]} | {delta(row["versus_rag"])} | {delta(row["versus_graph"])} |')
        lines += ["",f'Trần khi biết trước điểm hai hệ thống là {summary["oracle"]:.2%}. Sai số tuyệt đối trung bình khi dự báo lợi ích của đồ thị là {summary["gain_mae"]:.3f} với Ridge và {summary["zero_gain_mae"]:.3f} khi luôn dự báo 0.',""]
        if name=="original":
            lines += ["Từ khóa đã được thiết kế trên bộ gốc. Ridge dự đoán ngoài mẫu qua 5 phần phân tầng theo loại câu. Khoảng bootstrap giữ nguyên dự đoán, không đo độ biến động do huấn luyện lại. Bộ gốc dùng nhiều model sinh.", ""]
        else:
            primary = summary["methods"][2]["versus_rag"]
            lines += [f'Đối chiếu chính đã chọn trước là từ khóa trừ RAG. Có {primary["better"]} câu tăng và {primary["worse"]} câu giảm, p = {primary["p"]:.4f}, p Holm = {primary["p_holm"]:.4f}. Hai quy tắc đã được lưu trước khi chạy. Cả hai pipeline dùng Gemini 3.5 Flash Lite với cách dựng prompt riêng. Điểm trong bảng do cùng model chấm. Xem [đối chiếu nhị phân với một người chấm](human/summary.json).', ""]
        lines += ["### Độ nhạy khi đổi bằng chứng", "",
                  "| Hệ thống | Chọn đoạn | Số câu | Ký tự TB | Khớp từ | Ghép sai | Cụm 5 từ | Ghép sai |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in study["curves"]:
            if r["width"] not in (600,0):
                continue
            choice = {"prefix":"600 đầu","window":"600 theo câu hỏi","full":"Trọn đoạn"}[r["policy"]]
            lines.append(f'| {LABEL[r["method"]]} | {choice} | {r["n"]} | {r["chars"]:,.0f} | {r["lexical"]:.2%} | {r["placebo_lexical"]:.2%} | {r["phrase"]:.2%} | {r["placebo_phrase"]:.2%} |')
        lines += ["","Chỉ dùng tối đa 5 đoạn đầu. Ghép sai lấy trung bình trên tất cả câu khác cùng loại, có thể trùng chủ đề. Tỷ lệ cụm 5 từ mô tả trùng lặp văn bản. Các phép đo này không đánh giá trực tiếp tính đúng của câu trả lời.",""]
        for r in study["tests"]:
            lines.append(f'- {LABEL[r["method"]]} · cửa sổ trừ phần đầu ở 600 ký tự, độ phủ cụm 5 từ {delta(r)}, p Holm = {r["p_holm"]:.4f}.')
        lines += ["", "### Dấu vết từng bằng chứng", "",
                  "| Hệ thống | Vị trí | Vắng bài nguồn | Có nguồn, thiếu trích đoạn | Sau đoạn 5 | Bị cắt | Còn nguyên |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for method,stages in study["stages"].items():
            for part,title in (("lead","Đầu bài"),("body","Trong bài"),("all","Tất cả")):
                counts = stages[part]
                values = " | ".join(str(counts.get(k,0)) for k in
                                    ("no_source","other_passage","after_top5","clipped","retained"))
                lines.append(f"| {LABEL[method]} | {title} | {values} |")
        lines += ["", "Đếm theo trích dẫn, không theo câu. Tìm chuỗi sau chuẩn hóa trong từng đoạn. Một phần trích dẫn vẫn có thể đủ để trả lời. [Chi tiết theo ID](evidence_trace.csv)."]
        lines += ["","### Đề xuất thêm hai tiêu đề", "",
                  "| Đầu vào | Recall ban đầu | Nhiều thực thể | Mạng thực thể | Δ mạng trừ nhiều thực thể [95%] | p Holm |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in network["tests"]:
            if r["split"]==name:
                lines.append(f'| {LABEL[r["method"]]} | {r["initial"]:.2%} | {r["popular"]:.2%} | {r["linked"]:.2%} | {delta(r)} | {r["p_holm"]:.4f} |')
        lines += ["", "Đây là Recall tiêu đề trong danh sách ứng viên. Việc đọc thêm văn bản, xếp hạng lại và sinh câu trả lời chưa nằm trong thử nghiệm mở rộng này.", ""]
    (OUT/"study.md").write_text("\n".join(lines),encoding="utf-8")



def blind_holdout():
    path = WORK/"eval_report.json"
    if not path.exists():
        return
    pairs = paired_answers(read(path)["per_question"])
    if len(pairs)!=30:
        raise ValueError("Holdout not complete")
    rng = random.Random(42)
    review, keys = [], []
    for pair in pairs:
        a,b = rng.sample(pair,2)
        review.append({"ID":a["id"],"Nhóm":a["category"],"Câu hỏi":a["question"],
                       "Đáp án":a["ground_truth"],"Bằng chứng":"\n".join(a["evidences"]),
                       "A":a["answer"],"B":b["answer"],"Điểm A":"","Điểm B":"","Lý do":""})
        keys.append({"ID":a["id"],"A":a["system"],"B":b["system"]})
    for file,rows in (("review_template.csv",review),("review_key.csv",keys)):
        target = WORK/file
        if target.exists():
            with target.open(encoding="utf-8-sig",newline="") as f:
                if list(csv.DictReader(f)) != rows:
                    raise ValueError(f"Refusing to overwrite changed review data at {file}")
            continue
        with target.open("x",encoding="utf-8-sig",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def main():
    policy_study.main()
    context_study.main()
    source_network.main()
    source_rules.main()
    render()
    blind_holdout()


if __name__=="__main__":
    main()
