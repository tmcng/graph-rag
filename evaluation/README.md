# Module `evaluation` — Đánh giá RAG vs. GraphRAG

Module chấm điểm pipeline dựa trên bộ thước đo của **GraphRAG-Bench** (*When to use Graphs in RAG*, arXiv:2506.05690):
- **Truy xuất (Retrieval)**: `Evidence Recall` (từ vựng + ngữ nghĩa), `Context Relevance`, `Source Hit`.
- **Sinh câu trả lời (Generation)**: `Accuracy`, `Faithfulness`, `Evidence Coverage`, `ROUGE-L`.
- **Chi phí**: `latency_seconds`, `token_usage` (`prompt`, `completion`, `total`), `indexing_cost` (nếu có).
- **Đồ thị (Data Mining)**: Số đỉnh, số cạnh, bậc trung bình, hệ số phân cụm trung bình, phát hiện cộng đồng (Leiden nếu có `igraph` + `leidenalg`, fallback Louvain).

## Cách sử dụng

### 1. Chấm nhanh không gọi LLM (chỉ ROUGE-L, Evidence Recall từ vựng, Token & Latency)
```powershell
.\.venv\Scripts\python.exe evaluation/evaluate.py `
  --questions data `
  --system rag_rerank=artifacts/rag_baseline/batch_results_rerank.json `
  --no-llm
```

### 2. Chấm đầy đủ với LLM-as-a-Judge & so sánh nhiều hệ thống + đồ thị
Đọc sẵn cấu hình `BASE_URL`, `API_KEY`, `MODEL_NAME` từ `.env` (hoặc ghi đè bằng `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL_NAME`):
```powershell
.\.venv\Scripts\python.exe evaluation/evaluate.py `
  --questions data `
  --system rag_rerank=artifacts/rag_baseline/batch_results_rerank.json `
  --system lightrag=artifacts/graph_rag/lightrag_results.json `
  --graph lightrag=artifacts/graph_rag/graph_chunk_entity_relation.graphml `
  --judge-batch-size 4 --judge-delay 6 --resume
```

Với `--questions data`, chương trình gộp các file `questions_*.json` và sắp xếp theo ID.
Mỗi yêu cầu Judge mặc định gồm 4 câu của cùng một hệ thống và chấm cả câu trả lời lẫn ngữ cảnh.
Nếu dư một câu, nhóm cuối nhận thêm câu đó. Khi chỉ còn một câu trong toàn bộ lượt chấm của hệ thống, chương trình dừng để tránh gửi riêng lẻ.
Gộp câu giúp giảm số yêu cầu nhưng vẫn tiêu tốn hạn mức token.
Chương trình kiểm tra ID và điểm trước khi ghi checkpoint của từng nhóm. Dùng `--resume` với cùng model để tiếp tục.
Khi đổi model, kết quả chấm cũ không được dùng lại. Đặt `JUDGE_MODEL_NAME` trong `.env` để chọn model chấm độc lập với model trả lời.

Đầu ra mặc định:
- `artifacts/evaluation/eval_report.json`: dữ liệu chi tiết theo từng câu (`per_question`), tổng hợp chung (`overall_comparison`), tách theo 5 loại câu hỏi (`by_category`) và chỉ số đồ thị (`graph_metrics`).
- `artifacts/evaluation/eval_summary.md`: bảng tổng hợp Markdown sẵn sàng đưa vào báo cáo.

### Dashboard và dữ liệu từng câu

Dashboard đọc `artifacts/evaluation/eval_report.json`. Khi chưa có file, giao diện gắn nhãn minh họa.
Dùng tên `rag_rerank` làm mốc so sánh. Mục phân tích lỗi ghép `rag_rerank` với
`lightrag` theo ID và nội dung câu hỏi. Chỉ cặp điểm Accuracy 0 và 1 được xếp vào
hai nhóm đúng/sai đối lập. Điểm một phần xuất hiện khi chọn tất cả.

Báo cáo mới giữ lại các trường sau từ kết quả batch nếu có dữ liệu.

- `contexts`, `subgraph` hoặc `relations` để xem bằng chứng.
- `latency_seconds` cho P50/P95 toàn truy vấn. Các trường trong `timing_breakdown` gồm
  `retrieval_seconds`, `graph_retrieval_seconds`, `rerank_seconds`, `llm_seconds`.
  Dashboard lấy trung bình riêng từng trường, không cộng các giai đoạn có thể chồng nhau.
- `context_precision` là tỷ lệ đoạn hữu ích trên số đoạn truy xuất, từ 0 đến 1.
  Chỉ cung cấp khi đã đánh giá từng đoạn. Noise Ratio bằng 1 trừ tỷ lệ này.
- `cost_usd` là chi phí đã ghi nhận cho từng truy vấn. Chi phí dựng chỉ mục lấy riêng
  từ `indexing_cost` ở cấp báo cáo batch với `build_seconds`, `prompt_tokens`,
  `completion_tokens`, `total_tokens`, `cost_usd`. RAG cũng có thể lấy thời gian từ
  `run_info.index_meta.build_seconds`.

### Phiên bản và Live

- Mỗi lần đánh giá hoàn tất, báo cáo cũ được lưu thành `eval_report_<UTC>.json`.
  Chọn đợt ở đầu Dashboard. Tệp `.checkpoint` chỉ phục vụ chấm tiếp với `--resume`.
  Các báo cáo cũ thiếu thông tin phiên bản có thể phải chấm lại khi dùng `--resume`.
- Batch đọc `run_info.prompt_version`, `run_info.model_id`, `run_info.chunk_size`
  và `run_info.corpus_tokens`. RAG dùng mã băm của system prompt và cấu hình batch.
  Tên đồ thị truyền qua `--graph` cần trùng tên hệ thống để lấy số token nguồn.
  Chỉ các bản ghi có trạng thái ok hoặc success được chấm và tổng hợp.
- Xem báo cáo và đổi bộ lọc không gọi model. Trang Hỏi đáp dùng các pipeline đang bật
  và khả dụng. Số đo từng lượt được ghi nền vào `live.jsonl` trong thư mục tạm riêng
  của phiên, không lưu câu hỏi hoặc câu trả lời vào nhật ký này. Nhãn từ khóa
  chỉ để tham khảo, không quyết định pipeline và không tham gia chấm benchmark.

### Chấm từng đoạn truy xuất và bổ sung số liệu Dashboard

Sau khi chấm câu trả lời, chạy từ thư mục gốc với cùng model Judge.

```bash
python -m evaluation.context_precision
python -m evaluation.complete_report
```

Lệnh đầu gửi các đoạn đã lưu theo nhóm 4 câu, gộp các hệ thống trong cùng yêu cầu.
Nhãn 1 nghĩa là đoạn có thông tin trực tiếp giúp trả lời hoặc bác bỏ tiền đề của câu hỏi.
Nhãn 0 nghĩa là đoạn không hữu ích. File `artifacts/evaluation/context_labels.json`
lưu nhãn theo hàm băm của model, hướng dẫn chấm, câu hỏi và các đoạn theo thứ tự.
Chạy lại dùng nhãn đã lưu khi các đầu vào khớp. Lệnh thứ hai chạy offline,
ghi lại báo cáo hiện hành và Markdown khi có đủ nhãn cho toàn bộ các đoạn.

Context Precision là trung bình tỷ lệ đoạn hữu ích của từng câu. Noise Ratio là
trung bình tỷ lệ đoạn không hữu ích. Mỗi câu có cùng trọng số dù số đoạn khác nhau.
Các cột USD dùng đơn giá tham khảo của dự án và số token batch ghi nhận.
Không tính phần cứng, chi phí Judge hoặc ưu đãi tài khoản. Token dựng chỉ mục
chỉ tính LLM, tách riêng với token nguồn và phép nhúng MiniLM trên máy.
