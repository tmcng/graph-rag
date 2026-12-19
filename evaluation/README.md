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

## Đối chứng cùng model trên 80 câu

Từ thư mục gốc, dùng môi trường Python của dự án và cấu hình API trong `.env`.

```bash
python -X utf8 -m evaluation.paired_run --model gemini-3.5-flash-lite
python -X utf8 -m evaluation.paired_run --model gemini-3.5-flash-lite --strict
python -m evaluation.validation
```

- Kết quả mới nằm trong `artifacts/evaluation/paired_gemini-3.5-flash-lite/`. Lượt cũ dùng `--model gemini-2.5-flash` và lưu trong `artifacts/evaluation/paired/`. Mỗi lượt kiểm tra hash đầu vào, prompt và cấu hình trước khi tiếp tục. Giữ nguyên kiểu xuống dòng của các file batch gốc vì hash tính trên byte.
- Mỗi câu có hai yêu cầu sinh tách biệt, dùng cùng model, tối đa hai yêu cầu đang xử lý. Sau khi đủ 80 cặp, chương trình chấm theo nhóm 4 câu trả lời cùng hệ thống. Một lượt mới dự kiến 160 yêu cầu sinh và 40 yêu cầu chấm, chưa kể thử lại. Gemini 3.5 Flash Lite cũng là model chấm. Đối chứng này không đo lại chi phí lập chỉ mục, truy xuất hoặc độ trễ toàn hệ thống.
- `PAIRED_GENERATION_RPM` và `PAIRED_JUDGE_RPM` đặt nhịp gọi lần lượt cho hai giai đoạn (mặc định 12 và 8). Đây là mức vận hành đã chọn, không phải hạn mức tài khoản. Xem [quota theo dự án](https://ai.google.dev/gemini-api/docs/rate-limits) trước khi thay đổi. SDK có thể thử lại nội bộ. Khi gặp HTTP 429 sau các lần thử của SDK, chương trình chờ ít nhất 65 giây, dừng nếu có thông báo hết quota ngày hoặc không lưu thêm được kết quả sau lần chờ. Chạy lại cùng lệnh để tiếp tục.
- `evaluation.validation` đọc hai lượt chấm của bộ gốc và tự động thêm kết quả đối chứng khi đã có báo cáo đủ 80 cặp. Chi tiết trong `artifacts/evaluation/validation.json`. Thêm `--reviews nguoi1.csv nguoi2.csv` để tính đồng thuận của hai phiếu chấm độc lập theo mẫu và khóa A/B của bộ gốc.

Lệnh có `--strict` dùng lại 160 câu trả lời và chấm kiểm tra 40 nhóm riêng trong `strict/`. Mỗi câu có nhãn `refusal_only` do model chấm xác định. Nếu câu có đáp án mà hệ thống chỉ từ chối, Accuracy và Evidence Coverage bằng 0. Với câu không có đáp án, giữ cách chấm từ chối đúng. Các điểm khác cũng có thể thay đổi khi chấm lại. Khi đủ cả hai báo cáo, `evaluation.validation` đối chiếu đầu vào và xuất danh sách các câu từ chối từng được cho điểm.

## Tái tạo ba thí nghiệm khai phá

```powershell
python -m evaluation.study
python -m unittest discover -s tests -p "test_study.py"
```

Chạy ngoại tuyến từ thư mục gốc. Cần NumPy, NetworkX và python-dotenv. Kết quả gồm [báo cáo](../artifacts/evaluation/study.md), [các mức cắt đoạn](../artifacts/evaluation/context_study.csv), [đề xuất từng nguồn](../artifacts/evaluation/source_network.csv) và [dự báo theo câu](../artifacts/evaluation/policy_predictions.csv). Mỗi bảng dùng ID để ghép. Chạy notebook [experiment_lab.ipynb](../notebooks/experiment_lab.ipynb) với pandas và Matplotlib để xuất biểu đồ. Trong Streamlit chọn Dashboard → Thí nghiệm, chọn bộ câu hỏi và phép đo.

### Kiểm định trên câu mới

[protocol.json](../artifacts/evaluation/holdout/protocol.json) ghi hash dữ liệu, model và hai dự đoán theo ID. H001–H030 tách khỏi các file questions_*.json gốc. Không đổi luật hoặc học lại trên 30 câu rồi báo cáo như một tập kiểm thử mới. Để chạy lại cần chỉ mục FAISS, chỉ mục LightRAG và cache MiniLM, BGE reranker. Khi thiếu checkpoint, lệnh thứ hai gọi Gemini bằng tài khoản trong .env. Giữ nguyên các file kết quả đã chấm để chỉ dùng lại checkpoint.

```powershell
python -m evaluation.router
python -X utf8 -m evaluation.holdout
python -m evaluation.study
```

Lượt mới giữ prompt gốc của từng hệ thống và cố định Gemini 3.5 Flash Lite. RAG truy xuất 15 rồi xếp hạng lại lấy 5 đoạn. LightRAG dùng hybrid trên bản sao chỉ mục, tắt cache LLM và danh sách model dự phòng. Mỗi câu được lưu riêng. Khi hết hạn mức, dừng và chạy lại cùng lệnh khi quota khả dụng. Không bật tính phí tự động trong code. Hạn mức và thanh toán thực tế phụ thuộc dự án Google. Việc so sánh đo hệ thống đầu cuối, bao gồm khác biệt về prompt và lượng ngữ cảnh. Độ trễ chịu ảnh hưởng của tải model, điều tiết API và máy chạy. Token LightRAG có thể dùng ước lượng khi API thiếu usage.

### Kiểm tra độc lập

Hai người chấm trên hai bản sao của `artifacts/evaluation/holdout/review_template.csv`. Giữ kín review_key.csv và dữ liệu đầu ra cho đến khi khóa điểm. Dùng 0 nếu sai hoặc từ chối câu có đáp án, 0,5 nếu trả lời đúng một phần, 1 nếu đủ ý. Với unanswerable dùng 1 nếu từ chối đúng, 0 nếu bịa. Tính đồng thuận bằng `python -m evaluation.validation --holdout-reviews nguoi1.csv nguoi2.csv`. Đầu ra review_validation.json chỉ xuất hiện sau khi cung cấp hai phiếu đã điền. Không ghi điểm vào phiếu mẫu.

### Kết quả một người chấm theo danh sách ID sai

Chạy `python -m evaluation.human_review` để ghép [danh sách ID sai](../artifacts/evaluation/human/wrong_ids.json) với khóa A/B của từng bộ. Giữ nguyên phiếu mẫu. Đầu ra gồm [100 lượt chấm](../artifacts/evaluation/human/scores.csv) và [kết quả thống kê](../artifacts/evaluation/human/summary.json). Nhãn 1 bao gồm đúng một phần. Gemini được quy đổi theo Accuracy > 0, kiểm tra độ nhạy thêm với Accuracy ≥ 0,5. McNemar chính xác hai phía dùng cặp nhãn người theo từng ID. Kappa đo đồng thuận giữa người và Gemini trên cùng câu trả lời. Không dùng hai phiếu của hai bộ câu hỏi như hai người chấm.
