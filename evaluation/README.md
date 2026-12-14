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
  --questions data/questions_nha_nguyen.json `
  --system rag_rerank=rag_baseline/batch_results_real.json `
  --no-llm
```

### 2. Chấm đầy đủ với LLM-as-a-Judge & so sánh nhiều hệ thống + đồ thị
Đọc sẵn cấu hình `BASE_URL`, `API_KEY`, `MODEL_NAME` từ `.env` (hoặc ghi đè bằng `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL_NAME`):
```powershell
.\.venv\Scripts\python.exe evaluation/evaluate.py `
  --questions data/questions_nha_nguyen.json `
  --system rag_rerank=rag_baseline/batch_results_real.json `
  --system rag_no_rerank=rag_baseline/batch_results_no_rerank.json `
  --system lightrag=graph_rag/lightrag_results.json `
  --graph lightrag=graph_rag/graph_chunk_entity_relation.graphml `
  --resume
```

Đầu ra mặc định:
- `artifacts/evaluation/eval_report.json`: dữ liệu chi tiết theo từng câu (`per_question`), tổng hợp chung (`overall_comparison`), tách theo 5 loại câu hỏi (`by_category`) và chỉ số đồ thị (`graph_metrics`).
- `artifacts/evaluation/eval_summary.md`: bảng tổng hợp Markdown sẵn sàng đưa vào báo cáo.
