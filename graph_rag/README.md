# Module `graph_rag` (LightRAG) — Phần của Cường

Module GraphRAG sử dụng **LightRAG (`lightrag-hku==1.4.9`)** và **NetworkX**, được thiết kế tương thích trực tiếp với:
- `demo_app/adapters.py` (`GraphRAGAdapter._run_live()` qua `graph_rag.query_graph_rag(question)` hoặc `GraphRAGPipeline`)
- `evaluation/evaluate.py` (`run_batch.py` xuất JSON kèm `run_info`, `indexing_cost`, `summary`, `results`)
- `graph_analysis/` & `evaluation/graph_metrics.py` (xuất file `.graphml` sạch sang `artifacts/graph_rag/graph_chunk_entity_relation.graphml`)

## 1. Cấu hình `.env`

Copy `graph_rag/.env.example` thành `graph_rag/.env` (hoặc dùng chung `rag_baseline/.env` / `.env` ở thư mục gốc repo).

## 2. Quy trình chạy chuẩn (thử 5 bài ước chi phí -> chạy đủ 74 bài + 80 câu)

### Bước 1: Chạy thử 5 bài đầu để ước chi phí API
```powershell
python -m graph_rag.build_graph `
  --limit-articles 5 `
  --index-dir graph_rag/index_store_sample5 `
  --export-graph graph_rag/index_store_sample5/sample5.graphml `
  --cost-report graph_rag/index_store_sample5/cost_estimate.json `
  --reset
```

### Bước 2: Dựng đồ thị trên toàn bộ 74 bài Wikipedia Nhà Nguyễn
```powershell
python -m graph_rag.build_graph `
  --corpus data/corpus_nha_nguyen/wiki_nha_nguyen.json `
  --index-dir graph_rag/index_store `
  --export-graph artifacts/graph_rag/graph_chunk_entity_relation.graphml `
  --cost-report artifacts/graph_rag/indexing_cost_report.json `
  --reset
```

### Bước 3: Chạy 80 câu hỏi benchmark & xuất kết quả cho `evaluation/evaluate.py`
```powershell
python -m graph_rag.run_batch `
  --questions data `
  --output artifacts/graph_rag/lightrag_results.json `
  --index-dir graph_rag/index_store `
  --query-mode hybrid `
  --resume
```

### Bước 4: Chạy đánh giá đối chiếu với RAG thường + phân tích đồ thị
```powershell
python -m evaluation.evaluate `
  --questions data `
  --system rag_rerank=artifacts/rag_baseline/batch_results_real.json `
  --system lightrag=artifacts/graph_rag/lightrag_results.json `
  --graph lightrag=artifacts/graph_rag/graph_chunk_entity_relation.graphml `
  --resume
```
