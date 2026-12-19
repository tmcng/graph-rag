# Báo cáo đánh giá RAG vs. GraphRAG

- **Thời điểm**: 2026-12-19T08:31:15.921804+00:00
- **Bộ câu hỏi**: `D:\MySC\Python\graph-rag\data` (80 câu)
- **Chế độ chấm**: LLM-as-a-Judge + Lexical

- Model chấm điểm là `gemini-3.5-flash-lite`.
- Với câu có đáp án chuẩn, từ chối hoàn toàn nhận 0 điểm Accuracy và Evidence Coverage.
- Cách gửi yêu cầu gồm 160 lượt đánh giá theo nhóm 4 câu.
- Model trả lời của `rag_rerank` gồm gemini-3.5-flash-lite (80 câu).
- Model trả lời của `lightrag` gồm gemini-3.5-flash-lite (80 câu).

## 1. Tổng quan các hệ thống

| Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Source Hit | Latency TB (s) | Token TB/câu | Tổng Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rag_rerank` | 80 | 57.8% | 100.0% | 50.0% | 29.3% | 60.0% | 63.1% | 80.3% | — | 1,092.7 | 87,414 |
| `lightrag` | 80 | 27.6% | 99.8% | 18.1% | 23.7% | 32.5% | 31.8% | 52.5% | — | 1,202.3 | 96,182 |

## 2. Kết quả theo từng loại câu hỏi

| Loại câu hỏi | Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Token TB/câu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fact_retrieval` | `rag_rerank` | 24 | 79.2% | 100.0% | 79.2% | 44.8% | 81.2% | 85.4% | 1,077.7 |
| `fact_retrieval` | `lightrag` | 24 | 27.1% | 99.2% | 27.5% | 28.7% | 42.9% | 35.0% | 1,172.6 |
| `complex_reasoning` | `rag_rerank` | 24 | 41.2% | 100.0% | 38.8% | 19.9% | 58.3% | 68.3% | 1,140.6 |
| `complex_reasoning` | `lightrag` | 24 | 16.7% | 100.0% | 14.6% | 18.4% | 25.8% | 39.2% | 1,181.3 |
| `contextual_summarization` | `rag_rerank` | 12 | 57.5% | 100.0% | 49.2% | 21.2% | 62.5% | 77.5% | 1,207.2 |
| `contextual_summarization` | `lightrag` | 12 | 25.8% | 100.0% | 22.5% | 17.2% | 38.3% | 47.5% | 1,257.0 |
| `creative_generation` | `rag_rerank` | 12 | 20.0% | 100.0% | 15.0% | 12.9% | 18.3% | 32.5% | 1,011.6 |
| `creative_generation` | `lightrag` | 12 | 4.2% | 100.0% | 1.7% | 11.5% | 19.2% | 15.8% | 1,255.1 |
| `unanswerable` | `rag_rerank` | 8 | 100.0% | 100.0% | — | 48.2% | — | 5.0% | 943.8 |
| `unanswerable` | `lightrag` | 8 | 100.0% | 100.0% | — | 52.9% | — | 0.0% | 1,192.9 |
