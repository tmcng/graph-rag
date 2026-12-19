# Báo cáo đánh giá RAG vs. GraphRAG

- **Thời điểm**: 2026-12-19T08:24:36.242838+00:00
- **Bộ câu hỏi**: `D:\MySC\Python\graph-rag\data` (80 câu)
- **Chế độ chấm**: LLM-as-a-Judge + Lexical

- Model chấm điểm là `gemini-3.5-flash-lite`.
- Cách gửi yêu cầu gồm 160 lượt đánh giá theo nhóm 4 câu.
- Model trả lời của `rag_rerank` gồm gemini-3.5-flash-lite (80 câu).
- Model trả lời của `lightrag` gồm gemini-3.5-flash-lite (80 câu).

## 1. Tổng quan các hệ thống

| Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Source Hit | Latency TB (s) | Token TB/câu | Tổng Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rag_rerank` | 80 | 71.8% | 97.5% | 62.2% | 29.3% | 64.5% | 64.2% | 80.3% | — | 1,092.7 | 87,414 |
| `lightrag` | 80 | 43.8% | 89.4% | 21.5% | 23.7% | 26.5% | 29.8% | 52.5% | — | 1,202.3 | 96,182 |

## 2. Kết quả theo từng loại câu hỏi

| Loại câu hỏi | Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Token TB/câu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fact_retrieval` | `rag_rerank` | 24 | 91.7% | 95.8% | 87.5% | 44.8% | 89.6% | 82.1% | 1,077.7 |
| `fact_retrieval` | `lightrag` | 24 | 54.2% | 89.6% | 27.9% | 28.7% | 30.0% | 33.8% | 1,172.6 |
| `complex_reasoning` | `rag_rerank` | 24 | 65.4% | 95.8% | 61.3% | 19.9% | 54.6% | 67.5% | 1,140.6 |
| `complex_reasoning` | `lightrag` | 24 | 31.2% | 87.5% | 25.0% | 18.4% | 25.0% | 31.7% | 1,181.3 |
| `contextual_summarization` | `rag_rerank` | 12 | 64.2% | 100.0% | 58.8% | 21.2% | 66.7% | 77.5% | 1,207.2 |
| `contextual_summarization` | `lightrag` | 12 | 50.0% | 91.7% | 21.7% | 17.2% | 30.0% | 43.3% | 1,257.0 |
| `creative_generation` | `rag_rerank` | 12 | 33.3% | 100.0% | 17.1% | 12.9% | 32.2% | 41.2% | 1,011.6 |
| `creative_generation` | `lightrag` | 12 | 4.2% | 83.3% | 1.7% | 11.5% | 19.2% | 24.2% | 1,255.1 |
| `unanswerable` | `rag_rerank` | 8 | 100.0% | 100.0% | — | 48.2% | — | 15.0% | 943.8 |
| `unanswerable` | `lightrag` | 8 | 100.0% | 100.0% | — | 52.9% | — | 0.0% | 1,192.9 |
