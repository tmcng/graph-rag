# Báo cáo đánh giá RAG vs. GraphRAG

- **Thời điểm**: 2026-12-19T09:25:50.278252+00:00
- **Bộ câu hỏi**: `D:\MySC\Python\graph-rag\data\holdout\nha_nguyen_30.json` (30 câu)
- **Chế độ chấm**: LLM-as-a-Judge + Lexical

- Model chấm điểm là `gemini-3.5-flash-lite`.
- Với câu có đáp án chuẩn, từ chối hoàn toàn nhận 0 điểm Accuracy và Evidence Coverage.
- Cách gửi yêu cầu gồm 4 lượt đánh giá theo nhóm 2 câu, 56 lượt đánh giá theo nhóm 4 câu.
Cách nhóm câu và lời nhắc chấm khác nhau có thể ảnh hưởng đến điểm số.
- Model trả lời của `rag_rerank` gồm gemini-3.5-flash-lite (30 câu).
- Model trả lời của `lightrag` gồm gemini-3.5-flash-lite (30 câu).

## 1. Tổng quan các hệ thống

| Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Source Hit | Latency TB (s) | Token TB/câu | Tổng Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rag_rerank` | 30 | 46.7% | 100.0% | 36.4% | 21.7% | 51.8% | 43.0% | 75.9% | 12.45 | 892.2 | 26,766 |
| `lightrag` | 30 | 56.7% | 93.3% | 52.0% | 22.7% | 60.4% | 41.0% | 69.8% | 10.02 | 10,777.4 | 323,322 |

## 2. Kết quả theo từng loại câu hỏi

| Loại câu hỏi | Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Token TB/câu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fact_retrieval` | `rag_rerank` | 9 | 55.6% | 100.0% | 50.0% | 22.1% | 61.1% | 54.4% | 905.3 |
| `fact_retrieval` | `lightrag` | 9 | 77.8% | 77.8% | 77.8% | 30.5% | 77.8% | 50.0% | 10,652.2 |
| `complex_reasoning` | `rag_rerank` | 9 | 22.2% | 100.0% | 22.2% | 16.9% | 33.3% | 38.9% | 869.3 |
| `complex_reasoning` | `lightrag` | 9 | 33.3% | 100.0% | 36.1% | 18.3% | 58.9% | 42.2% | 10,991.8 |
| `contextual_summarization` | `rag_rerank` | 5 | 60.0% | 100.0% | 56.6% | 22.0% | 60.0% | 54.0% | 812.2 |
| `contextual_summarization` | `lightrag` | 5 | 80.0% | 100.0% | 76.0% | 19.6% | 80.0% | 80.0% | 10,972.0 |
| `creative_generation` | `rag_rerank` | 4 | 25.0% | 100.0% | 12.5% | 19.3% | 62.5% | 40.0% | 933.8 |
| `creative_generation` | `lightrag` | 4 | 0.0% | 100.0% | 0.0% | 16.8% | 0.0% | 0.0% | 10,587.8 |
| `unanswerable` | `rag_rerank` | 3 | 100.0% | 100.0% | — | 37.3% | — | 6.7% | 999.3 |
| `unanswerable` | `lightrag` | 3 | 100.0% | 100.0% | — | 25.2% | — | 0.0% | 10,438.3 |
