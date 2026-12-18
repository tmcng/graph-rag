# Báo cáo đánh giá RAG vs. GraphRAG

- **Thời điểm**: 2026-12-18T06:00:15.333774+00:00
- **Bộ câu hỏi**: `data` (80 câu)
- **Chế độ chấm**: LLM-as-a-Judge + Lexical

- Model chấm điểm là `gemini-2.5-flash`.
- Cách gửi yêu cầu gồm 132 lượt đánh giá theo nhóm 1 câu, 28 lượt đánh giá theo nhóm 4 câu.
Cách nhóm câu và lời nhắc chấm khác nhau có thể ảnh hưởng đến điểm số.
- Model trả lời của `rag_rerank` gồm gemini-2.5-flash (80 câu).
- Model trả lời của `lightrag` gồm gemini-3.1-flash-lite (38 câu), gemini-3-flash-preview (11 câu), gemini-4-hydrogen (12 câu), gemini-3.5-flash-lite (19 câu).
Các model trả lời khác nhau nên chưa thể tách riêng ảnh hưởng của phương pháp truy xuất.

## 1. Tổng quan các hệ thống

| Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Source Hit | Latency TB (s) | Token TB/câu | Tổng Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rag_rerank` | 80 | 58.4% | 99.6% | 50.6% | 29.6% | 59.4% | 43.6% | 80.3% | 14.84 | 1,092.8 | 87,421 |
| `lightrag` | 80 | 68.6% | 94.8% | 62.5% | 23.8% | 59.5% | 39.8% | 60.7% | 20.62 | 10,935.8 | 874,860 |

## 2. Kết quả theo từng loại câu hỏi

| Loại câu hỏi | Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Token TB/câu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fact_retrieval` | `rag_rerank` | 24 | 78.3% | 100.0% | 79.2% | 43.8% | 81.2% | 40.4% | 1,080.7 |
| `fact_retrieval` | `lightrag` | 24 | 44.6% | 97.9% | 44.2% | 26.4% | 50.0% | 16.8% | 10,833.9 |
| `complex_reasoning` | `rag_rerank` | 24 | 42.1% | 98.8% | 38.7% | 21.3% | 56.4% | 56.7% | 1,150.5 |
| `complex_reasoning` | `lightrag` | 24 | 74.6% | 92.5% | 74.2% | 20.0% | 72.6% | 62.1% | 11,007.6 |
| `contextual_summarization` | `rag_rerank` | 12 | 64.2% | 100.0% | 54.6% | 21.6% | 57.4% | 65.0% | 1,180.8 |
| `contextual_summarization` | `lightrag` | 12 | 78.3% | 97.1% | 71.7% | 21.1% | 64.2% | 52.9% | 11,214.1 |
| `creative_generation` | `rag_rerank` | 12 | 17.5% | 100.0% | 13.3% | 13.1% | 23.8% | 31.7% | 1,012.8 |
| `creative_generation` | `lightrag` | 12 | 74.2% | 87.5% | 66.5% | 14.9% | 47.7% | 42.9% | 10,892.3 |
| `unanswerable` | `rag_rerank` | 8 | 100.0% | 100.0% | — | 49.1% | — | 0.0% | 943.8 |
| `unanswerable` | `lightrag` | 8 | 100.0% | 100.0% | — | 44.9% | — | 17.5% | 10,673.4 |

## 3. Chỉ số cấu trúc đồ thị tri thức

| Đồ thị | Số đỉnh | Số cạnh | Bậc TB | Hệ số phân cụm TB | Số cụm | Thuật toán cụm | Modularity |
|---|---:|---:|---:|---:|---:|---|---:|
| `lightrag` | 4,287 | 4,260 | 1.99 | 0.0579 | 1,598 | leiden | 0.7158 |
