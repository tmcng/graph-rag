# Báo cáo đánh giá RAG vs. GraphRAG

- **Thời điểm**: 2026-12-18T06:23:25.651910+00:00
- **Bộ câu hỏi**: `data` (80 câu)
- **Chế độ chấm**: LLM-as-a-Judge + Lexical

- Model chấm điểm là `gemini-3.5-flash-lite`.
- Cách gửi yêu cầu gồm 160 lượt đánh giá theo nhóm 4 câu.
- Model trả lời của `rag_rerank` gồm gemini-2.5-flash (80 câu).
- Model trả lời của `lightrag` gồm gemini-3.1-flash-lite (38 câu), gemini-3-flash-preview (11 câu), gemini-4-hydrogen (12 câu), gemini-3.5-flash-lite (19 câu).
Các model trả lời khác nhau nên chưa thể tách riêng ảnh hưởng của phương pháp truy xuất.

## 1. Tổng quan các hệ thống

| Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Source Hit | Latency TB (s) | Token TB/câu | Tổng Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rag_rerank` | 80 | 61.3% | 88.8% | 52.4% | 29.6% | 55.7% | 62.4% | 80.3% | 14.84 | 1,092.8 | 87,421 |
| `lightrag` | 80 | 68.1% | 82.2% | 58.0% | 23.8% | 64.1% | 57.6% | 60.7% | 20.62 | 10,935.8 | 874,860 |

### Đánh giá từng đoạn và chi phí truy vấn

| Hệ thống | Đoạn hữu ích / tổng | Context Precision | Noise Ratio | P50 (s) | P95 (s) | USD ước tính / câu |
|---|---:|---:|---:|---:|---:|---:|
| rag_rerank | 171 / 400 | 42.8% | 57.2% | 15.074 | 20.893 | 0.000252 |
| lightrag | 98 / 404 | 27.2% | 72.8% | 12.269 | 74.744 | 0.001371 |

Model `gemini-3.5-flash-lite` chấm từng đoạn. Context Precision là trung bình tỷ lệ đoạn hữu ích theo câu. Noise Ratio là phần còn lại.

USD là ước tính theo đơn giá trong dự án. Chi phí chưa bao gồm chấm điểm và phần cứng.

## 2. Kết quả theo từng loại câu hỏi

| Loại câu hỏi | Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Token TB/câu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fact_retrieval` | `rag_rerank` | 24 | 81.2% | 91.7% | 81.2% | 43.8% | 81.2% | 83.8% | 1,080.7 |
| `fact_retrieval` | `lightrag` | 24 | 56.2% | 60.4% | 47.1% | 26.4% | 51.2% | 52.9% | 10,833.9 |
| `complex_reasoning` | `rag_rerank` | 24 | 47.9% | 87.5% | 41.7% | 21.3% | 45.8% | 62.9% | 1,150.5 |
| `complex_reasoning` | `lightrag` | 24 | 75.0% | 87.5% | 70.4% | 20.0% | 74.6% | 76.2% | 11,007.6 |
| `contextual_summarization` | `rag_rerank` | 12 | 64.2% | 100.0% | 58.3% | 21.6% | 61.7% | 78.3% | 1,180.8 |
| `contextual_summarization` | `lightrag` | 12 | 73.3% | 87.5% | 72.5% | 21.1% | 81.7% | 70.0% | 11,214.1 |
| `creative_generation` | `rag_rerank` | 12 | 19.2% | 66.7% | 10.0% | 13.1% | 18.3% | 34.2% | 1,012.8 |
| `creative_generation` | `lightrag` | 12 | 51.7% | 98.3% | 40.4% | 14.9% | 51.4% | 55.8% | 10,892.3 |
| `unanswerable` | `rag_rerank` | 8 | 100.0% | 100.0% | — | 49.1% | — | 15.0% | 943.8 |
| `unanswerable` | `lightrag` | 8 | 100.0% | 100.0% | — | 44.9% | — | 0.0% | 10,673.4 |

## 3. Chỉ số cấu trúc đồ thị tri thức

| Đồ thị | Số đỉnh | Số cạnh | Bậc TB | Hệ số phân cụm TB | Số cụm | Thuật toán cụm | Modularity |
|---|---:|---:|---:|---:|---:|---|---:|
| `lightrag` | 4,287 | 4,260 | 1.99 | 0.0579 | 1,599 | leiden | 0.7155 |
