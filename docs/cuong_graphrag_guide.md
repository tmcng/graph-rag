# Tài liệu hướng dẫn & phần trình bày GraphRAG — Cường

Tài liệu này tổng hợp phần lý thuyết được phân công (phần phương pháp *When to use Graphs in RAG*, *MS-GraphRAG*, *LightRAG*), cách vận hành module `graph_rag/` trên bộ 74 bài Wikipedia Nhà Nguyễn & 80 câu hỏi benchmark, cùng kịch bản thuyết trình 5 phút.

---

## 1. Tóm tắt lý thuyết cho phần thuyết trình (~5 phút)

### 1.1. Phần phương pháp của *When to use Graphs in RAG* (ICLR 2026, arXiv:2506.05690)
- **Vấn đề đặt ra:** Các nghiên cứu trước đây đánh giá RAG và GraphRAG trên bộ dữ liệu, chunking và thước đo không đồng nhất. Bài báo xây dựng **GraphRAG-Bench** để chuẩn hóa cả 3 pha trên cùng một tập dữ liệu (**Novel** và **Medical**) và 4 nhóm câu hỏi tăng dần độ khó (*Fact Retrieval*, *Complex Reasoning*, *Contextual Summarization*, *Creative Generation*):
  1. **Graph Construction:** Trích xuất thực thể, quan hệ hoặc cây tóm tắt; đo chất lượng cấu trúc bằng số đỉnh, số cạnh, bậc trung bình và hệ số phân cụm.
  2. **Knowledge Retrieval:** Đo **Evidence Recall** và **Context Relevance**.
  3. **Answer Generation:** Đo **Accuracy**, **Faithfulness**, **Evidence Coverage**, **ROUGE-L**, cùng tổng **token** tiêu thụ.
- **Kết luận chính:** Câu hỏi tra cứu đơn giản thì **RAG + rerank** đủ và rẻ hơn; câu hỏi suy luận đa bước thì **GraphRAG thắng rõ** (HippoRAG2 đạt 53,38% vs 42,93% trên Novel; LightRAG đạt 61,32% trên Medical), nhưng chi phí token của GraphRAG dao động từ **×1,1 (HippoRAG2)** lên **×114,7 (LightRAG)** và **×377,0 (MS-GraphRAG global)**.

### 1.2. *From Local to Global: MS-GraphRAG* (arXiv:2404.16130)
- **Quy trình:** Cắt chunk $\rightarrow$ LLM trích thực thể, quan hệ, claims $\rightarrow$ Phân hoạch cộng đồng phân cấp bằng **thuật toán Leiden** $\rightarrow$ Tạo báo cáo tóm tắt cộng đồng bottom-up.
- **Truy vấn:**
  - *Global Search:* Dùng cơ chế **Map-Reduce** duyệt toàn bộ tóm tắt cộng đồng $\rightarrow$ tổng hợp tốt câu hỏi toàn cục nhưng rất đắt (**~331.375 token/câu**, gấp **×377** RAG thường).
  - *Local Search:* Mở rộng lân cận đồ thị từ thực thể gần câu hỏi (**~38.707 token/câu**, **×44**).

### 1.3. *LightRAG: Simple and Fast Retrieval-Augmented Generation* (arXiv:2410.05779)
- **Cải tiến so với MS-GraphRAG:** Loại bỏ bước dựng phân cấp cộng đồng và tóm tắt cộng đồng đắt đỏ khi indexing; hỗ trợ **cập nhật gia tăng (incremental update)** khi thêm tài liệu mới.
- **Dual-Level Retrieval (Truy xuất hai mức):**
  - *Low-level (`local`):* Từ khóa cụ thể, tên riêng $\rightarrow$ tìm trực tiếp trên đỉnh thực thể và lân cận.
  - *High-level (`global`):* Từ khóa chủ đề/khái niệm rộng $\rightarrow$ tìm trên cạnh quan hệ và ngữ cảnh khái quát.
  - *Chế độ `hybrid`:* Kết hợp cả hai mức cùng đoạn văn bản gốc (`chunks`) để cân bằng chi tiết và bức tranh tổng thể.
- **Lưu ý thực tế:** Dù nhẹ ở khâu indexing, khi truy vấn `hybrid` LightRAG kéo ngữ cảnh khá dài nên trong GraphRAG-Bench vẫn tốn trung bình ~100.832 token/câu. Do đó ta cấu hình `top_k=5`, giới hạn token context (`max_total_tokens=12000`) và **chạy thử 5 bài trước** để ước lượng chi phí trước khi dựng đủ 74 bài.

---

## 2. Hướng dẫn chạy module `graph_rag/` trên dữ liệu Nhà Nguyễn

### Bước 1: Cấu hình `.env`
Copy `graph_rag/.env.example` thành `graph_rag/.env` (hoặc dùng chung `rag_baseline/.env`) và điền `BASE_URL`, `API_KEY`, `MODEL_NAME`.

### Bước 2: Chạy thử 5 bài đầu ước chi phí API
```powershell
python -m graph_rag.build_graph `
  --limit-articles 5 `
  --index-dir graph_rag/index_store_sample5 `
  --export-graph graph_rag/index_store_sample5/sample5.graphml `
  --cost-report graph_rag/index_store_sample5/cost_estimate.json `
  --reset
```

### Bước 3: Dựng đồ thị cho toàn bộ 74 bài Wikipedia Nhà Nguyễn
```powershell
python -m graph_rag.build_graph `
  --corpus data/corpus_nha_nguyen/wiki_nha_nguyen.json `
  --index-dir graph_rag/index_store `
  --export-graph artifacts/graph_rag/graph_chunk_entity_relation.graphml `
  --cost-report artifacts/graph_rag/indexing_cost_report.json `
  --reset
```

### Bước 4: Chạy 80 câu hỏi benchmark & bàn giao cho Hưng và Mạnh
```powershell
python -m graph_rag.run_batch `
  --questions data `
  --output artifacts/graph_rag/lightrag_results.json `
  --index-dir graph_rag/index_store `
  --query-mode hybrid `
  --resume
```
Sau khi chạy xong:
- `artifacts/graph_rag/graph_chunk_entity_relation.graphml` được `demo_app` và `graph_analysis.cli` tự động nhận diện với nhãn `[Thật]`.
- `artifacts/graph_rag/lightrag_results.json` được `demo_app` (chế độ Batch Cache) và `evaluation/evaluate.py` (`--system lightrag=artifacts/graph_rag/lightrag_results.json`) đọc trực tiếp.
- Khi bật công tắc **Live** trên `demo_app`, `GraphRAGAdapter` tự gọi `graph_rag.query_graph_rag(question)`.

---

## 3. Kịch bản thuyết trình 5 phút của Cường & Câu hỏi phản biện

1. **0:00 – 1:00:** Đặt vấn đề từ bài *When to use Graphs in RAG* & quy trình 3 pha chuẩn hóa của GraphRAG-Bench.
2. **1:00 – 2:15:** Cơ chế *MS-GraphRAG* (Leiden + Community Summaries + Map-Reduce) và nguyên nhân tốn $\times 377$ token.
3. **2:15 – 3:30:** Cơ chế *LightRAG* (Graph + Vector, Dual-Level Retrieval `local`/`global`/`hybrid`, cập nhật gia tăng) và lý do chọn cho dữ liệu tiếng Việt.
4. **3:30 – 5:00:** Demo cấu trúc module `graph_rag/`, quy trình ước chi phí 5 bài $\rightarrow$ 74 bài, và xuất `.graphml` sang NetworkX/Leiden cho Mạnh.

**Câu hỏi phản biện hay gặp:**
- *Vì sao LightRAG không dùng Leiden khi dựng đồ thị nhưng đồ án vẫn phân tích cộng đồng Leiden?* LightRAG tạo đồ thị thực thể–quan hệ và xuất sang `.graphml`; `graph_analysis` dùng `igraph`/`leidenalg` chạy Leiden trên chính đồ thị đó để khai phá cấu trúc cộng đồng phục vụ phần Data Mining.
- *Tại sao LightRAG vẫn tốn nhiều token lúc truy vấn?* Vì "Light" tối ưu khâu indexing (bỏ tóm tắt cộng đồng), nhưng khi truy vấn `hybrid` vẫn đưa đồng thời thực thể, quan hệ và chunk vào context của LLM nếu không giới hạn `top_k` và `max_total_tokens`.
