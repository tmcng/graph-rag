# Tài liệu hướng dẫn & chuẩn bị thuyết trình Baseline RAG — Quân

Tài liệu này tổng hợp thiết kế kiến trúc 5 khối của module `rag_baseline/`, các con số thực nghiệm chính thức trên bộ **74 bài Wikipedia Nhà Nguyễn & 80 câu hỏi benchmark** (`eval_report.json`, `retrieval_control.json`), kịch bản trình bày ~3–4 phút và bộ câu hỏi phản biện thường gặp cho vai trò **Baseline RAG (Vector Retrieval + Reranking)**.

---

## 1. Kiến trúc 5 khối của `rag_baseline/`

Module `rag_baseline/` được thiết kế làm **mốc đối chứng chuẩn (Baseline)** để kiểm chứng luận điểm của bài báo *When to use Graphs in RAG* (ICLR 2026, arXiv:2506.05690) trên dữ liệu lịch sử Việt Nam:

1. **Khối 1 — Chia đoạn (`load_and_chunk_documents`)**:
   - Đọc linh hoạt thư mục bất kỳ (`.txt`, `.md`, `.json`), chuyển đổi trong 1 giây từ `data_mock/` (5 bài) sang `data/corpus_nha_nguyen/` (74 bài → **4.080 chunks**).
   - Dùng `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100, keep_separator="end")` giữ dấu câu ở cuối câu và lưu đủ metadata (`title`, `source`, `chunk_index_in_doc`).
   - **Tối ưu ngữ cảnh**: Ghép tiêu đề bài viết vào đầu các chunk giữa bài (`format_chunk_for_retrieval`) khi tạo vector và rerank, khắc phục lỗi các bài Wikipedia dùng đại từ (*"Ông"*, *"Triều đại này"*) bị mất chủ thể.

2. **Khối 2 — Embedding & FAISS Vector Store (`build_index` / `load_index`)**:
   - Hỗ trợ cả **local embedding** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` 384-d cho thực nghiệm Nhà Nguyễn & Demo Streamlit; `BAAI/bge-m3` 1024-d cho thí nghiệm độc lập) lẫn **OpenAI-compatible Embedding API**.
   - Dùng `faiss.IndexFlatIP` trên vector đã chuẩn hóa L2 (tương đương **Cosine Similarity** chính xác 100%). Lưu/đọc bằng `faiss.serialize_index` / `deserialize_index` để an toàn tuyệt đối với đường dẫn có dấu/khoảng trắng trên Windows.
   - **Tách biệt hoàn toàn `build_index()` và `load_index()`**: Giao diện Streamlit (`demo_app`) chỉ cần gọi `load_index()` một lần trong `@st.cache_resource` để nạp thẳng `index.faiss` + `chunks.json` lên RAM mà không bao giờ embed lại tài liệu.

3. **Khối 3 — Reranker (`retrieve` + `rerank`)**:
   - **2-stage retrieval**: FAISS truy xuất nhanh `top_k=15` ứng viên (Bi-Encoder), sau đó `CrossEncoder("BAAI/bge-reranker-v2-m3")` đọc chéo trực tiếp cặp `(câu hỏi, đoạn văn)` để chấm lại điểm và giữ `top_n=5` đoạn tốt nhất.
   - Chuẩn hóa điểm qua hàm **Sigmoid** về `[0, 1]`, bật FP16 trên CUDA giảm ~50% VRAM, có cờ `use_rerank=True/False` để chạy đối chứng trực tiếp.

4. **Khối 4 — Gọi LLM linh hoạt chuẩn OpenAI SDK (`call_llm`)**:
   - Đọc `BASE_URL`, `API_KEY`, `MODEL_NAME` từ `.env` — chạy thống nhất với **Ollama local** (`qwen2.5:3b`/`7b`) lẫn **Gemini AI Studio / OpenAI / Groq** chỉ bằng việc sửa 3 dòng `.env`.
   - Hỗ trợ truyền lịch sử hội thoại `history` và nạp đoạn mở bài `_overview_lead` khi người dùng hỏi giới thiệu nhân vật/triều đại trên giao diện chat Streamlit.

5. **Khối 5 — Đo hiệu năng & Chi phí (`query` & `run_batch`)**:
   - Bọc toàn bộ `query()` bằng `time.perf_counter()`, tách riêng `retrieval_seconds`, `rerank_seconds`, `llm_seconds` và tách thời gian nạp model cold-start qua `warmup()`.
   - Đọc trực tiếp `response.usage` (và hỗ trợ fallback `prompt_eval_count` / `eval_count` của Ollama). Lưu checkpoint atomic sau từng câu hỏi để hỗ trợ `--resume`.

---

## 2. Kết quả thực nghiệm chính thức (trên 80 câu Nhà Nguyễn)

Nguồn: [eval_summary.md](../artifacts/evaluation/eval_summary.md), [retrieval_control.json](../artifacts/evaluation/retrieval_control.json) và [bao_cao_khai_pha.md](bao_cao_khai_pha.md).

### 2.1. Bằng chứng hiệu quả của Reranker (đối chứng 240 lượt truy xuất — 72 câu có bằng chứng)

| Phương pháp (tối đa 5 đoạn × 600 ký tự đầu) | Recall tiêu đề | Recall từ vựng | Ký tự TB |
|---|---:|---:|---:|
| FAISS không Rerank | 59,03% | 43,70% | 1.860 |
| **FAISS + BGE Reranker (`bge-reranker-v2-m3`)** | **69,44% (+10,42 đpt)** | **54,81% (+11,11 đpt)** | **2.075** |

→ Bước Reranker mang lại bước nhảy rõ rệt (**+10,42 đpt Recall tiêu đề** và **+11,11 đpt Recall từ vựng**) mà không cần dựng đồ thị tri thức tốn kém.

### 2.2. Đối chiếu Baseline RAG (`rag_rerank`) vs. GraphRAG (`lightrag`) trên 80 câu

| Chỉ số | `rag_rerank` (Baseline RAG) | `lightrag` (GraphRAG) | Nhận xét |
|---|---:|---:|---|
| **Accuracy tổng thể (LLM Judge)** | 61,3% | **68,1%** | Bootstrap 95%: `−3,50` đến `+16,75 đpt` |
| **Fact Retrieval (24 câu)** | **81,2%** | 56,2% | **RAG thắng áp đảo (+25,0 đpt)** |
| **Complex Reasoning (24 câu)** | 47,9% | **75,0%** | LightRAG thắng (+27,1 đpt) |
| **Contextual Summarization (12 câu)** | 64,2% | **73,3%** | LightRAG nhỉnh hơn (+9,2 đpt) |
| **Creative Generation (12 câu)** | 19,2% | **51,7%** | LightRAG thắng (+32,5 đpt) |
| **Unanswerable (8 câu)** | **100,0%** | **100,0%** | Cả hai đều từ chối tốt, không bịa đặt |
| **Faithfulness (Trung thực)** | **88,8%** | 82,2% | RAG ít bị nhiễu hơn |
| **Context Precision / Noise Ratio** | **42,8% / 57,2%** | 27,2% / 72,8% | Ngữ cảnh RAG gọn, ít đoạn thừa hơn |
| **Token TB / câu (80 câu)** | **1.092,8** | 10.935,8 | **RAG rẻ hơn ~10×** (87.421 vs 874.860) |
| **Chi phí ước tính / câu** | **\$0,000252** | \$0,001371 | **RAG rẻ hơn ~5,4×**, indexing **0 LLM calls** |

### 2.3. Hiện tượng đảo chiều theo số nguồn chứa bằng chứng
- **Câu 1 nguồn (26 câu)**: RAG đạt **79,62%** vs LightRAG **55,00%** (RAG thắng rõ ở tra cứu trực tiếp).
- **Câu 3 nguồn (18 câu)**: Thứ tự đảo chiều thành RAG **40,56%** vs LightRAG **73,33%** (khi bằng chứng nằm rải rác trên nhiều bài Wikipedia, top-5 vector khó gom đủ mảnh ghép cùng lúc).
- **Ý nghĩa ứng dụng (Phân tuyến Hybrid)**: Nếu chỉ định tuyến 35/80 câu dạng giải thích/quan hệ/tổng hợp sang LightRAG và giữ 45/80 câu còn lại cho `rag_rerank`, mô phỏng đạt **72,38% Accuracy** mà giảm **49,85% token** so với luôn dùng LightRAG.

---

## 3. Kịch bản thuyết trình của Quân (~3–4 phút)

1. **0:00 – 1:00 | Kiến trúc 5 khối Baseline RAG**:
   - Trình bày ngắn gọn luồng `Chunking (600/100 + ghép tiêu đề) → MiniLM + FAISS (tách build/load) → Reranker BGE-v2-m3 (top 15 → top 5) → LLM OpenAI-compatible → Đo latency & token`.
   - Nhấn mạnh việc tách `build_index()` / `load_index()` giúp ứng dụng Streamlit nạp ngay 4.080 chunks từ ổ cứng trong tích tắc.
2. **1:00 – 2:15 | Vai trò của Reranker & Thế mạnh của Baseline RAG**:
   - Dẫn bảng đối chứng 240 lượt (`retrieval_control.json`): Reranker tăng **+10,42 đpt Recall tiêu đề** và **+11,11 đpt Recall từ vựng**.
   - Dẫn ví dụ **Q002** (tổ chức quân kỵ binh thời Minh Mạng): RAG truy xuất đúng đoạn văn chi tiết và trả lời chính xác, trong khi LightRAG từ chối trả lời — minh họa cho **81,2% Accuracy** ở nhóm `fact_retrieval` và **Context Precision 42,8%** (cao hơn `27,2%` của LightRAG).
3. **2:15 – 3:30 | Điểm giới hạn của RAG & Bài toán đánh đổi chi phí**:
   - Dẫn ví dụ **Q058** (vai trò Từ Dụ trong biến cố phế lập nhiều đời vua): bằng chứng phân tán ở nhiều bài nên RAG chỉ lấy được top-5 rời rạc và bỏ sót mối liên hệ (giải thích vì sao RAG giảm từ `79,6%` ở câu 1 nguồn xuống `40,6%` ở câu 3 nguồn).
   - Chốt đánh đổi: Baseline RAG chỉ tốn **~1.093 token/câu** (bằng **1/10** LightRAG) và **0 token dựng chỉ mục**, là lựa chọn tối ưu cho câu hỏi tra cứu trực tiếp và là nền tảng kết hợp phân tuyến với GraphRAG.

---

## 4. Câu hỏi phản biện thường gặp & Gợi ý trả lời

1. **Tại sao chọn `chunk_size=600`, `chunk_overlap=100` và ghép tiêu đề bài viết?**
   - 600 ký tự (~120–150 từ tiếng Việt) đủ trọn một ý lịch sử mà không làm loãng vector embedding; overlap 100 ký tự tránh cắt đứt tên nhân vật/mốc năm ở ranh giới đoạn. Ghép tiêu đề bài viết vào các đoạn giữa bài giải quyết vấn đề đại từ (*"Ông"*, *"Nhà vua"*) vốn rất phổ biến trên Wikipedia.
2. **Tại sao dùng FAISS thay vì ChromaDB, và vì sao dùng `IndexFlatIP`?**
   - FAISS nhẹ, ổn định trên Windows, tìm kiếm chính xác (exact search) trong ~15–20ms trên 4.080 chunks mà không cần server database. Khi vector đã chuẩn hóa L2 (`normalize_embeddings=True`), tích vô hướng `IndexFlatIP` tương đương toán học với **Cosine Similarity** và chạy nhanh hơn.
3. **Tại sao phải có thêm bước Reranker `BAAI/bge-reranker-v2-m3` thay vì lấy thẳng top-5 từ FAISS?**
   - Mô hình Embedding (Bi-Encoder) mã hóa câu hỏi và văn bản độc lập nên nhanh nhưng bỏ qua tương tác chi tiết giữa từng từ khóa (tên riêng, năm lịch sử). Reranker (Cross-Encoder) đọc đồng thời cặp `(câu hỏi, đoạn văn)` trên 15 ứng viên tốt nhất, giúp đẩy **Recall tiêu đề tăng +10,42 đpt** và **Recall từ vựng tăng +11,11 đpt** mà chỉ tốn thêm ~0,25s/câu.
4. **Vì sao trong báo cáo chính, Baseline RAG dùng `gemini-2.5-flash` còn LightRAG dùng nhiều model dự phòng?**
   - Do giới hạn quota ngày của gói miễn phí Google AI Studio (LightRAG tốn gấp ~10× token mỗi câu nên phải xoay vòng model dự phòng). Nhóm đã chủ động ghi nhận rõ giới hạn này trong báo cáo (`bao_cao_khai_pha.md` mục 5) và thiết kế thêm 2 kiểm chứng tách biệt: `retrieval_control.py` (cố định độ dài ngữ cảnh 5×600 ký tự) và `paired_run.py` (cố định cùng 1 LLM sinh câu trả lời).
5. **Nếu dữ liệu tăng từ 74 bài lên 10.000 bài, Baseline RAG có còn nhanh không?**
   - Với `IndexFlatIP`, độ phức tạp tìm kiếm tuyến tính $O(N)$ vẫn chạy dưới 50ms ở mức vài trăm nghìn đoạn; khi lên hàng triệu đoạn có thể chuyển sang `IndexIVFFlat` hoặc `IndexHNSWFlat` ngay trong FAISS mà giữ nguyên toàn bộ kiến trúc 5 khối còn lại.
