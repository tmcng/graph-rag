# GraphRAG trên dữ liệu lịch sử Nhà Nguyễn · Data Mining

[Phân tích kết quả và kịch bản bảo vệ](docs/bao_cao_khai_pha.md) · [Báo cáo thực nghiệm](artifacts/evaluation/eval_summary.md) · [Đồ thị thật](artifacts/evaluation/graph_analysis.md)

**Phần thực nghiệm mở rộng** · [Kết quả thống kê](artifacts/evaluation/study.md) · [Notebook phân tích](notebooks/experiment_lab.ipynb) · [Hướng dẫn chạy lại](evaluation/README.md)

Trong Dashboard → Thí nghiệm, thử đổi độ dài đoạn, so sánh đề xuất bài theo mạng thực thể và kiểm tra chất lượng phân tuyến theo ngân sách token. Ba phép đo tách riêng độ trùng văn bản, khả năng tìm đúng nguồn và điểm câu trả lời.

Từ thư mục dự án, dùng môi trường Python đã cài requirements.txt.

```powershell
python -m streamlit run demo_app/app.py
```

Dashboard đọc báo cáo đã lưu. Để trình diễn ngoại tuyến, vào Hỏi đáp và bật **Xem lại benchmark đã lưu** trước khi gửi câu hỏi. Chế độ Live có thể gọi API.

### Tái tạo các phân tích ngoại tuyến

```powershell
python -m graph_analysis.cli --graph artifacts/graph_rag/graph_chunk_entity_relation.graphml --prefix nha_nguyen
python -m evaluation.retrieval_control
python -m evaluation.export_research
python -m evaluation.validation
python -m evaluation.clustering
python -m evaluation.study
python -m unittest tests.test_research tests.test_context_precision tests.test_judge_batch
```

Lệnh retrieval_control cần FAISS, chỉ mục Nhà Nguyễn và MiniLM trong cache. Lệnh export_research chỉ cần báo cáo gốc và GraphML, tạo lại bảng dữ liệu, hình và phiếu chấm mẫu. Hãy chấm trên bản sao của phiếu. Các tệp sample_nha_nguyen thuộc đồ thị ví dụ.

### Đối chứng qua API khi có quota

```powershell
python -X utf8 -m evaluation.paired_run --model gemini-3.5-flash-lite --strict
```

Lệnh có thể gọi API nếu chưa có kết quả. Mỗi hệ thống dùng cùng Gemini 3.5 Flash Lite và tối đa 5 đoạn × 600 ký tự đầu mỗi đoạn. Kết quả lưu trong `artifacts/evaluation/paired_gemini-3.5-flash-lite/strict/`. Lượt Gemini 2.5 Flash còn dang dở lưu riêng ở `paired/`. Để đo cả hai pipeline trên 30 câu mới, xem [quy trình holdout](evaluation/README.md). Chỉ dùng `python -m evaluation.study` nếu muốn phân tích dữ liệu đã lưu mà không gọi API.

---

## Module `rag_baseline`

Hệ thống **Baseline RAG** dùng để đối chứng với GraphRAG trong đồ án, triển khai 5 khối:
1. **Chunking**: `RecursiveCharacterTextSplitter` (`chunk_size=600`, `chunk_overlap=100`), giữ metadata tên bài viết.
2. **Embedding & Vector Store**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` cho thực nghiệm Nhà Nguyễn + `FAISS` (`IndexFlatIP` chuẩn hóa L2), tách riêng `build_index()` và `load_index()`.
3. **Reranker**: `BAAI/bge-reranker-v2-m3` (`top_k=15` → `top_n=5`, hỗ trợ bật/tắt `use_rerank`).
4. **LLM chuẩn OpenAI SDK**: Đọc `BASE_URL`, `API_KEY`, `MODEL_NAME` từ `.env` (chạy được với Ollama, OpenAI, Gemini, Groq).
5. **Đo hiệu năng**: Ghi nhận `latency_seconds` (`time.perf_counter()`), `timing_breakdown`, và `token_usage` cho từng câu hỏi.

```text
rag_baseline/
├── data_mock/            # 5 bài Wikipedia mẫu (dễ đổi sang data_real/)
├── index_store/          # Lưu FAISS index (index.faiss, chunks.json, index_meta.json)
├── config.py             # Siêu tham số & đọc cấu hình .env
├── rag_pipeline.py       # Class BaselineRAG (build_index, load_index, warmup, query)
├── run_batch.py          # Chạy đánh giá hàng loạt từ JSON -> xuất file chấm điểm
├── questions_sample.json # Bộ 8 câu hỏi mẫu
├── .env.example          # Mẫu cấu hình LLM
└── requirements.txt
```

---

## 1. Cài đặt thư viện

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 2. Cấu hình file `.env`

Copy file mẫu `rag_baseline/.env.example` thành `rag_baseline/.env` và cấu hình `BASE_URL`, `API_KEY`, `MODEL_NAME`:

**Cách A — Chạy miễn phí trên máy với Ollama:**
```powershell
ollama pull qwen2.5:3b
```
```env
BASE_URL=http://127.0.0.1:11434/v1
API_KEY=ollama
MODEL_NAME=qwen2.5:3b
```

**Cách B — Dùng API cloud (OpenAI / Gemini / Groq):**
```env
# OpenAI
BASE_URL=https://api.openai.com/v1
API_KEY=sk-xxxxxxxxxxxxxxxx
MODEL_NAME=gpt-4o-mini

# Hoặc Groq
# BASE_URL=https://api.groq.com/openai/v1
# API_KEY=gsk_xxxxxxxxxxxxxxxx
# MODEL_NAME=llama-3.3-70b-versatile

# Hoặc Google AI Studio (Gemini)
# BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
# API_KEY=AIzaSyxxxxxxxxxxxxxx
# MODEL_NAME=gemini-2.5-flash
# EMBEDDING_PROVIDER=api
# EMBEDDING_MODEL=gemini-embedding-001
```

---

## 3. Chạy đánh giá hàng loạt (`run_batch.py`) — dành cho Hưng

**Chạy mặc định trên `data_mock/` và `questions_sample.json` (tự build index lần đầu, các lần sau tự load từ `index_store/`):**
```powershell
python rag_baseline/run_batch.py
```

**Đổi sang thư mục dữ liệu thật `data_real/` và file câu hỏi chấm điểm:**
```powershell
python rag_baseline/run_batch.py --data-dir rag_baseline/data_real --questions path/to/questions.json --output rag_baseline/batch_results_real.json --rebuild
```

**Chạy đối chứng tắt Reranker (chỉ dùng FAISS top-5):**
```powershell
python rag_baseline/run_batch.py --no-rerank --output rag_baseline/batch_results_no_rerank.json
```

**Tiếp tục chạy nếu bộ câu hỏi lớn bị gián đoạn giữa chừng (checkpoint lưu sau từng câu):**
```powershell
python rag_baseline/run_batch.py --questions path/to/questions.json --output rag_baseline/batch_results_real.json --resume
```

Kết quả JSON xuất ra gồm `summary` (latency trung bình, tổng/trung bình token) và từng câu trong `results[]` có đủ `answer`, `contexts`, `retrieved_chunks` (kèm `vector_score`, `rerank_score`), `latency_seconds`, `timing_breakdown` và `token_usage`.

---

## 4. Tích hợp vào giao diện Streamlit — dành cho Mạnh

Demo app hiện dùng FAISS index của 74 bài Nhà Nguyễn với embedding
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` chạy cục bộ.
Dựng lại bằng `.venv/Scripts/python.exe scripts/build_nha_nguyen_index.py` trên Windows.
Chế độ upload tài liệu cũng dùng embedding này; GraphRAG chưa có pipeline tạo đồ thị
từ tài liệu upload nên app báo chưa hỗ trợ và không dùng đồ thị mẫu để trả lời cho file đó.
Hai công tắc RAG/GraphRAG mặc định bật khi hỏi đáp trên dữ liệu có sẵn. File tải lên chỉ
được xử lý bởi pipeline đang bật và hỗ trợ định dạng đó; RAG chỉ nhận tài liệu nguồn,
GraphRAG hiện chỉ nhận đồ thị đã dựng sẵn.
Module `rag_baseline` vẫn hỗ trợ cấu hình BGE-m3 độc lập cho thí nghiệm khác.

Gọi `load_index()` một lần trong `@st.cache_resource` để nạp thẳng `index.faiss` và `chunks.json` lên RAM (không embed lại tài liệu), sau đó gọi `rag.query()` trực tiếp cho từng câu hỏi người dùng nhập:

```python
import streamlit as st
from pathlib import Path
from rag_baseline import BaselineRAG
from rag_baseline.config import RAGConfig

@st.cache_resource
def load_baseline_rag():
    cfg = RAGConfig()
    cfg.data_dir = Path("data/corpus_nha_nguyen")
    cfg.embedding_provider = "local"
    cfg.embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    cfg.validate()
    rag = BaselineRAG(cfg)
    rag.load_index()             # Đọc trực tiếp từ rag_baseline/index_store/
    rag.warmup(use_rerank=True)  # Nạp sẵn model để câu đầu tiên phản hồi nhanh
    return rag

rag = load_baseline_rag()
res = rag.query(user_question, use_rerank=True)
# res["answer"], res["contexts"], res["latency_seconds"], res["token_usage"]
```
