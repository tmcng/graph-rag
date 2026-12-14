# Tài liệu hướng dẫn & chuẩn bị thuyết trình — Đặng Duy Mạnh

Tài liệu này tổng hợp phần lý thuyết cần nắm, hướng dẫn chạy & tích hợp Giai đoạn 2, kịch bản quay video demo dự phòng (Giai đoạn 3) và các câu hỏi phản biện cho vai trò **Phân tích đồ thị (Data Mining) & Demo (Streamlit)**.

---

## 1. Tóm tắt lý thuyết cho bài trình bày (~5 phút)

### 1.1. Phần thống kê đồ thị của bài chính — *When to use Graphs in RAG* (ICLR 2026)

Bài báo đánh giá đồ thị tri thức của các phương pháp GraphRAG bằng 4 chỉ số Data Mining kinh điển (được cài đặt sẵn trong `evaluation/graph_metrics.py` và mở rộng tại `graph_analysis/analyzer.py`):

1. **Số đỉnh ($|V|$) & Số cạnh ($|E|$)**: Đo quy mô thực thể và quan hệ mà LLM trích xuất được từ kho văn bản.
2. **Bậc trung bình (Average Degree)**:
   $$\bar{d} = \frac{2|E|}{|V|}$$
   Cho biết trung bình mỗi thực thể liên kết với bao nhiêu thực thể khác. Đồ thị quá thưa ($\bar{d} < 2$) dễ bị đứt mạch suy luận nhiều bước.
3. **Hệ số phân cụm trung bình (Average Clustering Coefficient)**:
   Đo mức độ "kết nhóm tam giác" xung quanh một đỉnh ($C_i = \frac{2e_i}{k_i(k_i-1)}$). Giá trị cao nghĩa là các thực thể cùng bối cảnh/sự kiện liên kết chéo chặt chẽ với nhau.
4. **Phát hiện cộng đồng Leiden (Leiden Community Detection)**:
   Cải tiến từ thuật toán Louvain (giải quyết nhược điểm cộng đồng bị mất liên thông bên trong của Louvain), tối ưu hàm **Modularity** để gom các thực thể liên quan thành từng cụm chủ đề.

**Kết quả 3 & 4 quan trọng của bài báo (arXiv:2506.05690v3):**
- **HippoRAG2** có đồ thị dày nhất: Bậc TB **8,75** (Novel) / **13,31** (Medical), Hệ số phân cụm **0,657** / **0,497**.
- **LightRAG** có đồ thị thưa hơn nhiều: Bậc TB **2,10** (Novel) / **2,58** (Medical), Hệ số phân cụm **0,212** / **0,139**.
- **Nhận xét Data Mining cần nhấn mạnh khi thuyết trình**: Bài báo ghi nhận đồ thị dày hơn đi cùng với `Evidence Recall` cao hơn (lên tới 87,9–90,9% ở HippoRAG cho câu hỏi khó), **nhưng chưa chứng minh quan hệ nhân quả** — đây chính là góc phân tích nhóm kiểm chứng thêm trên dữ liệu tiếng Việt (chủ đề Nhà Nguyễn).
- **Cái giá của Token**: LightRAG tốn gấp **×114,7** và MS-GraphRAG (global) tốn gấp **×377,0** token so với RAG thường, trong khi **HippoRAG2** chỉ tốn **×1,1** lần.

### 1.2. Cơ chế của *HippoRAG* & *HippoRAG2*

- **Cảm hứng sinh học**: Mô phỏng **trí nhớ dài hạn ở người** (lý thuyết hồi hải mã – tân vỏ não / hippocampal indexing theory):
  - *Neocortex* (lưu trữ chi tiết dài hạn) $\leftrightarrow$ các đoạn văn bản gốc.
  - *Hippocampus* (chỉ mục liên kết ký ức) $\leftrightarrow$ đồ thị tri thức (KG) chứa các bộ ba *(chủ thể, quan hệ, tân ngữ)*.
- **Thuật toán cốt lõi — Personalized PageRank (PPR)**:
  1. Trích xuất các thực thể trọng tâm từ câu hỏi làm **tập hạt giống (seed nodes)**.
  2. Gán xác suất khởi tạo tập trung vào các nút hạt giống này (vector personalization $v$).
  3. Chạy **Personalized PageRank** trên đồ thị tri thức để lan truyền điểm qua nhiều bước nhảy (multi-hop). Những thực thể/đoạn văn nằm trên các đường nối giữa các thực thể trong câu hỏi sẽ nhận điểm PPR cao nhất, giúp nối được thông tin rải rác ở nhiều bài viết khác nhau.
- **Khác biệt HippoRAG $\rightarrow$ HippoRAG2**: HippoRAG2 kết hợp thêm nút đoạn văn (passage nodes) vào đồ thị (tạo cấu trúc dày hơn) và tối ưu bước lọc/liên kết ngữ nghĩa, nhờ đó vừa vượt trội về độ chính xác suy luận đa bước, vừa tránh gọi LLM tóm tắt cộng đồng đắt đỏ như MS-GraphRAG hay LightRAG.

---

## 2. Hướng dẫn chạy & tích hợp (Giai đoạn 1 $\rightarrow$ Giai đoạn 2)

### 2.1. Chạy Demo App ngay (Giai đoạn 1)
```bash
# Chạy Web App Streamlit từ thư mục gốc dự án (Linux/macOS)
.venv/bin/python -m streamlit run demo_app/app.py
```

Trên Windows PowerShell: `.\.venv\Scripts\python.exe -m streamlit run demo_app/app.py`.

Sidebar có mục **Dashboard** để xem kết quả bộ 80 câu hỏi và thống kê thử trực tiếp;
**Hỏi đáp**, **Khám phá đồ thị** và **Phân tích đồ thị** là các trang thao tác riêng.
Kết quả bộ 80 chỉ là dữ liệu minh họa cho đến khi có `artifacts/evaluation/eval_report.json` thật.
Hỏi đáp không tự chạy khi mở trang. Câu hỏi tự do được trả lời ngay; thống kê thử trực tiếp
chỉ công bố sau mỗi 5 câu khác nhau vượt ngưỡng điểm truy xuất top 1 và khớp thực thể đồ thị.

### 2.2. Tích hợp dữ liệu thật khi Cường & Hưng xong (Giai đoạn 2)
1. **Đồ thị thật từ Cường**: Đặt file `.graphml` (ví dụ `graph_chunk_entity_relation.graphml`) vào `artifacts/graph_rag/`. Giao diện Streamlit và CLI sẽ **tự động nhận diện** với nhãn `[Thật]`.
2. **Kết quả batch & đánh giá thật từ Hưng**:
   - Đặt file kết quả đánh giá `eval_report.json` vào `artifacts/evaluation/eval_report.json` (theo đúng script `evaluation/evaluate.py`). Dashboard sẽ tự động chuyển từ dữ liệu mẫu sang dữ liệu thật.
   - Nếu có file batch `artifacts/rag_baseline/*.json` hoặc `artifacts/graph_rag/*.json`, Adapter sẽ tự đọc để trả lời nhanh khi demo.
3. **Tích hợp hàm query trực tiếp của Cường (nếu chạy live)**:
   - Tạo package `graph_rag/__init__.py` cung cấp hàm `query_graph_rag(question: str) -> dict` (trả về `answer`, `contexts`, `entities`, `relations`, `latency_seconds`, `token_usage`), Adapter trong `demo_app/adapters.py` sẽ tự động phát hiện.
4. **Xuất số liệu & bộ 3 hình 300 DPI cho slide/báo cáo bằng 1 lệnh**:
   ```bash
   .venv/bin/python -m graph_analysis.cli \
     --graph artifacts/graph_rag/<ten_file>.graphml \
     --name "LightRAG_Nha_Nguyen"
   ```
   Output tự động lưu tại:
   - `artifacts/figures/kg_communities.png` (Đồ thị cộng đồng Leiden)
   - `artifacts/figures/kg_degree_and_hubs.png` (Phân bố bậc & Top thực thể trung tâm)
   - `artifacts/figures/kg_vs_paper.png` (Đối chiếu bậc TB & clustering với bài báo)
   - `artifacts/evaluation/graph_analysis.json` và `artifacts/evaluation/graph_analysis.md`

---

## 3. Kịch bản quay video demo dự phòng (~3 phút)

Quay màn hình ở độ phân giải 1080p để dự phòng khi thuyết trình mất mạng hoặc hết quota API:

1. **0:00 – 0:30 | Giới thiệu giao diện & cấu hình**:
   - Mở Dashboard, chỉ rõ nhãn dữ liệu minh họa hoặc báo cáo thật; giới thiệu cấu hình ở sidebar.
2. **0:30 – 1:20 | Ca 1 — Câu hỏi tra cứu đơn giản (`fact_retrieval`, mã `Q001`)**:
   - Chọn câu `Q001` (*"Trong bộ Hoàng Việt luật lệ (Luật Gia Long), tổng cộng có bao nhiêu điều luật..."*).
   - Bấm chạy so sánh hai câu trả lời; mở Dashboard để đối chiếu chi phí token của bộ 80 câu $\rightarrow$ minh họa **Kết quả 1 & 4** của bài báo.
3. **1:20 – 2:20 | Ca 2 — Câu hỏi suy luận nhiều bước (`complex_reasoning`, mã `Q013`)**:
   - Chọn câu `Q013` (*"Cuộc nổi dậy của Lê Văn Khôi ở thành Phiên An năm 1833 bắt nguồn trực tiếp từ vụ án liên quan đến vị đại thần nào..."*).
   - Bấm chạy: mở expander đường đi đồ thị (`Lê Văn Duyệt` $\leftrightarrow$ `Minh Mạng` $\leftrightarrow$ `Cuộc nổi dậy Lê Văn Khôi` $\leftrightarrow$ `Thành Phiên An` $\leftrightarrow$ `Thiệu Trị`), phóng to vùng đồ thị highlight màu vàng bên dưới $\rightarrow$ minh họa **Kết quả 2** (GraphRAG nối thông tin đa đoạn).
4. **2:20 – 3:00 | Khám phá Leiden, Personalized PageRank & Bảng điểm**:
   - Chuyển sang **Khám phá đồ thị**: chọn 2 hạt giống (ví dụ `Lê Văn Duyệt` + `Thành Phiên An`) để demo lan truyền Personalized PageRank kiểu HippoRAG.
   - Chuyển sang **Phân tích đồ thị** và **Dashboard**: lướt qua bảng chỉ số đồ thị đối chiếu với bài báo và biểu đồ theo 5 loại câu hỏi.

---

## 4. Câu hỏi phản biện thường gặp & gợi ý trả lời

1. **Vì sao dùng thuật toán Leiden thay vì Louvain?**
   - Louvain có thể tạo ra các cộng đồng bị đứt liên thông nội bộ (disconnected communities). Leiden bổ sung bước tinh chỉnh (refinement phase) đảm bảo mọi cộng đồng đều liên thông tốt và cho modularity ổn định hơn, đây cũng là thuật toán chuẩn được MS-GraphRAG sử dụng.
2. **Personalized PageRank (PPR) trong HippoRAG khác gì PageRank thường?**
   - PageRank thường phân bổ xác suất nhảy ngẫu nhiên đều trên toàn đồ thị, nên luôn ưu tiên các "siêu hub" (như `Nhà Nguyễn`, `Minh Mạng`) bất kể câu hỏi là gì. PPR tập trung toàn bộ vector cá nhân hóa vào các thực thể trích xuất từ câu hỏi, nhờ đó làm nổi bật vùng lân cận ngữ nghĩa liên quan trực tiếp tới câu hỏi.
3. **Tại sao đồ thị dày hơn (bậc TB cao) đi cùng Evidence Recall cao hơn nhưng bài báo lại nói "chưa chứng minh quan hệ nhân quả"?**
   - Vì giữa các phương pháp (HippoRAG2 vs MS-GraphRAG vs LightRAG) không chỉ khác nhau về độ dày đồ thị mà còn khác ở cách trích xuất thực thể, cách biểu diễn đoạn văn (passage nodes) và thuật toán truy xuất (PPR vs community summary). Để chứng minh nhân quả, phải giữ cố định thuật toán truy xuất và chỉ thay đổi độ dày đồ thị.
4. **Khi nào nên chọn RAG thường và khi nào nên chọn GraphRAG trên dữ liệu tiếng Việt?**
   - Với câu hỏi tra cứu sự kiện đơn đoạn (`fact_retrieval`), RAG thường + Reranker đủ chính xác và tiết kiệm token gấp hàng chục tới hàng trăm lần. GraphRAG (hoặc hướng nhẹ token như HippoRAG2) phát huy ưu thế rõ nhất ở câu hỏi suy luận nối nhiều sự kiện/nhân vật (`complex_reasoning`) hoặc tóm tắt tổng hợp (`contextual_summarization`).
