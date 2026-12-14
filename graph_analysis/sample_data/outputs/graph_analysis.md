# Phân tích cấu trúc đồ thị tri thức: `Sample_Nha_Nguyen_KG`

## 1. Chỉ số tổng quan (Data Mining)

| Chỉ số | Giá trị |
|---|---:|
| Số đỉnh (Nodes) | 58 |
| Số cạnh (Edges) | 92 |
| Bậc trung bình (Avg Degree) | 3.1724 |
| Trung vị / P90 / Max bậc | 2.5 / 5.6 / 11 |
| Hệ số phân cụm TB (Avg Clustering) | 0.2887 |
| Mật độ đồ thị (Density) | 0.055656 |
| Số thành phần liên thông | 1 |
| Thành phần liên thông lớn nhất | 58 (100.0%) |
| Thuật toán phát hiện cộng đồng | `leiden` |
| Số cộng đồng | 9 |
| Modularity | 0.6001 |

## 2. Đối chiếu với bài báo *When to use Graphs in RAG* (ICLR 2026)

| Phương pháp / Bộ dữ liệu | Bậc TB | Hệ số phân cụm TB | Tỉ lệ Token so với RAG |
|---|---:|---:|---:|
| **`Sample_Nha_Nguyen_KG` (Tiếng Việt - Nhà Nguyễn)** | **3.17** | **0.289** | — |
| HippoRAG2 (Novel / Medical) | 8.75 / 13.31 | 0.657 / 0.497 | ×1.1 |
| Fast-GraphRAG (Novel / Medical) | 3.19 / 5.50 | 0.324 / 0.347 | ×4.8 |
| LightRAG (Novel / Medical) | 2.10 / 2.58 | 0.212 / 0.139 | ×114.7 |
| HippoRAG (Novel / Medical) | 1.73 / 2.06 | 0.100 / 0.087 | ×8.2 |
| MS-GraphRAG (Novel / Medical) | 1.48 / 1.82 | 0.315 / 0.300 | ×44.0 |

## 3. Top 10 thực thể trung tâm (theo Bậc & PageRank)

| Thực thể | Loại | Bậc | Cộng đồng Leiden |
|---|---|---:|---:|
| Tự Đức | `PERSON` | 11 | C0 |
| Minh Mạng | `PERSON` | 10 | C1 |
| Chiến tranh Pháp – Đại Nam | `EVENT` | 7 | C0 |
| Gia Long | `PERSON` | 7 | C7 |
| Nhà Nguyễn | `DYNASTY` | 7 | C1 |
| Thiệu Trị | `PERSON` | 7 | C1 |
| Chiến dịch Nam Kỳ | `EVENT` | 5 | C0 |
| Phong trào Cần Vương | `MOVEMENT` | 5 | C4 |
| Quần thể di tích Cố đô Huế | `LOCATION` | 5 | C2 |
| Cuộc nổi dậy Lê Văn Khôi | `EVENT` | 4 | C6 |
