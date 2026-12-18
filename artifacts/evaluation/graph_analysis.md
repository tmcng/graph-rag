# Phân tích cấu trúc đồ thị tri thức: `graph_chunk_entity_relation`

## 1. Chỉ số tổng quan (Data Mining)

| Chỉ số | Giá trị |
|---|---:|
| Số đỉnh (Nodes) | 4,287 |
| Số cạnh (Edges) | 4,260 |
| Bậc trung bình (Avg Degree) | 1.9874 |
| Trung vị / P90 / Max bậc | 1.0 / 3.0 / 156 |
| Hệ số phân cụm TB (Avg Clustering) | 0.0579 |
| Mật độ đồ thị (Density) | 0.000464 |
| Đỉnh cô lập | 1,433 (33.43%) |
| Số thành phần liên thông | 1577 |
| Thành phần liên thông lớn nhất | 2515 (58.7%) |
| Thuật toán phát hiện cộng đồng | `leiden` |
| Số cộng đồng | 1601 |
| Modularity | 0.7141 |

## 2. Đối chiếu với bài báo *When to use Graphs in RAG* (ICLR 2026)

| Phương pháp / Bộ dữ liệu | Bậc TB | Hệ số phân cụm TB | Tỉ lệ Token so với RAG |
|---|---:|---:|---:|
| **`graph_chunk_entity_relation` (Tiếng Việt - Nhà Nguyễn)** | **1.99** | **0.058** | — |
| HippoRAG2 (Novel / Medical) | 8.75 / 13.31 | 0.657 / 0.497 | ×1.1 |
| Fast-GraphRAG (Novel / Medical) | 3.19 / 5.50 | 0.324 / 0.347 | ×4.8 |
| LightRAG (Novel / Medical) | 2.10 / 2.58 | 0.212 / 0.139 | ×114.7 |
| HippoRAG (Novel / Medical) | 1.73 / 2.06 | 0.100 / 0.087 | ×8.2 |
| MS-GraphRAG (Novel / Medical) | 1.48 / 1.82 | 0.315 / 0.300 | ×44.0 |

## 3. Các thực thể trung tâm

| Hạng | Theo bậc | Theo PageRank | Theo trung tâm trung gian |
|---:|---|---|---|
| 1 | Pháp (156) | Pháp (0.01691) | Pháp (0.0982) |
| 2 | Minh Mạng (143) | Minh Mạng (0.01382) | Nhà Nguyễn (0.0538) |
| 3 | Gia Long (123) | Bảo Đại (0.01348) | Minh Mạng (0.0435) |
| 4 | Nhà Nguyễn (123) | Nhà Nguyễn (0.01276) | Nguyễn Ánh (0.0344) |
| 5 | Bảo Đại (116) | Gia Long (0.01267) | Bảo Đại (0.0323) |
| 6 | Nguyễn Ánh (105) | Nguyễn Ánh (0.0109) | Tự Đức (0.0305) |
| 7 | Tự Đức (98) | Tự Đức (0.00957) | Gia Long (0.0287) |
| 8 | Phan Thanh Giản (89) | Lê Văn Duyệt (0.00938) | Lê Văn Duyệt (0.025) |
| 9 | Lê Văn Duyệt (85) | Tôn Thất Thuyết (0.00919) | Việt Nam (0.0244) |
| 10 | Tôn Thất Thuyết (77) | Phan Thanh Giản (0.00845) | Tôn Thất Thuyết (0.0217) |

Trung tâm trung gian được ước lượng từ 200 đỉnh, seed 42.

## 4. Mức độ phân mảnh

| Loại thực thể | Tổng | Cô lập | Tỷ lệ trong loại |
|---|---:|---:|---:|
| PERSON | 1892 | 528 | 27.9% |
| LOCATION | 1082 | 514 | 47.5% |
| ORGANIZATION | 562 | 171 | 30.4% |
| DOCUMENT | 365 | 85 | 23.3% |
| EVENT | 166 | 58 | 34.9% |
| CONCEPT | 87 | 36 | 41.4% |
| DYNASTY | 53 | 30 | 56.6% |
| UNKNOWN | 38 | 0 | 0.0% |
| POLICY | 30 | 9 | 30.0% |
| OTHER | 11 | 2 | 18.2% |
| EQUIPMENT | 1 | 0 | 0.0% |

Kích thước thành phần → số thành phần

1 → 1433, 2 → 101, 3 → 33, 4 → 8, 6 → 1, 2515 → 1

Chỉ số lõi k → số đỉnh có chỉ số đó

0 → 1433, 1 → 1966, 2 → 486, 3 → 171, 4 → 114, 5 → 46, 6 → 25, 7 → 17, 8 → 29

Đỉnh cô lập không tham gia đường đi qua cạnh. Truy xuất vector vẫn có thể tìm được nội dung liên quan.
Cộng đồng và thành phần liên thông là hai khái niệm khác nhau. So sánh với bài báo chỉ mang tính mô tả.
