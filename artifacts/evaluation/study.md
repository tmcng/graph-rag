# Kiểm tra thực nghiệm trên dữ liệu Nhà Nguyễn

Tái tạo bằng `python -m evaluation.study`. Mỗi câu có trọng số ngang nhau. Chênh lệch tính bằng điểm phần trăm, kèm khoảng bootstrap ghép cặp 95% với 20.000 lần lấy mẫu, seed 42. Các p hai phía dùng 20.000 lần đổi dấu hiệu số theo câu, giả định hai nhãn có thể hoán đổi dưới giả thuyết không. Hiệu chỉnh Holm riêng cho mỗi nhóm phép so sánh cửa sổ, mở rộng nguồn và phân tuyến. Khoảng tin cậy chưa hiệu chỉnh đa kiểm định.

## Bộ gốc · 80 câu

16/194 đoạn bằng chứng nằm ngay đầu bài. Có 0 đoạn không khớp nguồn sau chuẩn hóa. Trung bình 38.4 đơn vị tách theo từ và dấu câu mỗi câu hỏi. Các bảng truy xuất loại câu không có đáp án.

### Phân tuyến

| Phương án | Accuracy | Token/câu | Lượt đồ thị | Δ so với RAG [95%] | Δ so với LightRAG [95%] |
|---|---:|---:|---:|---:|---:|
| RAG + rerank | 61.25% | 1,093 | 0 | +0.00 [+0.00, +0.00] | -6.88 [-16.75, +3.50] |
| LightRAG | 68.12% | 10,936 | 80 | +6.88 [-3.50, +16.75] | +0.00 [+0.00, +0.00] |
| Từ khóa | 72.38% | 5,485 | 35 | +11.12 [+5.25, +17.38] | +4.25 [-3.50, +12.38] |
| TF-IDF + Ridge | 69.38% | 8,999 | 64 | +8.12 [-1.87, +17.62] | +1.25 [-1.25, +4.38] |

Trần khi biết trước điểm hai hệ thống là 80.62%. Sai số tuyệt đối trung bình khi dự báo lợi ích của đồ thị là 0.340 với Ridge và 0.319 khi luôn dự báo 0.

Từ khóa đã được thiết kế trên bộ gốc. Ridge dự đoán ngoài mẫu qua 5 phần phân tầng theo loại câu. Khoảng bootstrap giữ nguyên dự đoán, không đo độ biến động do huấn luyện lại. Bộ gốc dùng nhiều model sinh.

### Độ nhạy khi đổi bằng chứng

| Hệ thống | Chọn đoạn | Số câu | Ký tự TB | Khớp từ | Ghép sai | Cụm 5 từ | Ghép sai |
|---|---|---:|---:|---:|---:|---:|---:|
| RAG + rerank | 600 đầu | 72 | 2,075 | 54.81% | 2.20% | 36.37% | 0.25% |
| RAG + rerank | 600 theo câu hỏi | 72 | 2,075 | 54.81% | 2.20% | 36.37% | 0.25% |
| RAG + rerank | Trọn đoạn | 72 | 2,075 | 54.81% | 2.20% | 36.37% | 0.25% |
| LightRAG | 600 đầu | 72 | 2,677 | 41.46% | 6.79% | 11.10% | 0.50% |
| LightRAG | 600 theo câu hỏi | 72 | 2,677 | 45.67% | 5.78% | 14.12% | 0.27% |
| LightRAG | Trọn đoạn | 72 | 16,156 | 97.92% | 89.78% | 22.18% | 1.35% |

Chỉ dùng tối đa 5 đoạn đầu. Ghép sai lấy trung bình trên tất cả câu khác cùng loại, có thể trùng chủ đề. Tỷ lệ cụm 5 từ mô tả trùng lặp văn bản. Các phép đo này không đánh giá trực tiếp tính đúng của câu trả lời.

- RAG + rerank · cửa sổ trừ phần đầu ở 600 ký tự, độ phủ cụm 5 từ +0.00 [+0.00, +0.00], p Holm = 1.0000.
- LightRAG · cửa sổ trừ phần đầu ở 600 ký tự, độ phủ cụm 5 từ +3.02 [+0.34, +6.19], p Holm = 0.1686.

### Dấu vết từng bằng chứng

| Hệ thống | Vị trí | Vắng bài nguồn | Có nguồn, thiếu trích đoạn | Sau đoạn 5 | Bị cắt | Còn nguyên |
|---|---|---:|---:|---:|---:|---:|
| RAG + rerank | Đầu bài | 6 | 7 | 0 | 0 | 3 |
| RAG + rerank | Trong bài | 58 | 78 | 0 | 0 | 42 |
| RAG + rerank | Tất cả | 64 | 85 | 0 | 0 | 45 |
| LightRAG | Đầu bài | 11 | 1 | 0 | 0 | 4 |
| LightRAG | Trong bài | 108 | 36 | 3 | 21 | 10 |
| LightRAG | Tất cả | 119 | 37 | 3 | 21 | 14 |

Đếm theo trích dẫn, không theo câu. Tìm chuỗi sau chuẩn hóa trong từng đoạn. Một phần trích dẫn vẫn có thể đủ để trả lời. [Chi tiết theo ID](evidence_trace.csv).

### Đề xuất thêm hai tiêu đề

| Đầu vào | Recall ban đầu | Nhiều thực thể | Mạng thực thể | Δ mạng trừ nhiều thực thể [95%] | p Holm |
|---|---:|---:|---:|---:|---:|
| RAG + rerank | 69.44% | 71.41% | 77.43% | +6.02 [+1.62, +11.00] | 0.0391 |
| LightRAG | 34.72% | 39.35% | 48.84% | +9.49 [+4.86, +14.93] | 0.0008 |

Đây là Recall tiêu đề trong danh sách ứng viên. Việc đọc thêm văn bản, xếp hạng lại và sinh câu trả lời chưa nằm trong thử nghiệm mở rộng này.

## Bộ câu hỏi mới · 30 câu

39/39 đoạn bằng chứng nằm ngay đầu bài. Có 0 đoạn không khớp nguồn sau chuẩn hóa. Trung bình 17.4 đơn vị tách theo từ và dấu câu mỗi câu hỏi. Các bảng truy xuất loại câu không có đáp án.

### Phân tuyến

| Phương án | Accuracy | Token/câu | Lượt đồ thị | Δ so với RAG [95%] | Δ so với LightRAG [95%] |
|---|---:|---:|---:|---:|---:|
| RAG + rerank | 46.67% | 892 | 0 | +0.00 [+0.00, +0.00] | -10.00 [-25.00, +5.00] |
| LightRAG | 56.67% | 10,777 | 30 | +10.00 [-5.00, +25.00] | +0.00 [+0.00, +0.00] |
| Từ khóa | 50.00% | 4,156 | 10 | +3.33 [-3.33, +11.67] | -6.67 [-20.00, +6.67] |
| TF-IDF + Ridge | 56.67% | 9,835 | 27 | +10.00 [-5.00, +25.00] | +0.00 [+0.00, +0.00] |

Trần khi biết trước điểm hai hệ thống là 65.00%. Sai số tuyệt đối trung bình khi dự báo lợi ích của đồ thị là 0.293 với Ridge và 0.267 khi luôn dự báo 0.

Đối chiếu chính đã chọn trước là từ khóa trừ RAG. Có 2 câu tăng và 1 câu giảm, p = 0.7478, p Holm = 1.0000. Hai quy tắc đã được lưu trước khi chạy. Cả hai pipeline dùng Gemini 3.5 Flash Lite với cách dựng prompt riêng. Điểm trong bảng do cùng model chấm. Xem [đối chiếu nhị phân với một người chấm](human/summary.json).

### Độ nhạy khi đổi bằng chứng

| Hệ thống | Chọn đoạn | Số câu | Ký tự TB | Khớp từ | Ghép sai | Cụm 5 từ | Ghép sai |
|---|---|---:|---:|---:|---:|---:|---:|
| RAG + rerank | 600 đầu | 27 | 1,814 | 46.30% | 1.08% | 22.36% | 0.02% |
| RAG + rerank | 600 theo câu hỏi | 27 | 1,814 | 46.30% | 1.08% | 22.36% | 0.02% |
| RAG + rerank | Trọn đoạn | 27 | 1,814 | 46.30% | 1.08% | 22.36% | 0.02% |
| LightRAG | 600 đầu | 27 | 2,978 | 61.11% | 15.74% | 41.82% | 1.88% |
| LightRAG | 600 theo câu hỏi | 27 | 2,978 | 62.96% | 11.73% | 29.05% | 1.38% |
| LightRAG | Trọn đoạn | 27 | 17,149 | 100.00% | 96.06% | 42.31% | 1.99% |

Chỉ dùng tối đa 5 đoạn đầu. Ghép sai lấy trung bình trên tất cả câu khác cùng loại, có thể trùng chủ đề. Tỷ lệ cụm 5 từ mô tả trùng lặp văn bản. Các phép đo này không đánh giá trực tiếp tính đúng của câu trả lời.

- RAG + rerank · cửa sổ trừ phần đầu ở 600 ký tự, độ phủ cụm 5 từ +0.00 [+0.00, +0.00], p Holm = 1.0000.
- LightRAG · cửa sổ trừ phần đầu ở 600 ký tự, độ phủ cụm 5 từ -12.77 [-25.97, -1.86], p Holm = 0.1848.

### Dấu vết từng bằng chứng

| Hệ thống | Vị trí | Vắng bài nguồn | Có nguồn, thiếu trích đoạn | Sau đoạn 5 | Bị cắt | Còn nguyên |
|---|---|---:|---:|---:|---:|---:|
| RAG + rerank | Đầu bài | 11 | 21 | 0 | 0 | 7 |
| RAG + rerank | Trong bài | 0 | 0 | 0 | 0 | 0 |
| RAG + rerank | Tất cả | 11 | 21 | 0 | 0 | 7 |
| LightRAG | Đầu bài | 19 | 7 | 0 | 0 | 13 |
| LightRAG | Trong bài | 0 | 0 | 0 | 0 | 0 |
| LightRAG | Tất cả | 19 | 7 | 0 | 0 | 13 |

Đếm theo trích dẫn, không theo câu. Tìm chuỗi sau chuẩn hóa trong từng đoạn. Một phần trích dẫn vẫn có thể đủ để trả lời. [Chi tiết theo ID](evidence_trace.csv).

### Đề xuất thêm hai tiêu đề

| Đầu vào | Recall ban đầu | Nhiều thực thể | Mạng thực thể | Δ mạng trừ nhiều thực thể [95%] | p Holm |
|---|---:|---:|---:|---:|---:|
| RAG + rerank | 75.93% | 75.93% | 79.63% | +3.70 [+0.00, +9.26] | 1.0000 |
| LightRAG | 61.11% | 61.11% | 64.81% | +3.70 [+0.00, +11.11] | 1.0000 |

Đây là Recall tiêu đề trong danh sách ứng viên. Việc đọc thêm văn bản, xếp hạng lại và sinh câu trả lời chưa nằm trong thử nghiệm mở rộng này.
