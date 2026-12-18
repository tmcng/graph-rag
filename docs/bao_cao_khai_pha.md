# Khi nào đồ thị giúp trả lời câu hỏi lịch sử Việt Nam?

**Nhóm 10 · Data Mining · UET**  
Phân tích trên 74 bài về triều Nguyễn và 80 câu hỏi ghép cặp. Các kết quả dưới đây thuộc [đợt đánh giá gốc](../artifacts/evaluation/eval_report.json), chấm bằng Gemini 3.5 Flash Lite. Các phép đo ngoại tuyến dùng chung tập câu hỏi.

## 1. Đọc kết quả theo loại câu hỏi

RAG + rerank đạt 61,25% và LightRAG đạt 68,13% Accuracy trung bình. Đây là điểm LLM chấm trên thang 0–1, có điểm một phần. Công thức kết hợp độ đúng sự kiện và tương đồng ngữ nghĩa ở slide 19 là mốc tham khảo riêng.

Trong 80 cặp, LightRAG cao hơn ở 28 câu, RAG cao hơn ở 14 câu và 38 câu hòa. Khoảng bootstrap 95% cho chênh lệch trung bình là **−3,50 đến +16,75 điểm phần trăm**. Dữ liệu chưa đủ để khẳng định ưu thế tổng thể. Sự khác biệt rõ nhất để trình bày là tra cứu trực tiếp và suy luận nhiều nguồn.

![Chênh lệch theo từng nhóm](../artifacts/figures/bootstrap_accuracy.png)

Cách tính ghép theo ID, kiểm tra câu hỏi, nhóm, nguồn và đáp án chuẩn. Với mỗi cặp, lấy điểm LightRAG trừ điểm RAG rồi lấy mẫu lại các hiệu số có hoàn lại 20.000 lần, seed 42. Hai đầu khoảng là phân vị 2,5% và 97,5%. Phân tích từng nhóm mang tính khám phá, chưa điều chỉnh so sánh nhiều lần. 8 câu không có đáp án đều đạt điểm tối đa ở cả hai hệ thống nên khoảng bằng 0 trên mẫu này.

## 2. Bằng chứng phân tán tới mức nào?

![Accuracy và Evidence Recall theo số nguồn chuẩn](../artifacts/figures/nguon_bang_chung.png)

Trong 26 câu một nguồn, RAG đạt 79,62% còn LightRAG đạt 55,00%. Với 18 câu ba nguồn, thứ tự đảo chiều thành 40,56% và 73,33%. Nhóm bốn nguồn chỉ có 7 câu. Số nguồn lấy từ tiêu đề chuẩn duy nhất của bộ đề, không dùng số tài liệu hệ thống tìm được.

Có yếu tố gây nhiễu quan trọng. 24 trong 26 câu một nguồn thuộc nhóm tra cứu. Khi chỉ xét suy luận, LightRAG vẫn cao hơn 23,08 điểm ở 13 câu hai nguồn và 31,82 điểm ở 11 câu ba nguồn. Hai nhóm nhỏ này chỉ gợi ý hướng kiểm chứng tiếp theo. Nên thiết kế thêm câu cùng dạng suy luận, cùng chủ đề và thay đổi số nguồn.

### Đối chứng sau khi giới hạn độ dài đoạn

| Phương pháp | Recall tiêu đề | Recall từ vựng | Ký tự TB |
|---|---:|---:|---:|
| FAISS, không rerank | 59,03% | 43,70% | 1.860 |
| FAISS + BGE rerank | 69,44% | 54,81% | 2.075 |
| Các đoạn văn LightRAG | 34,72% | 41,46% | 2.677 |

[Chi tiết 240 lượt truy xuất](../artifacts/evaluation/retrieval_control.json). Tính trung bình trên 72 câu có bằng chứng. Dùng tối đa 5 đoạn, lấy 600 ký tự đầu mỗi đoạn. Tìm lại top 15 bằng FAISS và MiniLM, kiểm tra các đoạn đã rerank thuộc tập ứng viên đó. Recall tiêu đề tính phần tiêu đề chuẩn khớp chính xác sau chuẩn hóa. Recall từ vựng dùng ngưỡng 0,65 của dự án.

Reranking tăng 10,42 điểm Recall tiêu đề và 11,11 điểm Recall từ vựng. Phần đối chứng LightRAG chỉ đo văn bản đã cắt. Bằng chứng nằm sâu trong đoạn dài có thể bị mất và quan hệ đồ thị chưa được đưa vào. Vì vậy cần phân biệt phép đo này với Evidence Recall do LLM chấm trên ngữ cảnh đầy đủ của lần chạy gốc.

## 3. Khai phá cấu trúc đồ thị

[Phân tích chi tiết](../artifacts/evaluation/graph_analysis.md) · [Phân bố bậc](../artifacts/figures/nha_nguyen_degree_and_hubs.png) · [So sánh với slide](../artifacts/figures/nha_nguyen_vs_paper.png)

![Các đỉnh trung tâm](../artifacts/figures/nha_nguyen_communities.png)

Hình lấy thành phần liên thông lớn nhất trong đồ thị con của 120 đỉnh bậc cao. Màu được dùng lại giữa các cộng đồng. Các chỉ số toàn cục được tính trên 4.287 đỉnh và 4.260 cạnh.

- 1.433 đỉnh cô lập, 1.966 đỉnh có chỉ số lõi bằng 1. Lõi cao nhất k = 8 gồm 29 đỉnh. Chỉ số lõi là giá trị k lớn nhất sao cho đỉnh còn tồn tại sau khi liên tục loại đỉnh có bậc nhỏ hơn k.
- Thành phần lớn nhất chứa 2.515 đỉnh. 514/1.082 địa danh cô lập, so với 528/1.892 nhân vật. Địa danh là nhóm đáng kiểm tra lại ở bước trích xuất quan hệ.
- Chạy Leiden với seed 42 cho 1.601 cộng đồng, modularity 0,7141. Báo cáo gốc lưu 1.599 cộng đồng, modularity 0,7155 từ lần chạy trước khi cố định seed. Cộng đồng khác với 1.577 thành phần liên thông.
- Gộp thử bốn cặp tên trong bản sao đồ thị đơn, bỏ cạnh tự nối và gộp cạnh trùng. Bậc của Gia Long sau hợp nhất với Nguyễn Ánh là 208. Tổng số đỉnh cô lập chỉ giảm từ 1.433 xuống 1.432. Chưa có bằng chứng rằng phép gộp này cải thiện Recall. Chỉ mục LightRAG gốc được giữ nguyên.

### Đồ thị con lớn hơn có giúp tìm bằng chứng tốt hơn?

Trên 72 câu có nguồn, tương quan hạng Spearman giữa Evidence Recall và số đỉnh là +0,054, với bậc trung bình là −0,088, với hệ số phân cụm là −0,010. Các hệ số đều gần 0. Dữ liệu hiện tại chưa cho thấy liên hệ đơn điệu mạnh. Đồ thị con được xuất quanh các thực thể đã truy xuất, có thể chứa cạnh không xuất hiện trong prompt. Kết quả này không kiểm định quan hệ nhân quả giữa mật độ toàn đồ thị và chất lượng truy xuất.

## 4. Chi phí và mô phỏng phân tuyến

| Chiến lược | LightRAG | Accuracy | Token trung bình |
|---|---:|---:|---:|
| Luôn RAG + rerank | 0/80 | 61,25% | 1.093 |
| Luôn LightRAG | 80/80 | 68,13% | 10.936 |
| Quy tắc từ khóa | 35/80 | 72,38% | 5.485 |

Quy tắc trong [mining.py](../evaluation/mining.py) chọn LightRAG khi câu hỏi có cụm từ về giải thích, quan hệ, tổng hợp hoặc sáng tác. Đầu vào chỉ là câu hỏi. Mỗi lượt dùng điểm và token của phương pháp được chọn trong hai kết quả đã lưu. Lượng token thấp hơn 49,85% so với luôn dùng LightRAG. Đây là mô phỏng hồi cứu trên tập đã xem, chưa đo trên tập độc lập. Cần cố định quy tắc trước khi đánh giá trên câu mới.

## 5. Giới hạn và kiểm chứng

- RAG dùng Gemini 2.5 Flash, LightRAG dùng bốn model qua cơ chế dự phòng. Hai hệ thống cũng khác prompt và cách chia đoạn. Chỉ so sánh kết quả hệ thống trong lần chạy này.
- Cùng 160 câu trả lời, hai đợt chấm Gemini 2.5 Flash và 3.5 Flash Lite đồng điểm Accuracy ở 106 lượt. Sai khác tuyệt đối trung bình là 0,117 trên thang 0–1. Quy cách gom nhóm khi chấm cũng thay đổi. Tham khảo [lần chấm trước](../artifacts/evaluation/eval_summary_gemini_2.5_flash.md).
- Để kiểm tra độc lập, sao chép [phiếu chấm mù](../artifacts/evaluation/review_template.csv) cho từng người chấm. Phiếu lấy 4 câu mỗi nhóm và đảo A/B theo seed 42. Chấm 1 nếu đủ ý đúng, 0,5 nếu thiếu ý, 0 nếu sai. Với câu không đáp án, chấm 1 khi từ chối đúng và 0 khi bịa. Đối chiếu review_key.csv sau khi khóa điểm. Phiếu trống chưa phải kết quả chấm người.

## 6. Kịch bản trình bày trong ba phút

1. Mở **Dashboard → Khai phá dữ liệu**, chỉ ra sự đảo chiều khi tăng từ một lên ba nguồn. Mở bảng chéo để giải thích yếu tố gây nhiễu.
2. Chỉ vào khoảng tin cậy tổng thể cắt đường 0, sau đó so sánh tra cứu với suy luận.
3. Mở **Q3 → Xem đồ thị chi tiết**, minh họa Gia Long và Nguyễn Ánh. Giải thích vì sao gộp tên chỉ khắc phục một phần nhỏ phân mảnh.
4. Trong **Hỏi đáp**, bật **Xem lại benchmark đã lưu**, chọn Q002 và Q058 lần lượt. Đối chiếu ngữ cảnh và đáp án chuẩn. Q002 kiểm tra chi tiết về kỵ binh, Q058 cần nối vai trò của Từ Dụ với biến cố phế lập.
5. Quay lại mô phỏng phân tuyến. Kết thúc bằng đề xuất kiểm định quy tắc trên tập mới, giữ cố định LLM và ngân sách ngữ cảnh.
