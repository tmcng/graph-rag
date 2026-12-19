# Khi nào đồ thị giúp trả lời câu hỏi lịch sử Việt Nam?

**Nhóm 10 · Data Mining · UET**  
Phân tích trên 74 bài về triều Nguyễn, 80 câu hỏi gốc và 30 câu kiểm tra mới. Các mục 1–4 sử dụng [đợt đánh giá gốc](../artifacts/evaluation/eval_report.json), chấm bằng Gemini 3.5 Flash Lite. Các phép đo ngoại tuyến dùng chung tập câu hỏi.

**Kết luận chính.** Ở bộ câu hỏi mới, LightRAG có điểm trung bình cao hơn RAG 10 điểm phần trăm và dùng khoảng 12,1 lần số token truy vấn. Khoảng 95% của chênh lệch còn chứa 0. Kết quả nổi bật về khai phá là có thể khai thác những thực thể xuất hiện ở nhiều bài để gợi ý nguồn bị bỏ sót, và có thể phát hiện một thước đo truy xuất bị ảnh hưởng mạnh bởi độ dài ngữ cảnh thông qua phép ghép sai có chủ đích.

[Thiết kế và giả định](thiet_ke_thi_nghiem.md) · [Bảng kết quả và kiểm định](../artifacts/evaluation/study.md) · [Notebook đã chạy](../notebooks/experiment_lab.ipynb)

## Tiền xử lý và phân cụm trước khi đánh giá truy xuất

Cả 74 bài được giữ lại sau kiểm tra thiếu dữ liệu và trùng lặp. Chuẩn hóa Unicode, chữ thường và khoảng trắng, giữ dấu tiếng Việt và năm tháng. Lọc các đặc trưng quá hiếm hoặc quá phổ biến đưa số chiều TF-IDF từ 125.153 xuống 40.943. Phần này chỉ dùng bản sao phân tích.

Trong 23 cấu hình K-Means, Ward và DBSCAN, Ward với 9 cụm cho Silhouette cao nhất trong nhóm gán đủ bài và có ít nhất 3 bài mỗi cụm. Silhouette chỉ đạt 0,0285, cho thấy ranh giới chủ đề yếu. Dù vậy, trên 46 câu gốc cần nhiều nguồn, tỷ lệ cặp nguồn cùng cụm trung bình đạt 56,16%, so với 12,16% khi hoán vị nhãn. Đây là lý do để thử ưu tiên bài cùng cụm khi xếp hạng, đồng thời vẫn giữ ứng viên ngoài cụm. [Cách đo và đối chứng](thiet_ke_thi_nghiem.md#7-tiền-xử-lý-và-phân-cụm-tài-liệu).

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

Quy tắc trong [mining.py](../evaluation/mining.py) chọn LightRAG khi câu hỏi có cụm từ về giải thích, quan hệ, tổng hợp hoặc sáng tác. Đầu vào chỉ là câu hỏi. Mỗi lượt dùng điểm và token của phương pháp được chọn trong hai kết quả đã lưu. Lượng token thấp hơn 49,85% so với luôn dùng LightRAG. Đây là mô phỏng hồi cứu trên tập đã xem. Mục 6 kiểm tra quy tắc sau khi cố định trên 30 câu mới.

### Độ nhạy theo lượt chấm

Mỗi lần lấy mẫu lại 80 ID có hoàn lại, giữ nguyên cặp kết quả của từng ID. Bảng ghi chênh lệch Accuracy của quy tắc so với từng phương pháp, tính bằng điểm phần trăm, kèm khoảng bootstrap 95% từ 20.000 lần lấy mẫu, seed 42.

| Lượt chấm | Accuracy phân tuyến | So với RAG + rerank | So với LightRAG |
|---|---:|---:|---:|
| Gemini 2.5 Flash | 74,63% | +16,25 [9,25 đến 23,81] | +6,00 [−3,13 đến 15,38] |
| Gemini 3.5 Flash Lite | 72,38% | +11,13 [5,25 đến 17,38] | +4,25 [−3,50 đến 12,38] |

Cả hai lượt đều cho thấy phân tuyến đạt điểm cao hơn RAG trên mẫu đã xem. So với LightRAG, cả hai khoảng đều chứa 0 nên chưa thể kết luận phân tuyến chính xác hơn hay tương đương. Mức tiết kiệm token là ước tính từ các lượt chạy đã lưu. Bootstrap không hiệu chỉnh thiên lệch do thiết kế quy tắc sau khi xem dữ liệu.

## 5. Giới hạn và kiểm chứng

### Độ đồng thuận của hai lượt chấm

Đối chiếu theo hệ thống và ID, kiểm tra cùng câu hỏi, đáp án chuẩn, bằng chứng, ngữ cảnh và câu trả lời. Kappa của Cohen dùng trọng số bậc hai trên khoảng cách điểm Accuracy từ 0 đến 1. MAE là trung bình độ lệch tuyệt đối.

| Mẫu | Đồng điểm | MAE | Kappa |
|---|---:|---:|---:|
| RAG + rerank | 49/80 | 0,101 | 0,870 |
| LightRAG | 57/80 | 0,133 | 0,701 |
| Chung | 106/160 | 0,117 | 0,789 |

LightRAG có nhiều lượt đồng điểm hơn, nhưng khi hai lượt chấm bất đồng, mức lệch trung bình trên các câu đó lớn hơn (0,461 so với 0,261). Cả model chấm và cách gom nhóm thay đổi giữa [lần trước](../artifacts/evaluation/eval_summary_gemini_2.5_flash.md) và [lần sau](../artifacts/evaluation/eval_summary.md). Hai lượt chấm cùng họ Gemini kiểm tra độ ổn định. Phần chấm mù bên dưới đối chiếu riêng với một người. Chạy `python -m evaluation.validation` để tái tạo [kết quả chi tiết](../artifacts/evaluation/validation.json).

### Đối chứng cùng model trên 80 cặp

Bộ gốc dùng Gemini 2.5 Flash cho RAG và bốn model cho LightRAG. Đợt mới dùng chung Gemini 3.5 Flash Lite, prompt, nhiệt độ 0 và giới hạn 2.048 token đầu ra. Mỗi lần sinh chỉ nhận một câu hỏi và tối đa 5 đoạn đầu, mỗi đoạn tối đa 600 ký tự. Lượt Gemini 2.5 Flash còn dang dở được lưu riêng và không tham gia thống kê này.

| Cách đánh giá | RAG + rerank | LightRAG | Phân tuyến | LightRAG trừ RAG, khoảng 95% (điểm phần trăm) |
|---|---:|---:|---:|---:|
| Bộ gốc, ngữ cảnh đầy đủ | 61,25% | 68,13% | 72,38% | +6,88 [−3,50 đến +16,75] |
| [Đối chứng, chấm lần đầu](../artifacts/evaluation/paired_gemini-3.5-flash-lite/paired_summary.md) | 71,75% | 43,75% | 61,75% | −28,00 [−37,00 đến −19,13] |
| [Đối chứng, chấm lại với quy tắc từ chối](../artifacts/evaluation/paired_gemini-3.5-flash-lite/strict/paired_summary.md) | 57,75% | 27,63% | 49,00% | −30,13 [−39,88 đến −20,63] |

**Thứ tự xếp hạng thay đổi khi giới hạn ngữ cảnh.** Trong dữ liệu chuyển cho bộ chấm, RAG giữ nguyên văn bản ở 80/80 câu (trung bình 2.088 ký tự). LightRAG thay đổi ở 80/80 câu, giảm từ 18.067 xuống 2.707 ký tự. Lượt mới không đưa riêng các quan hệ đồ thị vào prompt. Mức giảm này cùng thay đổi về model và prompt khiến ta chưa thể quy kết chênh lệch cho riêng phương pháp truy xuất. Số token ở đây chỉ tính khâu sinh. Trong lượt chấm lại, phân tuyến thấp hơn RAG 8,75 điểm phần trăm, khoảng 95% từ −14,50 đến −3,63. Lợi ích quan sát ở bộ gốc phụ thuộc cấu hình.

**Kiểm tra cách chấm.** Ở Q048, RAG từ chối do thiếu ngữ cảnh nhưng lần đầu nhận 1 điểm. Sau khi phát hiện trường hợp này, nhóm chấm lại toàn bộ 160 câu trả lời với lời nhắc bổ sung. Với 72 câu có đáp án, Gemini gắn nhãn từ chối hoàn toàn cho 22 câu RAG và 48 câu LightRAG, trong đó 15 và 16 câu từng được cho điểm dương. Các câu mang nhãn này nhận 0 điểm Accuracy và Evidence Coverage. Điểm ở câu khác cũng có thể thay đổi giữa hai lượt. Cả hai lượt dùng Gemini 3.5 Flash Lite để chấm câu trả lời của chính model này. Nhãn tự động có thể bỏ sót ý đúng một phần, ví dụ Q013 và Q073 của RAG. Cần rà soát [danh sách 70 trường hợp](../artifacts/evaluation/paired_gemini-3.5-flash-lite/strict/review_refusals.csv) trước khi coi đây là kết quả đã xác nhận. Danh sách này có tên hệ thống và điểm máy, chỉ dùng kiểm tra lỗi.

### Phạm vi kết luận

- Xem [quy trình tái tạo](../evaluation/README.md) và [kết quả bootstrap](../artifacts/evaluation/validation.json). Các khoảng tin cậy mô tả biến động khi lấy mẫu lại theo câu, chưa bao gồm bất định do thay đổi model hay lời nhắc chấm.
- Lượt mới dùng cùng miền dữ liệu và có thiên lệch về vị trí bằng chứng. Việc thay đổi model, quy tắc chấm và độ khó đồng thời khiến ta không thể diễn giải chênh lệch giữa hai bộ như tác động riêng của từng yếu tố.

### Kết quả chấm mù của một người

Một người đánh giá hai câu trả lời A/B trên mỗi ID. Đối chiếu theo khóa riêng của từng phiếu. Danh sách sai do người chấm cung cấp dùng quy tắc **đúng một phần tính là đúng**. Chỉ lưu được nhãn 0/1, không thể tách đúng hoàn toàn với đúng một phần. Các tỷ lệ này khác thang Accuracy có điểm lẻ của các bảng khác.

| Phiếu | RAG đúng | LightRAG đúng | Chỉ RAG đúng | Chỉ LightRAG đúng | Cả hai đúng | Cả hai sai | p McNemar |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gốc, 4 câu mỗi nhóm | 14/20 (70%) | 17/20 (85%) | 2 | 5 | 12 | 1 | 0,453 |
| Bộ mới | 15/30 (50%) | 18/30 (60%) | 2 | 5 | 13 | 10 | 0,453 |
| Gộp để mô tả | 29/50 (58%) | 35/50 (70%) | 4 | 10 | 25 | 11 | 0,180 |

LightRAG cao hơn 12 điểm phần trăm trên mẫu gộp. Kiểm định McNemar chính xác hai phía chỉ dựa vào 14 cặp bất đồng, chưa đủ bằng chứng khẳng định ưu thế ở mức 5%. Phiếu gốc lấy mẫu đều theo nhóm, khác cơ cấu 80 câu. Hai bộ cũng khác cấu hình sinh và cách chấm, nên ưu tiên đọc từng hàng. Không suy rộng 50 câu thành toàn bộ 110 câu.

| Phiếu | Đồng thuận với Gemini 3.5 Flash Lite | Kappa Cohen nhị phân |
|---|---:|---:|
| Gốc | 37/40 | 0,756 |
| Bộ mới | 56/60 | 0,863 |
| Gộp | 93/100 | 0,841 |

Quy đổi mọi điểm Gemini lớn hơn 0 thành đúng để giữ cả điểm một phần. Trong 7 lượt bất đồng, người chấm đều đánh sai. Gemini cho 0,5 ở 6 lượt và 1 ở Q019 của RAG. Q019 là câu duy nhất bất đồng trên cả hai hệ thống. Nếu dùng ngưỡng Gemini từ 0,5, Q036 của RAG (0,3) đổi nhãn, đồng thuận còn 92/100 và Kappa 0,820. Đây là đồng thuận người–máy, chưa đo được độ đồng thuận giữa nhiều người. Phiếu 20 câu đối chiếu với bộ gốc, không dùng thay cho hai lượt đối chứng cắt ngắn.

[Dữ liệu đã giải mã](../artifacts/evaluation/human/scores.csv) · [Kết quả chi tiết](../artifacts/evaluation/human/summary.json) · [Danh sách ID sai](../artifacts/evaluation/human/wrong_ids.json)

## 6. Kiểm tra trên 30 câu mới

Cả hai pipeline đã chạy đủ 30 câu bằng Gemini 3.5 Flash Lite, giữ cách truy xuất và dựng prompt riêng. Không có câu bị loại. Cả hai phương án phân tuyến đã lưu [dự đoán trước khi chạy](../artifacts/evaluation/holdout/protocol.json). Mỗi câu được chạy qua cả hai nhánh để đo chênh lệch. Token trong bảng lấy theo nhánh được chọn. Tổng tiêu hao thực tế cho sinh và truy vấn cả hai bên là 350.088 token theo bộ đếm của dự án, chưa gồm chấm điểm.

| Phương án | Accuracy | Token TB | Lượt đồ thị | Chênh lệch với RAG và khoảng 95% (điểm phần trăm) |
|---|---:|---:|---:|---:|
| RAG + rerank | 46,67% | 892 | 0 | Mốc |
| LightRAG | 56,67% | 10.777 | 30 | +10,00 [−5,00 đến +25,00] |
| Từ khóa | 50,00% | 4.156 | 10 | +3,33 [−3,33 đến +11,67] |
| TF-IDF + Ridge | 56,67% | 9.835 | 27 | +10,00 [−5,00 đến +25,00] |

**Giả thuyết chính** là quy tắc từ khóa cải thiện Accuracy so với luôn dùng RAG. Trong 10 câu chuyển nhánh, điểm tăng ở H005 và H020, giảm ở H026 và giữ nguyên ở 7 câu. Kiểm định đổi dấu hai phía cho p = 0,748. Quy tắc giảm 61,44% token so với luôn dùng LightRAG nhưng điểm quan sát thấp hơn 6,67 điểm phần trăm. Chưa chứng minh được cải thiện Accuracy hay bảo toàn chất lượng.

**Mô hình học từ dữ liệu.** Ridge dùng TF-IDF của câu hỏi để dự báo chênh lệch điểm giữa hai hệ thống. Trên bộ mới, Ridge chỉ chọn RAG ở H006, H019 và H028. Cả ba đều hòa điểm nên Ridge đạt cùng điểm với LightRAG và giảm 8,75% token. Sai số dự báo trung bình tuyệt đối là 0,293, cao hơn 0,267 khi luôn đoán chênh lệch bằng 0. Không nên triển khai Ridge chỉ vì điểm tổng cao. Nếu biết trước nhánh tốt hơn ở từng câu, trần điểm trên mẫu này là 65%.

![Đánh đổi giữa chất lượng và token trên hai tập](../artifacts/figures/policy_tradeoff.png)

**Giới hạn của bộ kiểm tra.** 39/39 bằng chứng ở đầu bài so với 16/194 trong bộ cũ. Độ dài câu hỏi trung bình giảm từ 38,4 xuống 17,4 đơn vị tách theo khoảng trắng sau chuẩn hóa. Kết quả có giá trị cho 30 câu mới đã đo. Cần lấy mẫu nhiều vị trí trong bài, cân bằng độ dài, bổ sung miền khác và mời người thứ hai chấm độc lập. [Báo cáo chi tiết theo nhóm](../artifacts/evaluation/holdout/summary.md).

## 7. Kiểm định phép đo và khai phá mạng thực thể

### Khi ghép sai vẫn đạt điểm cao

Giữ nguyên tối đa năm đoạn đầu LightRAG ở độ dài đầy đủ. Trên 72 câu có bằng chứng của bộ gốc, tỷ lệ khớp từ đạt 97,92% khi ghép đúng và **89,78% khi ghép với bằng chứng của các câu khác cùng loại**. Độ phủ cụm năm từ liên tiếp đạt 22,18% và 1,35% tương ứng. Hai thước đo có cách tính khác nhau, nên đối chiếu đúng và sai bên trong từng thước đo. Điểm khớp từ cao có thể do ngữ cảnh dài. Không dùng riêng chỉ số này để kết luận đã tìm đủ bằng chứng.

![Độ nhạy của hai phép đo khi tăng ký tự](../artifacts/figures/context_controls.png)

Trong 194 trích dẫn gốc, cắt 600 ký tự loại mất 21 trích dẫn LightRAG, trong khi 119 trích dẫn đã vắng bài nguồn từ trước. Thử thay phần đầu bằng cửa sổ có điểm liên quan cao nhất ở cùng ngân sách cho mức thay đổi độ phủ cụm từ +3,02 điểm phần trăm ở bộ gốc và −12,77 ở bộ mới. Cả hai p sau hiệu chỉnh Holm đều trên 0,05. Vị trí bằng chứng là một giải thích cần kiểm tra thêm. Chưa thay đổi chính sách cắt đoạn mặc định.

### Dùng mạng bài viết và thực thể để tìm lại nguồn

Từ 480 đoạn và 4.287 thực thể, thu được 7.089 liên kết giữa bài và thực thể. Giảm trọng số thực thể xuất hiện trong nhiều bài rồi chiếu mạng hai phía về độ tương đồng giữa các bài. Dùng tối đa năm đoạn đầu làm đầu vào và đề xuất thêm hai bài. Đối chứng chọn hai bài chưa có chứa nhiều thực thể nhất.

| Đầu vào | Recall ban đầu | Thêm hai bài nhiều thực thể | Thêm hai bài theo mạng | p Holm giữa hai cách thêm |
|---|---:|---:|---:|---:|
| RAG · bộ gốc | 69,44% | 71,41% | 77,43% | 0,0391 |
| LightRAG · bộ gốc | 34,72% | 39,35% | 48,84% | 0,0008 |
| RAG · bộ mới | 75,93% | 75,93% | 79,63% | 1,0000 |
| LightRAG · bộ mới | 61,11% | 61,11% | 64,81% | 1,0000 |

Trên bộ cũ, mạng tìm lại ít nhất một nguồn cho 14 câu RAG và 20 câu LightRAG. Trên bộ mới, mức tăng quan sát nhỏ hơn và chưa chắc chắn. Đây là Recall theo tiêu đề của danh sách ứng viên, khác với Source Hit có thể tính cả trường hợp tên chỉ được nhắc trong văn bản. Chưa đo tác động lên Accuracy sau khi đọc các bài mới.

### Hệ gợi ý tài liệu và khai phá luật kết hợp

Có thể dùng các bài đã tìm thấy để gợi ý hai bài còn thiếu cho câu hỏi đang xét. Phương pháp cosine ở trên là **gợi ý dựa trên nội dung** với thực thể làm đặc trưng của bài. Để so sánh, nhóm dùng **Apriori** tìm những cặp bài thường cùng nhắc đến một thực thể. Cách làm này không cần hồ sơ người dùng.

Ví dụ ở Q013, 15 trong 34 thực thể của bài *Cuộc nổi dậy Lê Văn Khôi* cũng xuất hiện trong bài *Lê Văn Duyệt*. Luật gợi ý bài thứ hai có support 0,350%, confidence 44,12% và lift 10,51. Nhờ luật này, RAG tìm lại đúng nguồn còn thiếu ở vị trí thứ hai. Ở Q021, ưu tiên luật lại đẩy bài *Phong trào Cần Vương* khỏi hai vị trí đầu.

| Đầu vào | Câu còn thiếu nguồn | Recall@2 theo nội dung | Recall@2 ưu tiên luật | NDCG@2 nội dung / luật |
|---|---:|---:|---:|---:|
| RAG · gốc | 37 | 26,80% | 17,57% | 0,283 / 0,159 |
| LightRAG · gốc | 59 | 24,44% | 14,97% | 0,256 / 0,140 |
| RAG · mới | 10 | 20,00% | 10,00% | 0,200 / 0,100 |
| LightRAG · mới | 14 | 7,14% | 0,00% | 0,045 / 0,000 |

Recall@2 ở đây chỉ đo phần nguồn còn thiếu được tìm lại trong hai gợi ý. Mẫu số khác với bảng Recall toàn danh sách phía trên. So sánh trong từng hàng vì hai hệ thống bỏ sót các nguồn khác nhau. **Giữ cosine làm phương án gợi ý chính trong thí nghiệm.** Lift cao cho biết hai bài có liên hệ mạnh trong corpus nhưng chưa đủ để xác định bài nào trả lời đúng câu hỏi. Các kết quả này mang tính khám phá vì cả hai bộ đã được xem trước khi thiết kế luật. [Công thức và quy trình](thiet_ke_thi_nghiem.md#6-gợi-ý-hai-nguồn-bổ-sung) · [Dữ liệu theo câu](../artifacts/evaluation/source_rules.json).

**Đề xuất kỹ thuật.** Giữ RAG làm mốc khi ngân sách thấp. Thử lấy thêm đoạn từ hai bài do mạng đề xuất, đưa qua cùng reranker và giữ nguyên trần token đầu ra của bước chọn ngữ cảnh. So sánh với việc lấy thêm hai bài nhiều thực thể rồi chấm mù. Trước quyết định triển khai cần kiểm tra trên dữ liệu độc lập có cả bằng chứng đầu, giữa và cuối bài.

## 8. Kịch bản trình bày trong ba phút

1. **30 giây.** Đặt câu hỏi về chi phí của đồ thị. Mở bảng ở mục 6, nêu mức tăng 10 điểm phần trăm và khoảng tin cậy chứa 0.
2. **45 giây.** Vào Dashboard → Thí nghiệm, chọn 80 câu gốc và LightRAG. Đổi từ khớp từ sang cụm 5 từ. Giải thích vì sao ghép sai vẫn khớp từ rất cao.
3. **60 giây.** Mở phần gợi ý tài liệu và luật kết hợp, so sánh Q013 và Q021 của RAG. Chỉ ra một trường hợp khôi phục được nguồn và một trường hợp cosine hữu ích hơn.
4. **45 giây.** Chuyển sang 30 câu mới, kéo ngân sách token và giải thích vì sao Ridge hòa LightRAG. Chốt bằng hạn chế về vị trí bằng chứng và kết quả chấm mù của một người.
