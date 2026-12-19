# Từ truy xuất đến quyết định chọn hệ thống

Ba biến đích trả lời ba câu hỏi khác nhau. **Recall tiêu đề** cho biết hệ thống đã đưa đúng bài vào danh sách chưa. **Độ phủ cụm từ** cho biết văn bản nào còn lại trong ngữ cảnh. **Accuracy** cho biết câu trả lời khớp đáp án chuẩn đến đâu theo bộ chấm. Một bước tốt lên có thể chưa làm bước sau tốt lên.

Xem [bảng số liệu tái tạo](../artifacts/evaluation/study.md), [notebook](../notebooks/experiment_lab.ipynb) và [cách chạy](../evaluation/README.md).

## 1. Đơn vị quan sát và thiết kế

| Phần | Đơn vị | Dữ liệu có thể dùng | Dữ liệu phải giữ kín |
|---|---|---|---|
| Chọn hệ thống | Một câu hỏi | Văn bản câu hỏi | Đáp án, nhóm, số nguồn, kết quả truy xuất, điểm |
| Chọn vùng văn bản | Một đoạn đã truy xuất | Câu hỏi, đoạn, tần suất từ trên corpus | Bằng chứng và nguồn chuẩn |
| Đề xuất thêm bài | Danh sách tiêu đề của một câu | Thứ hạng truy xuất và liên kết bài–thực thể | Tiêu đề chuẩn và điểm máy |
| Đánh giá | Cặp kết quả cùng ID | Câu trả lời, ngữ cảnh, bằng chứng và đáp án | Tên hệ thống khi chấm mù |

Hai hệ thống cùng trả lời mỗi câu. Lấy trung bình theo câu để tránh một câu có nhiều trích dẫn lấn át các câu còn lại. Khi chẩn đoán vị trí mất bằng chứng, đếm trực tiếp trích dẫn và ghi rõ mẫu số. Ba câu không có đáp án ở bộ mới vẫn tham gia Accuracy. Không gán điểm Recall giả định cho các câu này.

Một lần chạy sinh từ năm đoạn đã cắt và một lần chạy toàn bộ pipeline là hai can thiệp khác nhau. Chỉ so sánh nội bộ từng cấu hình. Đổi đồng thời model, cách dựng prompt, ngữ cảnh và bộ câu hỏi không cho phép quy toàn bộ chênh lệch cho riêng đồ thị.

## 2. Kiểm tra độ tin cậy của phép đo

### Bằng chứng có thực sự đến từ bài đã ghi?

Chuẩn hóa Unicode NFC, chữ thường và dấu câu. Định vị mỗi bằng chứng trong các bài nguồn chuẩn, lấy vị trí khớp đầu tiên. Các đoạn mới đều bắt đầu ở đầu bài. Chúng ưu tiên cách truy xuất phần giới thiệu và không đại diện cho các chi tiết nằm sâu trong tài liệu. Bộ mới cùng miền, do nhóm soạn sau khi quan sát bộ gốc. Đây là phép thử chuyển sang câu mới có thay đổi phân bố.

### Thử ghép sai có chủ đích

Giữ nguyên ngữ cảnh của câu i. Lần lượt thay bằng chứng thật bằng bằng chứng của từng câu j khác i cùng loại. Tính trung bình trong mỗi câu j rồi lấy trung bình trên j và cuối cùng trên i. Chọn cùng loại để giảm khác biệt do độ phức tạp. Câu khác có thể nói về cùng nhân vật, nên mức nền này không phải tỷ lệ dương tính giả tuyệt đối.

- Khớp từ dùng tỷ lệ các từ phân biệt của trích dẫn xuất hiện trong hợp các đoạn. Đạt 65% thì tính là tìm thấy. Văn bản dài dễ chứa nhiều từ phổ biến.
- Độ phủ cụm 5 từ lấy giao giữa các cụm liên tiếp của trích dẫn và các cụm trong từng đoạn, chia cho số cụm phân biệt của trích dẫn. Không ghép xuyên biên đoạn. Đơn vị từ ở đây tách theo khoảng trắng sau chuẩn hóa, có thể là âm tiết tiếng Việt.
- Hai thước đo không đánh giá diễn đạt tương đương, phủ định hay tính đúng lịch sử. Cần xem lại câu trả lời nếu hai chỉ số bất đồng.

### Vị trí thông tin bị mất

Trên bộ gốc, 194 trích dẫn đều tìm thấy trong corpus. Trong các đoạn văn LightRAG trả về, 119 trường hợp vắng bài nguồn và 37 trường hợp có bài nhưng không có trích dẫn trọn vẹn. Ba trích dẫn nằm sau đoạn thứ năm. Có 35 trích dẫn nằm trọn trong năm đoạn đầu. Giữ 600 ký tự đầu mỗi đoạn loại mất 21/35, còn 14. RAG giữ nguyên 45 trích dẫn. Phép đếm này bỏ qua quan hệ, mô tả thực thể và bằng chứng chỉ đúng một phần. Không thể suy từ 14 trích dẫn thành 14 câu đúng.

Dùng các giới hạn 120, 300, 600, 1.200, 2.400, 4.800 ký tự và trọn đoạn. Với mỗi mức giữ nguyên thứ hạng và tối đa năm đoạn. So sánh lấy phần đầu với lấy một cửa sổ liên tục có độ dài bằng nhau, trượt nửa chiều rộng, luôn xét cả cửa sổ cuối. Mỗi từ khác nhau trong câu hỏi đóng góp theo công thức:

```
IDF(t) = ln((N + 1) / (df(t) + 0.5))
score(w) = sum IDF(t) * 2.2 * tf(t,w) / (1.2 + tf(t,w))
```

N là 74 bài, df là số bài chứa từ, tf là số lần xuất hiện trong cửa sổ. Dùng thành phần bão hòa tần suất của BM25. Khi bằng điểm lấy vị trí sớm nhất. Mức 600 khớp giao thức đối chứng đã có, các mức khác chỉ để phân tích độ nhạy. Cửa sổ có thể cắt ngang từ và làm mất ngữ cảnh trước đó.

## 3. Khai phá mạng hai phía

Đối chiếu source_id của từng đỉnh trong GraphML với [480 đoạn và tiêu đề](../artifacts/evaluation/chunk_sources.json). Một bài và một thực thể có một liên kết nếu bất kỳ đoạn nào của bài tạo ra thực thể đó. Gộp liên kết lặp trong cùng bài. Thu được 7.089 liên kết, 944/4.287 thực thể nối từ hai bài trở lên. Có 2.474/2.701 cặp bài chia sẻ ít nhất một thực thể. Chỉ dựa vào việc có chung thực thể sẽ phân biệt rất kém.

Mỗi bài có một vector nhị phân theo thực thể. Nhân mỗi chiều với ln(75/(1 + số bài chứa thực thể)), sau đó chuẩn hóa L2. Độ tương đồng là tích vô hướng giữa hai vector. Thực thể Nhà Nguyễn có trong 55 bài nên có trọng số thấp. Bắt đầu bằng các tiêu đề khác nhau theo thứ tự xuất hiện trong năm đoạn đầu. Điểm ứng viên là tổng tương đồng với mỗi bài đầu vào chia cho thứ hạng bài đầu vào, tính từ 1. Chọn hai bài chưa có điểm cao nhất. Khi hòa, ưu tiên bài nhiều thực thể rồi xếp theo tên. Nếu không có đầu vào thì không đề xuất.

Đối chứng dùng hai bài còn lại chứa nhiều thực thể nhất. Cả hai phía đều có cùng ngân sách đề xuất. Recall tính theo đúng tên bài, không tính trường hợp tên chỉ được nhắc trong văn bản. Đây là mạng đồng xuất hiện suy ra từ nguồn trích xuất. Các cạnh quan hệ ngữ nghĩa của LightRAG chưa tham gia vào bước này.

- **Q021, RAG.** Mạng đề xuất Phong trào Cần Vương nhờ Khởi nghĩa Hương Khê, Cao Thắng, Chiếu Cần Vương và Phan Đình Phùng. Recall tăng từ 2/3 lên 3/3. Đối chứng đề xuất Nhà Nguyễn và Gia Long, không tìm lại bài còn thiếu.
- **Q053, RAG.** Nguồn còn thiếu là Nhà Nguyễn. Mạng chọn Trịnh Hoài Đức và Gia Long, còn đối chứng chọn đúng bài tổng quan. Liên kết đặc thù có thể bỏ qua nguồn khái quát.

Cần kiểm tra tiếp bằng cách lấy đoạn từ các bài vừa đề xuất rồi xếp hạng chung với các đoạn ban đầu dưới cùng ngân sách token. Chưa có căn cứ cộng mức tăng Recall tiêu đề vào Accuracy.

## 4. Phân tuyến như bài toán dự báo lợi ích

Đặt y bằng Accuracy LightRAG trừ Accuracy RAG. Biểu diễn câu hỏi bằng TF-IDF đơn từ và cặp từ liên tiếp, tần suất thô, IDF trơn ln((1+n)/(1+df)) + 1, chuẩn hóa L2. Ridge với hệ số phạt 1, hệ số chặn không phạt, dự báo y. Chọn LightRAG khi dự báo dương. Mục tiêu này coi trọng độ chính xác, chưa phạt chi phí. Bảng đánh giá báo cáo thêm token thực tế của nhánh được chọn.

Trên bộ gốc, dùng năm phần phân tầng theo loại câu và seed 42. Mỗi lần chỉ học từ điển, IDF và hệ số trên bốn phần. Nhóm câu chỉ dùng để chia phần. Các câu cùng chủ đề có thể xuất hiện ở hai phần khác nhau. So sánh MAE với dự báo lợi ích bằng 0 nhằm kiểm tra mô hình có thật sự dự báo được độ lớn của lợi ích hay chỉ thường chọn một bên.

Trước khi chạy 30 câu, lưu [lựa chọn theo ID](../artifacts/evaluation/holdout/protocol.json) của cả quy tắc từ khóa và Ridge học trên 80 câu. So sánh chính là từ khóa trừ RAG. Có 10 quyết định chuyển sang đồ thị, nên chỉ 10 câu có thể đóng góp hiệu số khác 0. Ridge chuyển 27 câu. Không tối ưu ngưỡng trên 30 câu. Trần biết trước điểm chỉ là trung bình điểm cao nhất giữa hai bên theo từng câu. Tiết kiệm token là mô phỏng từ kết quả đã lưu, còn chi phí thí nghiệm thật bao gồm cả hai nhánh.

## 5. Diễn giải thống kê

Mỗi lần bootstrap lấy lại các ID có hoàn lại, giữ nguyên cặp và tính hiệu trung bình. Khoảng 95% dùng phân vị 2,5 và 97,5. Kiểm định đổi dấu dùng trị tuyệt đối của hiệu trung bình, 20.000 mẫu và cộng 1 vào cả tử và mẫu. Áp dụng Holm cho các so sánh cùng họ. Với dự đoán ngoài mẫu trên bộ cũ, huấn luyện chồng lấn giữa các phần và việc xem dữ liệu trước khiến kết quả mang tính khám phá. Các câu có thể phụ thuộc do cùng tài liệu. Khoảng tin cậy theo câu không phản ánh sai số do người chấm, biến động model hay đổi miền.

Đã có [một người chấm mù 50 cặp](bao_cao_khai_pha.md#kết-quả-chấm-mù-của-một-người), gồm 20 câu gốc và toàn bộ 30 câu mới. Gemini 3.5 Flash Lite vừa sinh vừa chấm ở bộ mới. Bộ chấm chỉ nhận các đoạn trong trường contexts, không nhận đầy đủ mô tả thực thể và quan hệ của prompt LightRAG. Đặc biệt thận trọng khi diễn giải Faithfulness và Evidence Recall. Đánh giá chính dựa trên Accuracy so với đáp án chuẩn, kèm phiếu mù để kiểm tra độc lập.

## 6. Gợi ý hai nguồn bổ sung

**Đơn vị dữ liệu.** Mỗi đỉnh thực thể của GraphML tạo một giao dịch. Các mục trong giao dịch là tiêu đề bài chứa thực thể, xác định qua source_id và bảng ánh xạ đoạn sang bài. Gộp các lần lặp của một tiêu đề trong cùng giao dịch. Giữ cả giao dịch chỉ có một bài để tránh thổi phồng tỷ lệ đồng xuất hiện. Không dùng nhãn từ phiếu chấm hay nguồn chuẩn để xây luật.

**Khai phá.** Apriori dừng ở tập hai phần tử vì mỗi luật cần một bài đầu vào và một bài đề xuất. Lọc mục xuất hiện dưới 5 lần trước khi đếm cặp. Có 74 mục đơn và 987 cặp đạt mức tối thiểu 5/4.287 giao dịch. Xét cả hai chiều, giữ confidence từ 0,20 và lift lớn hơn 1, thu được 393 luật. Ngưỡng được chọn cho thí nghiệm thăm dò, không phải bảo đảm ý nghĩa thống kê.

- Support(A → B) = số thực thể chung / 4.287.
- Confidence(A → B) = số thực thể chung / số thực thể của A.
- Lift(A → B) = confidence(A → B) / tỷ lệ thực thể thuộc B.

Confidence là xác suất có B trong giao dịch đã chứa A khi lấy mẫu đều các thực thể. Không thể diễn giải nó thành xác suất người dùng thích B hay B là đáp án đúng. Các bài có ít thực thể có thể tạo lift cao từ rất ít lần đồng xuất hiện.

**Xếp hạng.** Lấy tiêu đề từ tối đa năm đoạn đầu, loại lặp và giữ thứ tự. Loại bài đã có khỏi mọi phương án. Đối chứng chọn theo số thực thể. Hệ gợi ý dựa trên nội dung dùng cosine giữa các vector thực thể có trọng số ở mục 3. Với phương án ưu tiên luật, mỗi bài A ở hạng r đóng góp confidence(A → B) × log₂(lift(A → B)) / r cho B. Cộng theo B, lấy hai điểm cao nhất, phá hòa theo tên. Nếu thiếu vị trí thì điền bằng cosine, bỏ qua bài đã chọn.

**Đánh giá.** Với từng câu còn thiếu nguồn, gọi M là tập nguồn chuẩn chưa xuất hiện trong các tiêu đề ban đầu. Một gợi ý đúng nếu thuộc M. Precision@2 chia số gợi ý đúng cho 2, Recall@2 chia cho số phần tử của M, Hit Rate@2 ghi nhận có ít nhất một gợi ý đúng. NDCG@2 cộng 1/log₂(r+1) cho từng gợi ý đúng rồi chia cho điểm tối đa có thể đạt với M ở hai vị trí. Lấy trung bình theo câu. Các bài ngoài danh sách chuẩn vẫn có thể hữu ích. Kết quả không phải đánh giá người dùng và chưa đo mức tăng Accuracy sau khi sinh lại.

Chạy `python -m evaluation.source_rules` hoặc `python -m evaluation.study`. Xem Dashboard → Thí nghiệm → Gợi ý tài liệu và luật kết hợp. Tệp [source_rules.json](../artifacts/evaluation/source_rules.json) lưu cả luật và danh sách theo câu để kiểm tra từng dự đoán.

## 7. Tiền xử lý và phân cụm tài liệu

**Câu hỏi.** Nếu hai bài viết có đặc trưng từ vựng gần nhau thì chúng có thường được dùng cùng nhau để trả lời một câu hỏi không? Đơn vị phân cụm là bài, khác với phân cộng đồng Leiden trên thực thể ở đồ thị. Hai bài toán có tập đối tượng khác nhau nên không so sánh trực tiếp điểm phân cụm.

**Kiểm tra đầu vào.** 74 bài đều có ID, tiêu đề và văn bản. Không phát hiện ID trùng, tiêu đề trùng hay nội dung trùng hoàn toàn sau chuẩn hóa. Kiểm tra này chưa loại trừ các bài gần trùng. Corpus đã ở dạng NFC. Có 1.421 chuỗi khoảng trắng liên tiếp, bao gồm xuống dòng giữa các đoạn. Bản phân tích chuyển về chữ thường, tách dấu câu, gộp khoảng trắng và giữ dấu tiếng Việt cùng năm tháng. Số ký tự giảm từ 1.520.413 xuống 1.477.861. Không loại bài, không ghi lại chỉ mục.

**Trích chọn đặc trưng.** Dùng một và hai đơn vị liên tiếp sau tách theo khoảng trắng, chưa tách từ ghép tiếng Việt. Trong 125.153 đặc trưng, 84.073 chỉ có ở một bài và 137 có ở trên 85% bài. Giữ 40.943 đặc trưng. Với tần suất dương dùng 1 + ln(tf), IDF trơn của scikit-learn và chuẩn hóa L2. Quy tắc này có thể bỏ tên riêng hiếm nên chỉ dùng để phân cụm. Phân rã ma trận Gram 74 × 74 để bảo toàn khoảng cách Euclid giữa các bài mà không cần chuyển toàn bộ ma trận TF-IDF sang dạng đặc.

**Mô hình.** Thử K-Means với 20 lần khởi tạo và Ward với k từ 2 đến 10. DBSCAN có min_samples = 3, ε lấy từ các phân vị 10%, 25%, 50%, 75%, 90% của khoảng cách tới láng giềng thứ hai, không tính chính bài đó. Đánh giá Silhouette càng cao càng tốt và Davies–Bouldin càng thấp càng tốt. Đối với DBSCAN bỏ nhiễu khi tính chỉ số và báo riêng số bài nhiễu. Inertia chỉ dùng cho K-Means.

| Phương án | Số cụm | Nhiễu | Silhouette | Davies–Bouldin | ARI trung bình |
|---|---:|---:|---:|---:|---:|
| K-Means | 5 | 0 | 0,0179 | 3,866 | 0,240 |
| Ward | 9 | 0 | 0,0285 | 3,192 | 0,620 |
| DBSCAN, ε ≈ 1,1631 | 3 | 57 | 0,0836 | 1,961 | — |

Chọn điểm Silhouette cao nhất trong những cấu hình gán đủ 74 bài và có ít nhất ba bài mỗi cụm. Đây là điều kiện phục vụ việc gợi ý hai bài khác trong cụm. DBSCAN ở hàng cuối có Silhouette cao nhất nhưng chỉ giữ 17 bài, không cấu hình DBSCAN nào đạt điều kiện. Với cấu hình tốt nhất đủ điều kiện của mỗi thuật toán, lấy 20 mẫu con không hoàn lại, mỗi mẫu 59 bài. Giữ nguyên biểu diễn TF-IDF, chạy lại phân cụm, tính Adjusted Rand Index so với nhãn toàn bộ trên cùng các bài. ARI chỉ đo ổn định khi thay đổi tập bài, không phản ánh biến động khi học lại từ điển.

**Kiểm tra sau khi chọn cụm.** Với từng câu có ít nhất hai nguồn, tính tỷ lệ cặp bài nguồn cùng cụm rồi lấy trung bình theo câu. Hoán vị ngẫu nhiên nhãn bài 5.000 lần, giữ nguyên kích thước cụm. Tỷ lệ quan sát ở 46 câu gốc là 56,16% so với trung bình hoán vị 12,16%. Ở 11 câu mới, tỷ lệ là 90,91% so với 12,21%. Không dùng nhãn nguồn để chọn thuật toán hoặc số cụm. Câu hỏi được soạn cùng miền, nhiều câu cùng chủ đề. Phép đo mô tả sự liên hệ giữa chủ đề và bộ nguồn chuẩn, chưa kiểm tra hiệu quả giới hạn tìm kiếm trong cụm. Chỉ hai trục PCA giữ 6,05% phương sai nên không suy ra chất lượng phân cụm từ biểu đồ hai chiều.

Tái tạo bằng `python -m evaluation.clustering`. Xem [bảng từng bài](../artifacts/evaluation/article_audit.csv), [23 cấu hình](../artifacts/evaluation/clustering.json) và Dashboard → Thí nghiệm → Tiền xử lý và phân cụm 74 bài viết.
