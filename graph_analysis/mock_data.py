"""Dữ liệu mẫu chủ đề Nhà Nguyễn (đồ thị tri thức + báo cáo đánh giá minh họa)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from evaluation.graph_metrics import compute_graph_metrics

SAMPLE_GRAPH_PATH = Path(__file__).resolve().parent / "sample_data" / "sample_nha_nguyen.graphml"


def build_sample_nguyen_graph() -> nx.Graph:
    """Tạo đồ thị tri thức mẫu lịch sử Nhà Nguyễn (~48 đỉnh, ~98 cạnh) tương thích schema LightRAG."""
    graph = nx.Graph()

    nodes: list[tuple[str, str, str]] = [
        # Cụm 1: Triều đại, cải cách hành chính, luật pháp & sử học
        ("Nhà Nguyễn", "DYNASTY", "Triều đại quân chủ cuối cùng của Việt Nam (1802–1945), trải qua 13 đời vua."),
        ("Gia Long", "PERSON", "Hoàng đế sáng lập nhà Nguyễn (1802–1820), tên húy Nguyễn Ánh, ban hành Hoàng Việt luật lệ."),
        ("Minh Mạng", "PERSON", "Hoàng đế thứ hai (1820–1841), thực hiện cải cách hành chính 1831–1832 lập 30 tỉnh và phủ Thừa Thiên."),
        ("Thiệu Trị", "PERSON", "Hoàng đế thứ ba (1841–1847), ban lệnh cấm tàu Phật Lan Tây năm 1847, đổi tên Đại Nam thật lục thành Đại Nam thực lục."),
        ("Tự Đức", "PERSON", "Hoàng đế thứ tư (1847–1883), trị vì lâu nhất; đối mặt với cuộc xâm lược của Pháp từ năm 1858."),
        ("Hoàng Việt luật lệ", "DOCUMENT", "Bộ luật Gia Long ban hành năm 1815 gồm 398 điều, 7 chương, trong đó Hình luật chiếm 166 điều."),
        ("Nguyễn Văn Thành", "PERSON", "Tổng trấn Bắc Thành, chủ trì biên soạn bộ Hoàng Việt luật lệ theo lệnh vua Gia Long."),
        ("Cải cách hành chính 1831–1832", "POLICY", "Cuộc cải cách của vua Minh Mạng xóa bỏ Bắc Thành và Gia Định Thành, chia cả nước thành 30 tỉnh và 1 phủ Thừa Thiên."),
        ("Quốc sử quán (nhà Nguyễn)", "ORGANIZATION", "Cơ quan biên soạn quốc sử triều Nguyễn; năm 1857 vua Tự Đức cho xây thêm Tàng bản đường."),
        ("Đại Nam thực lục", "DOCUMENT", "Bộ chính sử đồ sộ do Quốc sử quán biên soạn; đổi chữ Thật thành Thực dưới triều Thiệu Trị vì kỵ húy Tá Thiên Hoàng hậu."),
        ("Khâm định Việt sử Thông giám cương mục", "DOCUMENT", "Bộ thông sử biên soạn theo chỉ dụ của vua Tự Đức tại Quốc sử quán."),
        ("Nguyễn Trường Tộ", "PERSON", "Trí thức Công giáo tiêu biểu dâng nhiều bản điều trần cải cách canh tân lên vua Tự Đức."),
        ("Trịnh Hoài Đức", "PERSON", "Danh thần triều Gia Long, chánh sứ sang nhà Thanh năm 1802 và tác giả Gia Định thành thông chí."),

        # Cụm 2: Kiến trúc Cố đô Huế
        ("Kinh thành Huế", "LOCATION", "Công trình phòng thủ quy mô lớn tại Phú Xuân do Gia Long khởi xây và Minh Mạng hoàn thiện."),
        ("Hoàng thành Huế", "LOCATION", "Vòng thành thứ hai bên trong Kinh thành Huế, mặt bằng gần vuông mỗi bề ~600m, có 4 cửa."),
        ("Ngọ Môn", "LOCATION", "Cổng chính phía Nam của Hoàng thành Huế, xây dựng năm 1833 dưới triều Minh Mạng."),
        ("Quần thể di tích Cố đô Huế", "LOCATION", "Hệ thống cung điện, thành quách và lăng tẩm triều Nguyễn tại Huế."),
        ("Lăng Tự Đức", "LOCATION", "Khiêm Lăng, khởi đầu mang tên Vạn Niên Cơ, đổi tên thành Khiêm Cung sau biến cố Chày Vôi."),
        ("Lăng Thiệu Trị", "LOCATION", "Xương Lăng, lăng tẩm duy nhất của vua Nguyễn quay mặt về hướng Tây Bắc."),
        ("An Lăng (Lăng Dục Đức)", "LOCATION", "Nơi an nghỉ của vua Dục Đức cùng các vua Thành Thái và Duy Tân."),
        ("Dục Đức", "PERSON", "Vua thứ năm của nhà Nguyễn, chỉ ở ngôi 3 ngày vào năm 1883."),

        # Cụm 3: Nội biến, Bắc – Nam & Xiêm
        ("Lê Văn Duyệt", "PERSON", "Tổng trấn Gia Định Thành, công thần khai quốc triều Nguyễn; sau khi mất bị Minh Mạng truy tội."),
        ("Cuộc nổi dậy Lê Văn Khôi", "EVENT", "Cuộc khởi biến tại thành Phiên An (1833–1835) do Lê Văn Khôi, con nuôi Lê Văn Duyệt, lãnh đạo."),
        ("Thành Phiên An", "LOCATION", "Thành Gia Định cũ, nơi diễn ra cuộc nổi dậy Lê Văn Khôi; sau đó bị phá bỏ và xây lại thành Quy nhỏ hơn."),
        ("Trương Minh Giảng", "PERSON", "Danh tướng triều Minh Mạng, chỉ huy quân đội dẹp loạn Lê Văn Khôi và tham gia chiến dịch Trấn Tây Thành."),
        ("Chiến tranh Việt – Xiêm (1833–1834)", "EVENT", "Xung đột quân sự giữa Đại Nam và Xiêm La khi quân Xiêm lợi dụng loạn Lê Văn Khôi tiến đánh Nam Kỳ."),
        ("Phan Bá Vành", "PERSON", "Thủ lĩnh cuộc khởi nghĩa nông dân lớn ở vùng đồng bằng Bắc Bộ (1821–1827) dưới triều Minh Mạng."),
        ("Nông Văn Vân", "PERSON", "Thủ lĩnh cuộc nổi dậy ở vùng núi Việt Bắc (1833–1835) chống lại chính sách lưu quan của triều Minh Mạng."),

        # Cụm 4: Kháng Pháp & Các hòa ước
        ("Chiến tranh Pháp – Đại Nam", "EVENT", "Cuộc chiến bảo vệ chủ quyền của triều Nguyễn trước thực dân Pháp (1858–1884)."),
        ("Chiến dịch Nam Kỳ", "EVENT", "Chiến dịch quân sự của Pháp và Tây Ban Nha tấn công Gia Định và các tỉnh miền Đông Nam Kỳ (1859–1862)."),
        ("Hòa ước Nhâm Tuất (1862)", "DOCUMENT", "Hiệp ước vua Tự Đức ký nhượng ba tỉnh miền Đông Nam Kỳ (Biên Hòa, Gia Định, Định Tường) cho Pháp."),
        ("Phan Thanh Giản", "PERSON", "Đại thần triều Nguyễn, chánh sứ ký Hòa ước Nhâm Tuất 1862 và giữ chức Kinh lược sứ ba tỉnh miền Tây."),
        ("Nguyễn Tri Phương", "PERSON", "Danh tướng chống Pháp trên cả ba chiến trường Đà Nẵng, Gia Định (đại đồn Chí Hòa) và thành Hà Nội (1873)."),
        ("Trương Định", "PERSON", "Lãnh tụ nghĩa quân Gò Công chống Pháp sau Hòa ước Nhâm Tuất 1862."),
        ("Nguyễn Trung Trực", "PERSON", "Anh hùng kháng Pháp tại Nam Kỳ, nổi tiếng với chiến công đốt tàu Esperance trên sông Nhật Tảo."),
        ("Trận thành Hà Nội (1873)", "EVENT", "Cuộc tấn công thành Hà Nội của Francis Garnier; Nguyễn Tri Phương tử thương sau khi thành thất thủ."),
        ("Trận thành Hà Nội (1882)", "EVENT", "Cuộc tấn công thành Hà Nội lần hai của Henri Rivière; Tổng đốc Hoàng Diệu tuẫn tiết bảo toàn khí tiết."),
        ("Hoàng Diệu", "PERSON", "Tổng đốc Hà Ninh, tuẫn tiết khi thành Hà Nội thất thủ năm 1882."),
        ("Trận Cầu Giấy (1873)", "EVENT", "Trận phục kích tiêu diệt Francis Garnier tại Cầu Giấy ngày 21/12/1873."),
        ("Trận Cầu Giấy (1883)", "EVENT", "Trận phục kích tiêu diệt Henri Rivière tại Cầu Giấy ngày 19/5/1883."),
        ("Quân Cờ Đen", "ORGANIZATION", "Lực lượng vũ trang do Lưu Vĩnh Phúc chỉ huy, phối hợp với triều Nguyễn đánh Pháp ở Bắc Kỳ."),
        ("Lưu Vĩnh Phúc", "PERSON", "Thủ lĩnh Quân Cờ Đen lập công lớn trong cả hai trận Cầu Giấy 1873 và 1883."),
        ("Hòa ước Giáp Tuất (1874)", "DOCUMENT", "Hiệp ước ký năm 1874 công nhận chủ quyền của Pháp trên toàn bộ 6 tỉnh Nam Kỳ."),
        ("Hòa ước Quý Mùi (1883)", "DOCUMENT", "Hiệp ước Harmand buộc triều đình Huế chấp nhận nền bảo hộ của Pháp."),
        ("Hòa ước Giáp Thân (1884)", "DOCUMENT", "Hiệp ước Patenôtre xác lập chính thức chế độ bảo hộ của Pháp tại Bắc Kỳ và Trung Kỳ."),

        # Cụm 5: Cần Vương & Phong trào đầu thế kỷ XX
        ("Hàm Nghi", "PERSON", "Vị vua yêu nước hạ chiếu Cần Vương năm 1885 kêu gọi sĩ phu và nhân dân chống Pháp."),
        ("Tôn Thất Thuyết", "PERSON", "Phụ chính đại thần chủ chiến, tổ chức cuộc phản công kinh thành Huế (1885) và phò vua Hàm Nghi ra Tân Sở."),
        ("Phong trào Cần Vương", "MOVEMENT", "Phong trào đấu tranh vũ trang chống Pháp kéo dài cuối thế kỷ XIX hưởng ứng chiếu Cần Vương."),
        ("Phan Đình Phùng", "PERSON", "Lãnh tụ tối cao của cuộc khởi nghĩa Hương Khê trong phong trào Cần Vương."),
        ("Cao Thắng", "PERSON", "Tướng tài của Phan Đình Phùng, chế tạo thành công súng trường kiểu 1874 cho nghĩa quân Hương Khê."),
        ("Khởi nghĩa Hương Khê", "EVENT", "Cuộc khởi nghĩa tiêu biểu và bền bỉ nhất của phong trào Cần Vương (1885–1896) tại Hà Tĩnh – Nghệ An."),
        ("Khởi nghĩa Yên Thế", "EVENT", "Cuộc khởi nghĩa nông dân kéo dài gần 30 năm (1884–1913) ở Bắc Giang do Hoàng Hoa Thám lãnh đạo."),
        ("Hoàng Hoa Thám", "PERSON", "Đề Thám, thủ lĩnh cuộc khởi nghĩa Yên Thế."),
        ("Phan Bội Châu", "PERSON", "Nhà cách mạng đầu thế kỷ XX khởi xướng phong trào Đông Du."),
        ("Phong trào Đông Du", "MOVEMENT", "Phong trào đưa thanh niên Việt Nam sang Nhật Bản học tập đầu thế kỷ XX."),
        ("Phan Châu Trinh", "PERSON", "Nhà chí sĩ đề xướng đường lối khai dân trí, chấn dân khí, hậu dân sinh trong phong trào Duy Tân."),
        ("Phong trào Duy Tân", "MOVEMENT", "Cuộc vận động cải cách văn hóa – giáo dục – kinh tế đầu thế kỷ XX ở Trung Kỳ."),
        ("Bảo Đại", "PERSON", "Hoàng đế cuối cùng của nhà Nguyễn (1926–1945), thoái vị tháng 8/1945."),
    ]

    for name, entity_type, desc in nodes:
        graph.add_node(name, entity_type=entity_type, description=desc)

    edges: list[tuple[str, str, str, str, float]] = [
        # Triều đại & hành chính & luật pháp
        ("Gia Long", "Nhà Nguyễn", "FOUNDED", "Nguyễn Ánh lên ngôi Gia Long năm 1802, lập ra triều Nguyễn.", 2.0),
        ("Minh Mạng", "Nhà Nguyễn", "RULED", "Minh Mạng là hoàng đế thứ hai, củng cố bộ máy trung ương tập quyền.", 1.8),
        ("Thiệu Trị", "Nhà Nguyễn", "RULED", "Thiệu Trị kế vị Minh Mạng năm 1841.", 1.5),
        ("Tự Đức", "Nhà Nguyễn", "RULED", "Tự Đức kế vị Thiệu Trị năm 1847.", 1.7),
        ("Bảo Đại", "Nhà Nguyễn", "ENDED", "Bảo Đại thoái vị năm 1945, khép lại triều Nguyễn.", 1.6),
        ("Gia Long", "Minh Mạng", "FATHER_OF", "Minh Mạng là con thứ tư của vua Gia Long.", 1.5),
        ("Minh Mạng", "Thiệu Trị", "FATHER_OF", "Thiệu Trị là trưởng tử của vua Minh Mạng.", 1.5),
        ("Thiệu Trị", "Tự Đức", "FATHER_OF", "Tự Đức là con thứ hai của vua Thiệu Trị.", 1.5),
        ("Gia Long", "Hoàng Việt luật lệ", "PROMULGATED", "Vua Gia Long ban hành bộ luật năm 1815.", 1.9),
        ("Nguyễn Văn Thành", "Hoàng Việt luật lệ", "COMPILED", "Nguyễn Văn Thành chủ trì biên soạn bộ luật.", 1.8),
        ("Gia Long", "Nguyễn Văn Thành", "APPOINTED", "Gia Long giao Nguyễn Văn Thành làm Tổng trấn Bắc Thành.", 1.4),
        ("Minh Mạng", "Cải cách hành chính 1831–1832", "INITIATED", "Minh Mạng xóa bỏ các tổng trấn, lập 30 tỉnh và phủ Thừa Thiên.", 2.0),
        ("Cải cách hành chính 1831–1832", "Nhà Nguyễn", "RESTRUCTURED", "Định hình đơn vị hành chính cấp tỉnh trên toàn quốc.", 1.6),
        ("Minh Mạng", "Quốc sử quán (nhà Nguyễn)", "ESTABLISHED", "Minh Mạng thành lập Quốc sử quán năm 1820.", 1.7),
        ("Quốc sử quán (nhà Nguyễn)", "Đại Nam thực lục", "COMPILED", "Biên soạn bộ quốc sử triều Nguyễn.", 1.9),
        ("Thiệu Trị", "Đại Nam thực lục", "RENAMED", "Đổi tên từ Đại Nam thật lục sang Đại Nam thực lục vì kỵ húy.", 1.8),
        ("Tự Đức", "Quốc sử quán (nhà Nguyễn)", "EXPANDED", "Xây thêm Tàng bản đường năm 1857 để lưu trữ tài liệu.", 1.7),
        ("Tự Đức", "Khâm định Việt sử Thông giám cương mục", "ORDERED", "Ra lệnh biên soạn bộ thông sử năm 1856.", 1.7),
        ("Quốc sử quán (nhà Nguyễn)", "Khâm định Việt sử Thông giám cương mục", "COMPILED", "Chịu trách nhiệm biên soạn và khắc in.", 1.8),
        ("Nguyễn Trường Tộ", "Tự Đức", "PROPOSED_REFORM", "Dâng hàng chục bản điều trần canh tân đất nước.", 1.7),
        ("Trịnh Hoài Đức", "Gia Long", "SERVED", "Giữ nhiều trọng trách ngoại giao và hành chính thời Gia Long.", 1.4),

        # Kiến trúc Cố đô Huế
        ("Gia Long", "Kinh thành Huế", "BUILT", "Khởi công quy hoạch và xây dựng Kinh thành Huế.", 1.7),
        ("Kinh thành Huế", "Quần thể di tích Cố đô Huế", "PART_OF", "Trung tâm hành chính và phòng thủ của Cố đô Huế.", 1.8),
        ("Hoàng thành Huế", "Kinh thành Huế", "LOCATED_IN", "Nằm bên trong vòng Kinh thành Huế.", 1.9),
        ("Ngọ Môn", "Hoàng thành Huế", "GATE_OF", "Cổng chính phía Nam dẫn vào Hoàng thành Huế.", 1.9),
        ("Minh Mạng", "Ngọ Môn", "BUILT", "Xây dựng Ngọ Môn năm 1833 thay cho Nam Khuyết Đài.", 1.6),
        ("Hoàng thành Huế", "Quần thể di tích Cố đô Huế", "PART_OF", "Thành phần cốt lõi của Quần thể di tích Cố đô Huế.", 1.8),
        ("Lăng Tự Đức", "Quần thể di tích Cố đô Huế", "PART_OF", "Một trong những lăng tẩm tiêu biểu tại Huế.", 1.7),
        ("Tự Đức", "Lăng Tự Đức", "BURIED_AT", "Ban đầu mang tên Vạn Niên Cơ, sau đổi thành Khiêm Cung.", 1.7),
        ("Lăng Thiệu Trị", "Quần thể di tích Cố đô Huế", "PART_OF", "Lăng duy nhất quay mặt về hướng Tây Bắc.", 1.7),
        ("Thiệu Trị", "Lăng Thiệu Trị", "BURIED_AT", "Nơi an nghỉ của vua Thiệu Trị (Xương Lăng).", 1.6),
        ("An Lăng (Lăng Dục Đức)", "Quần thể di tích Cố đô Huế", "PART_OF", "Lăng tẩm chung của ba vua Dục Đức, Thành Thái, Duy Tân.", 1.7),
        ("Dục Đức", "An Lăng (Lăng Dục Đức)", "BURIED_AT", "Được an táng tại An Lăng ở Huế.", 1.7),
        ("Dục Đức", "Tự Đức", "ADOPTED_BY", "Là con nuôi được vua Tự Đức chọn kế vị nhưng bị phế sau 3 ngày.", 1.5),

        # Nội biến & Miền Nam
        ("Gia Long", "Lê Văn Duyệt", "APPOINTED", "Bổ nhiệm Lê Văn Duyệt làm Tổng trấn Gia Định Thành.", 1.7),
        ("Lê Văn Duyệt", "Minh Mạng", "CONFLICTED_WITH", "Bất đồng chính sách; sau khi mất bị Minh Mạng san bằng mộ.", 1.8),
        ("Lê Văn Duyệt", "Cuộc nổi dậy Lê Văn Khôi", "TRIGGERED_BY_CASE", "Vụ án truy tội Lê Văn Duyệt châm ngòi cho cuộc nổi dậy của Lê Văn Khôi.", 2.0),
        ("Cuộc nổi dậy Lê Văn Khôi", "Thành Phiên An", "OCCURRED_AT", "Nổ ra tại thành Phiên An năm 1833 và bị vây hãm đến 1835.", 2.0),
        ("Minh Mạng", "Thành Phiên An", "REBUILT", "Sau khi dẹp loạn, cho phá thành cũ xây thành Phụng nhỏ hơn.", 1.7),
        ("Thiệu Trị", "Lê Văn Duyệt", "REHABILITATED", "Cho đắp lại mộ phần và phục hồi danh dự cho Lê Văn Duyệt.", 1.6),
        ("Trương Minh Giảng", "Cuộc nổi dậy Lê Văn Khôi", "SUPPRESSED", "Chỉ huy quân triều đình tái chiếm thành Phiên An năm 1835.", 1.7),
        ("Trương Minh Giảng", "Chiến tranh Việt – Xiêm (1833–1834)", "COMMANDED", "Đánh tan quân Xiêm tại Thuận Cảng và tiến sang Chân Lạp.", 1.7),
        ("Cuộc nổi dậy Lê Văn Khôi", "Chiến tranh Việt – Xiêm (1833–1834)", "CONNECTED_TO", "Lê Văn Khôi cầu viện Xiêm La kéo quân sang Nam Kỳ.", 1.6),
        ("Minh Mạng", "Phan Bá Vành", "SUPPRESSED", "Cử quân dẹp cuộc khởi nghĩa Phan Bá Vành ở Bắc Bộ.", 1.5),
        ("Minh Mạng", "Nông Văn Vân", "SUPPRESSED", "Dẹp cuộc nổi dậy của Nông Văn Vân ở vùng Việt Bắc.", 1.5),
        ("Cải cách hành chính 1831–1832", "Nông Văn Vân", "PROVOKED", "Chính sách bãi bỏ thổ ti, đặt lưu quan làm bùng phát khởi nghĩa.", 1.5),

        # Kháng Pháp & Hòa ước
        ("Tự Đức", "Chiến tranh Pháp – Đại Nam", "FACED", "Đứng đầu triều đình trong giai đoạn đầu Pháp xâm lược (1858–1883).", 1.8),
        ("Chiến dịch Nam Kỳ", "Chiến tranh Pháp – Đại Nam", "PHASE_OF", "Giai đoạn Pháp đánh chiếm Gia Định và miền Đông Nam Kỳ.", 1.8),
        ("Nguyễn Tri Phương", "Chiến dịch Nam Kỳ", "DEFENDED", "Chỉ huy phòng tuyến Đà Nẵng và Đại đồn Chí Hòa.", 1.8),
        ("Chiến dịch Nam Kỳ", "Hòa ước Nhâm Tuất (1862)", "LED_TO", "Thất bại ở Nam Kỳ dẫn tới Hòa ước Nhâm Tuất 1862.", 1.9),
        ("Phan Thanh Giản", "Hòa ước Nhâm Tuất (1862)", "SIGNED", "Làm chánh sứ ký Hòa ước Nhâm Tuất cắt 3 tỉnh miền Đông.", 1.9),
        ("Tự Đức", "Hòa ước Nhâm Tuất (1862)", "RATIFIED", "Chấp nhận ký kết hòa ước nhượng 3 tỉnh miền Đông cho Pháp.", 1.6),
        ("Trương Định", "Hòa ước Nhâm Tuất (1862)", "OPPOSED", "Kháng chỉ bãi binh, tiếp tục lãnh đạo nghĩa quân Gò Công chống Pháp.", 1.8),
        ("Trương Định", "Chiến dịch Nam Kỳ", "FOUGHT_IN", "Tham gia chiến đấu bảo vệ Gia Định và Gò Công.", 1.6),
        ("Nguyễn Trung Trực", "Chiến dịch Nam Kỳ", "FOUGHT_IN", "Đánh chìm tàu Pháp trên sông Nhật Tảo và đánh đồn Kiên Giang.", 1.7),
        ("Phan Thanh Giản", "Chiến tranh Pháp – Đại Nam", "INVOLVED_IN", "Uống thuốc độc tuẫn tiết khi ba tỉnh miền Tây thất thủ năm 1867.", 1.6),
        ("Nguyễn Tri Phương", "Trận thành Hà Nội (1873)", "DEFENDED", "Tư lệnh giữ thành Hà Nội, bị thương và tuyệt thực hy sinh.", 2.0),
        ("Trận thành Hà Nội (1873)", "Chiến tranh Pháp – Đại Nam", "PART_OF", "Mở đầu chiến sự Bắc Kỳ lần thứ nhất.", 1.7),
        ("Trận Cầu Giấy (1873)", "Trận thành Hà Nội (1873)", "FOLLOWED", "Diễn ra một tháng sau khi thành Hà Nội thất thủ.", 1.8),
        ("Lưu Vĩnh Phúc", "Trận Cầu Giấy (1873)", "COMMANDED", "Chỉ huy Quân Cờ Đen phục kích tiêu diệt Francis Garnier.", 1.9),
        ("Quân Cờ Đen", "Lưu Vĩnh Phúc", "LED_BY", "Lực lượng chiến đấu dưới quyền Lưu Vĩnh Phúc.", 1.9),
        ("Quân Cờ Đen", "Trận Cầu Giấy (1873)", "FOUGHT_IN", "Phối hợp quân triều Nguyễn thắng trận Cầu Giấy 1873.", 1.8),
        ("Trận thành Hà Nội (1873)", "Hòa ước Giáp Tuất (1874)", "LED_TO", "Dẫn tới việc ký Hòa ước Giáp Tuất năm 1874.", 1.7),
        ("Hoàng Diệu", "Trận thành Hà Nội (1882)", "DEFENDED", "Tổng đốc Hà Ninh giữ thành Hà Nội năm 1882 và tuẫn tiết.", 2.0),
        ("Trận thành Hà Nội (1882)", "Chiến tranh Pháp – Đại Nam", "PART_OF", "Mở đầu chiến sự Bắc Kỳ lần thứ hai.", 1.7),
        ("Trận Cầu Giấy (1883)", "Trận thành Hà Nội (1882)", "FOLLOWED", "Tiếp nối chiến sự Bắc Kỳ, tiêu diệt Henri Rivière.", 1.8),
        ("Lưu Vĩnh Phúc", "Trận Cầu Giấy (1883)", "COMMANDED", "Tiếp tục chỉ huy Quân Cờ Đen thắng trận Cầu Giấy lần hai.", 1.9),
        ("Quân Cờ Đen", "Trận Cầu Giấy (1883)", "FOUGHT_IN", "Chủ lực trong trận phục kích Cầu Giấy năm 1883.", 1.8),
        ("Chiến tranh Pháp – Đại Nam", "Hòa ước Quý Mùi (1883)", "LED_TO", "Pháp ép triều đình Huế ký Hòa ước Harmand năm 1883.", 1.8),
        ("Hòa ước Quý Mùi (1883)", "Hòa ước Giáp Thân (1884)", "REPLACED_BY", "Được điều chỉnh thành Hòa ước Patenôtre năm 1884.", 1.9),
        ("Hòa ước Giáp Thân (1884)", "Nhà Nguyễn", "BOUND", "Chấm dứt thời kỳ độc lập, đặt triều Nguyễn dưới chế độ bảo hộ.", 1.8),

        # Cần Vương & đầu TK 20
        ("Tôn Thất Thuyết", "Hàm Nghi", "SUPPORTED", "Đưa vua Hàm Nghi xuất bôn ra Tân Sở và ban Chiếu Cần Vương 1885.", 2.0),
        ("Hàm Nghi", "Phong trào Cần Vương", "INITIATED", "Ban Chiếu Cần Vương kêu gọi toàn quốc kháng Pháp.", 2.0),
        ("Tôn Thất Thuyết", "Phong trào Cần Vương", "ORGANIZED", "Tổ chức cuộc phản công kinh thành Huế và phát động phong trào.", 1.8),
        ("Phan Đình Phùng", "Phong trào Cần Vương", "LED", "Thủ lĩnh tiêu biểu nhất của phong trào Cần Vương.", 1.9),
        ("Phan Đình Phùng", "Khởi nghĩa Hương Khê", "COMMANDED", "Lãnh đạo nghĩa quân Hương Khê suốt 10 năm.", 2.0),
        ("Cao Thắng", "Khởi nghĩa Hương Khê", "FOUGHT_IN", "Chế tạo vũ khí và trực tiếp chỉ huy nhiều trận đánh lớn.", 1.8),
        ("Cao Thắng", "Phan Đình Phùng", "ASSISTED", "Tướng tâm phúc của Phan Đình Phùng tại căn cứ Ngàn Trươi.", 1.8),
        ("Khởi nghĩa Hương Khê", "Phong trào Cần Vương", "PART_OF", "Cuộc khởi nghĩa đỉnh cao và cuối cùng của phong trào Cần Vương.", 1.9),
        ("Hoàng Hoa Thám", "Khởi nghĩa Yên Thế", "COMMANDED", "Lãnh đạo nông dân Yên Thế kháng chiến gần 30 năm.", 2.0),
        ("Khởi nghĩa Yên Thế", "Phong trào Cần Vương", "COOPERATED_WITH", "Từng có liên hệ phối hợp với nghĩa quân Cần Vương ở Bắc Kỳ.", 1.3),
        ("Phan Bội Châu", "Phong trào Đông Du", "INITIATED", "Khởi xướng phong trào Đông Du đưa thanh niên sang Nhật học.", 2.0),
        ("Phan Bội Châu", "Hoàng Hoa Thám", "CONTACTED", "Từng lên Yên Thế liên hệ hợp tác cứu nước với Đề Thám.", 1.4),
        ("Phan Châu Trinh", "Phong trào Duy Tân", "INITIATED", "Đề xướng cải cách dân chủ, mở trường học, chấn hưng thực nghiệp.", 2.0),
        ("Phan Bội Châu", "Phan Châu Trinh", "DEBATED", "Hai xu hướng cứu nước tiêu biểu đầu thế kỷ XX (bạo động vs cải lương).", 1.7),
        ("Phong trào Duy Tân", "Phong trào Đông Du", "CONTEMPORARY_WITH", "Diễn ra song song đầu thế kỷ XX trước khi chuyển sang phong trào mới.", 1.4),
        ("Thiệu Trị", "Chiến tranh Pháp – Đại Nam", "PRECEDED", "Xảy ra xung đột tàu Pháp tại Đà Nẵng năm 1847 báo hiệu nguy cơ xâm lược.", 1.4),
        ("Tự Đức", "Nguyễn Tri Phương", "TRUSTED", "Giao Nguyễn Tri Phương trấn giữ nhiều mặt trận trọng yếu.", 1.5),
        ("Tự Đức", "Phan Thanh Giản", "APPOINTED", "Cử Phan Thanh Giản đi thương thuyết và giữ miền Tây Nam Kỳ.", 1.5),
        ("Hoàng Diệu", "Nguyễn Tri Phương", "SUCCEEDED", "Cùng là những đại thần giữ thành Hà Nội và hy sinh trước quân Pháp.", 1.5),
        ("Kinh thành Huế", "Tôn Thất Thuyết", "ATTACK_BASE", "Nơi nổ ra cuộc phản công đồn Mang Cá đêm 4–5/7/1885.", 1.5),
        ("Ngọ Môn", "Bảo Đại", "WITNESSED", "Nơi vua Bảo Đại đọc chiếu thoái vị ngày 30/8/1945.", 1.7),
    ]

    for src, dst, relation, desc, weight in edges:
        if graph.has_node(src) and graph.has_node(dst):
            graph.add_edge(src, dst, relation=relation, description=desc, weight=float(weight))

    return graph


def ensure_sample_graph_file(path: Path = SAMPLE_GRAPH_PATH) -> Path:
    """Đảm bảo file sample_nha_nguyen.graphml tồn tại trên đĩa và trả về đường dẫn."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        graph = build_sample_nguyen_graph()
        nx.write_graphml(graph, path)
    return path


def build_sample_eval_report(sample_graph_metrics: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Tạo báo cáo đánh giá mẫu (đúng schema evaluation/evaluate.py) để demo trước khi có kết quả thật."""
    if sample_graph_metrics is None:
        sample_graph_metrics = compute_graph_metrics(build_sample_nguyen_graph())

    overall = {
        "rag_no_rerank": {
            "count": 80,
            "accuracy": 0.5625,
            "faithfulness": 0.7250,
            "evidence_coverage": 0.5875,
            "rouge_l": 0.3412,
            "evidence_recall": 0.6120,
            "evidence_recall_lexical": 0.5740,
            "context_relevance": 0.6350,
            "source_hit": 0.7250,
            "latency_seconds": 1.65,
            "total_tokens": 940.0,
            "prompt_tokens": 790.0,
            "completion_tokens": 150.0,
            "sum_total_tokens": 75200,
            "sum_latency_seconds": 132.0,
        },
        "rag_rerank": {
            "count": 80,
            "accuracy": 0.6500,
            "faithfulness": 0.8000,
            "evidence_coverage": 0.6750,
            "rouge_l": 0.3980,
            "evidence_recall": 0.7150,
            "evidence_recall_lexical": 0.6680,
            "context_relevance": 0.7620,
            "source_hit": 0.8250,
            "latency_seconds": 2.35,
            "total_tokens": 1020.0,
            "prompt_tokens": 850.0,
            "completion_tokens": 170.0,
            "sum_total_tokens": 81600,
            "sum_latency_seconds": 188.0,
        },
        "lightrag": {
            "count": 80,
            "accuracy": 0.7375,
            "faithfulness": 0.8375,
            "evidence_coverage": 0.7875,
            "rouge_l": 0.4350,
            "evidence_recall": 0.8420,
            "evidence_recall_lexical": 0.7310,
            "context_relevance": 0.7450,
            "source_hit": 0.8625,
            "latency_seconds": 5.80,
            "total_tokens": 9650.0,
            "prompt_tokens": 9250.0,
            "completion_tokens": 400.0,
            "sum_total_tokens": 772000,
            "sum_latency_seconds": 464.0,
            "indexing_cost": {
                "total_tokens": 1850000,
                "note": "Số liệu minh họa theo xu hướng bài báo arXiv:2506.05690",
            },
        },
    }

    by_category = {
        "fact_retrieval": {
            "rag_no_rerank": {"count": 24, "accuracy": 0.7083, "faithfulness": 0.8125, "evidence_coverage": 0.7200, "rouge_l": 0.4210, "evidence_recall": 0.7500, "context_relevance": 0.7400, "total_tokens": 880.0},
            "rag_rerank": {"count": 24, "accuracy": 0.7917, "faithfulness": 0.8750, "evidence_coverage": 0.8100, "rouge_l": 0.4780, "evidence_recall": 0.8330, "context_relevance": 0.8550, "total_tokens": 950.0},
            "lightrag": {"count": 24, "accuracy": 0.7500, "faithfulness": 0.8333, "evidence_coverage": 0.7900, "rouge_l": 0.4490, "evidence_recall": 0.8410, "context_relevance": 0.7600, "total_tokens": 8900.0},
        },
        "complex_reasoning": {
            "rag_no_rerank": {"count": 24, "accuracy": 0.4167, "faithfulness": 0.6400, "evidence_coverage": 0.4500, "rouge_l": 0.2850, "evidence_recall": 0.4800, "context_relevance": 0.5400, "total_tokens": 990.0},
            "rag_rerank": {"count": 24, "accuracy": 0.5000, "faithfulness": 0.7200, "evidence_coverage": 0.5400, "rouge_l": 0.3320, "evidence_recall": 0.5850, "context_relevance": 0.6750, "total_tokens": 1080.0},
            "lightrag": {"count": 24, "accuracy": 0.7083, "faithfulness": 0.8200, "evidence_coverage": 0.7700, "rouge_l": 0.4210, "evidence_recall": 0.8650, "context_relevance": 0.7450, "total_tokens": 10400.0},
        },
        "contextual_summarization": {
            "rag_no_rerank": {"count": 12, "accuracy": 0.5000, "faithfulness": 0.7083, "evidence_coverage": 0.5400, "rouge_l": 0.3120, "evidence_recall": 0.5600, "context_relevance": 0.6000, "total_tokens": 1010.0},
            "rag_rerank": {"count": 12, "accuracy": 0.5833, "faithfulness": 0.7917, "evidence_coverage": 0.6250, "rouge_l": 0.3690, "evidence_recall": 0.6700, "context_relevance": 0.7300, "total_tokens": 1100.0},
            "lightrag": {"count": 12, "accuracy": 0.7500, "faithfulness": 0.8500, "evidence_coverage": 0.8100, "rouge_l": 0.4480, "evidence_recall": 0.8750, "context_relevance": 0.7500, "total_tokens": 10900.0},
        },
        "creative_generation": {
            "rag_no_rerank": {"count": 12, "accuracy": 0.5833, "faithfulness": 0.7500, "evidence_coverage": 0.6200, "rouge_l": 0.3380, "evidence_recall": 0.6300, "context_relevance": 0.6500, "total_tokens": 960.0},
            "rag_rerank": {"count": 12, "accuracy": 0.6667, "faithfulness": 0.8100, "evidence_coverage": 0.7000, "rouge_l": 0.3910, "evidence_recall": 0.7200, "context_relevance": 0.7700, "total_tokens": 1030.0},
            "lightrag": {"count": 12, "accuracy": 0.7500, "faithfulness": 0.8600, "evidence_coverage": 0.7900, "rouge_l": 0.4220, "evidence_recall": 0.8150, "context_relevance": 0.7300, "total_tokens": 9800.0},
        },
        "unanswerable": {
            "rag_no_rerank": {"count": 8, "accuracy": 0.6250, "faithfulness": 0.7500, "evidence_coverage": 0.6250, "rouge_l": 0.3200, "evidence_recall": 0.6250, "context_relevance": 0.6250, "total_tokens": 820.0},
            "rag_rerank": {"count": 8, "accuracy": 0.7500, "faithfulness": 0.8300, "evidence_coverage": 0.7500, "rouge_l": 0.3850, "evidence_recall": 0.7500, "context_relevance": 0.7500, "total_tokens": 890.0},
            "lightrag": {"count": 8, "accuracy": 0.7500, "faithfulness": 0.8500, "evidence_coverage": 0.7500, "rouge_l": 0.4150, "evidence_recall": 0.7500, "context_relevance": 0.7100, "total_tokens": 7400.0},
        },
    }

    return {
        "eval_info": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "questions_file": "data/questions_*.json (80 câu hỏi Nhà Nguyễn — DỮ LIỆU MẪU MINH HỌA)",
            "evaluated_questions": 80,
            "systems": {
                "rag_no_rerank": "demo_mock/rag_no_rerank",
                "rag_rerank": "demo_mock/rag_rerank",
                "lightrag": "demo_mock/lightrag",
            },
            "use_llm_judge": True,
            "judge_model": "sample-reference-trend",
            "is_sample": True,
        },
        "overall_comparison": overall,
        "by_category": by_category,
        "graph_metrics": {
            "sample_nha_nguyen_kg": sample_graph_metrics,
        },
        "per_question": [],
    }
