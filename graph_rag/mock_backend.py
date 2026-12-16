"""Mock backend tiếng Việt tương thích LightRAG 1.4.9 để kiểm thử offline end-to-end."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
from lightrag.prompt import PROMPTS

TUPLE_DELIM = PROMPTS["DEFAULT_TUPLE_DELIMITER"]
COMPLETION_DELIM = PROMPTS["DEFAULT_COMPLETION_DELIMITER"]

KNOWN_ENTITIES: List[Tuple[str, str, str, List[str]]] = [
    ("Nhà Nguyễn", "DYNASTY", "Triều đại quân chủ cuối cùng của Việt Nam (1802–1945), trải qua 13 đời vua.", ["nhà nguyễn", "triều nguyễn"]),
    ("Gia Long", "PERSON", "Hoàng đế sáng lập nhà Nguyễn (1802–1820), tên húy Nguyễn Ánh, đặt quốc hiệu Việt Nam năm 1804.", ["gia long", "nguyễn ánh", "nguyễn phúc ánh"]),
    ("Minh Mạng", "PERSON", "Hoàng đế thứ hai của nhà Nguyễn (1820–1841), thực hiện cải cách hành chính 1831–1832 lập 30 tỉnh.", ["minh mạng", "nguyễn phúc đảm"]),
    ("Thiệu Trị", "PERSON", "Hoàng đế thứ ba của nhà Nguyễn (1841–1847), kế vị Minh Mạng.", ["thiệu trị", "miên tông"]),
    ("Tự Đức", "PERSON", "Hoàng đế thứ tư của nhà Nguyễn (1847–1883), trị vì lâu nhất, đối mặt xâm lược của Pháp từ 1858.", ["tự đức", "hồng nhậm"]),
    ("Lê Văn Duyệt", "PERSON", "Khai quốc công thần nhà Nguyễn, giữ chức Tổng trấn Gia Định Thành và cho đào kênh Vĩnh Tế.", ["lê văn duyệt", "tả quân"]),
    ("Lê Văn Khôi", "PERSON", "Con nuôi của Lê Văn Duyệt, lãnh đạo cuộc nổi dậy tại Thành Phiên An (1833–1835).", ["lê văn khôi"]),
    ("Nguyễn Văn Thành", "PERSON", "Danh tướng thời Gia Long, Tổng trấn Bắc Thành và chủ trì biên soạn Hoàng Việt luật lệ.", ["nguyễn văn thành"]),
    ("Nguyễn Công Trứ", "PERSON", "Doanh điền sứ thời Minh Mạng, tổ chức khai hoang vùng Tiền Hải và Kim Sơn.", ["nguyễn công trứ"]),
    ("Bá Đa Lộc", "PERSON", "Giám mục Pigneau de Béhaine, cố vấn quân sự và ngoại giao cho Nguyễn Ánh.", ["bá đa lộc", "pigneau de béhaine"]),
    ("Nguyễn Tri Phương", "PERSON", "Tướng quân nhà Nguyễn chỉ huy phòng thủ chống Pháp từ Gia Định đến Hà Nội.", ["nguyễn tri phương"]),
    ("Nguyễn Trường Tộ", "PERSON", "Trí thức dâng nhiều bản điều trần cải cách canh tân lên vua Tự Đức.", ["nguyễn trường tộ"]),
    ("Hoàng Việt luật lệ", "DOCUMENT", "Bộ luật Gia Long ban hành năm 1815 gồm 398 điều, làm nền tảng pháp chế triều Nguyễn.", ["hoàng việt luật lệ", "luật gia long"]),
    ("Kinh thành Huế", "LOCATION", "Kinh đô của nhà Nguyễn bên bờ sông Hương, gồm Kinh thành, Hoàng thành và Tử Cấm Thành.", ["kinh thành huế", "hoàng thành huế", "đại nội", "phú xuân"]),
    ("Gia Định Thành", "LOCATION", "Trung tâm hành chính Nam Bộ thời Gia Long và đầu thời Minh Mạng.", ["gia định thành", "gia định", "thành phiên an"]),
    ("Kênh Vĩnh Tế", "LOCATION", "Công trình thủy lợi chiến lược nối Châu Đốc với Hà Tiên đào dưới thời Lê Văn Duyệt.", ["kênh vĩnh tế"]),
    ("Quốc sử quán (nhà Nguyễn)", "ORGANIZATION", "Cơ quan biên soạn chính sử của triều Nguyễn do Minh Mạng khởi lập.", ["quốc sử quán", "đại nam thực lục"]),
    ("Cải cách hành chính 1831–1832", "POLICY", "Cuộc cải cách của Minh Mạng bãi bỏ Bắc Thành và Gia Định Thành, lập 30 tỉnh trực thuộc trung ương.", ["cải cách hành chính", "30 tỉnh", "bắc thành"]),
    ("Nhà Tây Sơn", "DYNASTY", "Triều đại đối địch với lực lượng Nguyễn Ánh trước năm 1802.", ["tây sơn", "quang trung", "cảnh thịnh"]),
    ("Thực dân Pháp", "ORGANIZATION", "Thế lực phương Tây xâm lược Đại Nam từ năm 1858 dưới triều Tự Đức.", ["pháp", "thực dân pháp"]),
]

KNOWN_RELATIONS: List[Tuple[str, str, str, str]] = [
    ("Gia Long", "Nhà Nguyễn", "sáng lập, triều đại", "Gia Long sáng lập Nhà Nguyễn năm 1802 và đóng đô tại Phú Xuân."),
    ("Gia Long", "Nhà Tây Sơn", "chiến tranh, đối địch", "Nguyễn Ánh (Gia Long) đánh bại Nhà Tây Sơn năm 1802 để thống nhất đất nước."),
    ("Gia Long", "Bá Đa Lộc", "cố vấn, quân sự", "Bá Đa Lộc hỗ trợ kỹ thuật quân sự và ngoại giao cho Nguyễn Ánh."),
    ("Gia Long", "Hoàng Việt luật lệ", "ban hành, pháp luật", "Vua Gia Long ban hành bộ Hoàng Việt luật lệ năm 1815."),
    ("Nguyễn Văn Thành", "Hoàng Việt luật lệ", "biên soạn, chủ trì", "Nguyễn Văn Thành chủ trì biên soạn Hoàng Việt luật lệ theo lệnh vua Gia Long."),
    ("Gia Long", "Kinh thành Huế", "xây dựng, kinh đô", "Gia Long khởi công xây dựng Kinh thành Huế năm 1805."),
    ("Gia Long", "Minh Mạng", "kế vị, phụ tử", "Gia Long truyền ngôi cho Minh Mạng năm 1820."),
    ("Minh Mạng", "Cải cách hành chính 1831–1832", "ban hành, tập quyền", "Minh Mạng thực hiện cải cách hành chính 1831–1832 chia 30 tỉnh."),
    ("Minh Mạng", "Lê Văn Duyệt", "mâu thuẫn, chính trị", "Minh Mạng bất đồng với quyền tự trị của Lê Văn Duyệt tại Gia Định Thành."),
    ("Minh Mạng", "Quốc sử quán (nhà Nguyễn)", "thành lập, sử học", "Vua Minh Mạng cho thành lập Quốc sử quán để biên soạn chính sử."),
    ("Minh Mạng", "Nguyễn Công Trứ", "khai hoang, bổ nhiệm", "Minh Mạng giao Nguyễn Công Trứ khai hoang Tiền Hải và Kim Sơn."),
    ("Minh Mạng", "Thiệu Trị", "kế vị, phụ tử", "Minh Mạng truyền ngôi cho Thiệu Trị năm 1841."),
    ("Lê Văn Duyệt", "Gia Định Thành", "cai quản, tổng trấn", "Lê Văn Duyệt giữ chức Tổng trấn Gia Định Thành."),
    ("Lê Văn Duyệt", "Kênh Vĩnh Tế", "chỉ huy, thủy lợi", "Lê Văn Duyệt tổ chức đào Kênh Vĩnh Tế nối Châu Đốc với Hà Tiên."),
    ("Lê Văn Khôi", "Lê Văn Duyệt", "con nuôi, khởi nghĩa", "Lê Văn Khôi khởi nghĩa tại Thành Phiên An (1833) sau biến cố kết tội Lê Văn Duyệt."),
    ("Lê Văn Khôi", "Gia Định Thành", "nổi dậy, chiến sự", "Cuộc nổi dậy của Lê Văn Khôi diễn ra tại Thành Phiên An thuộc Gia Định."),
    ("Thiệu Trị", "Tự Đức", "kế vị, phụ tử", "Thiệu Trị mất năm 1847 và truyền ngôi cho Tự Đức."),
    ("Tự Đức", "Thực dân Pháp", "xâm lược, kháng chiến", "Dưới triều Tự Đức, liên quân Pháp xâm lược từ năm 1858."),
    ("Tự Đức", "Nguyễn Tri Phương", "quân sự, phòng thủ", "Tự Đức cử Nguyễn Tri Phương chỉ huy phòng thủ chống Pháp."),
    ("Tự Đức", "Nguyễn Trường Tộ", "cải cách, điều trần", "Nguyễn Trường Tộ gửi nhiều bản điều trần canh tân lên vua Tự Đức."),
]


class MockHashingEmbedder:
    """Embedding vector deterministic tiếng Việt dựa trên n-gram từ và ký tự."""

    def __init__(self, embedding_dim: int = 384) -> None:
        self.embedding_dim = embedding_dim

    async def __call__(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            clean = (text or "").lower().strip()
            tokens = re.findall(r"\w+", clean)
            features = list(tokens)
            for i in range(len(tokens) - 1):
                features.append(f"{tokens[i]}_{tokens[i + 1]}")
            for tok in tokens:
                for j in range(max(0, len(tok) - 2)):
                    features.append(tok[j : j + 3])
            if not features:
                features = ["empty"]
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.embedding_dim
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                vectors[row_idx, idx] += sign
            norm = np.linalg.norm(vectors[row_idx])
            if norm > 0:
                vectors[row_idx] /= norm
        return vectors


class MockVietnameseLLM:
    """Giả lập LLM hiểu đúng prompt/delimiter của LightRAG 1.4.9 để chạy test offline."""

    async def __call__(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list | None = None,
        **kwargs,
    ) -> str:
        sys_text = system_prompt or ""
        full_prompt = f"{sys_text}\n{prompt}"

        if "high_level_keywords" in full_prompt and "low_level_keywords" in full_prompt:
            return self._extract_keywords(prompt)

        if "description_list" in full_prompt.lower() or "merged description" in full_prompt.lower() or "synthesize a single" in sys_text.lower():
            return self._summarize_descriptions(prompt)

        if "missed or incorrectly formatted" in prompt or "Based on the last extraction task" in prompt:
            return COMPLETION_DELIM

        if "Knowledge Graph Specialist" in sys_text or TUPLE_DELIM in sys_text or "---Task---" in prompt:
            source_chunk = self._extract_input_text_from_system(sys_text) or prompt
            return self._extract_kg(source_chunk)

        return self._answer_from_context(prompt, sys_text)

    @staticmethod
    def _extract_input_text_from_system(sys_text: str) -> str:
        if "---Real Data to be Processed---" in sys_text:
            tail = sys_text.split("---Real Data to be Processed---", 1)[1]
            if "Text:" in tail:
                tail = tail.split("Text:", 1)[1]
            return tail.strip().strip("`").strip()
        for marker in ("---Text---", "<Input>"):
            if marker in sys_text:
                tail = sys_text.split(marker)[-1]
                for end_marker in ("<Output>", "---Task---"):
                    if end_marker in tail:
                        tail = tail.split(end_marker)[0]
                return tail.strip().strip("`").strip()
        return sys_text

    def _extract_kg(self, text: str) -> str:
        lowered = text.lower()
        found_entities: Dict[str, Tuple[str, str]] = {}
        for name, etype, desc, aliases in KNOWN_ENTITIES:
            if any(alias in lowered for alias in aliases):
                found_entities[name] = (etype, desc)

        if not found_entities:
            candidates = re.findall(
                r"\b[A-ZĐÂĂÊÔƠƯ][a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]+(?:\s+[A-ZĐÂĂÊÔƠƯ][a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]+){0,3}",
                text,
            )
            for cand in dict.fromkeys(candidates):
                if len(cand) > 2:
                    found_entities[cand] = ("CONCEPT", f"{cand} được đề cập trong tài liệu Nhà Nguyễn.")
                if len(found_entities) >= 8:
                    break

        lines = [
            f"entity{TUPLE_DELIM}{name}{TUPLE_DELIM}{etype}{TUPLE_DELIM}{desc}"
            for name, (etype, desc) in found_entities.items()
        ]
        entity_set = set(found_entities.keys())
        added_rels = 0
        for src, tgt, kw, rdesc in KNOWN_RELATIONS:
            if src in entity_set and tgt in entity_set:
                lines.append(f"relation{TUPLE_DELIM}{src}{TUPLE_DELIM}{tgt}{TUPLE_DELIM}{kw}{TUPLE_DELIM}{rdesc}")
                added_rels += 1

        if added_rels == 0 and len(found_entities) >= 2:
            names = list(found_entities.keys())
            for i in range(len(names) - 1):
                lines.append(
                    f"relation{TUPLE_DELIM}{names[i]}{TUPLE_DELIM}{names[i + 1]}{TUPLE_DELIM}liên quan{TUPLE_DELIM}{names[i]} và {names[i + 1]} cùng xuất hiện trong bài viết."
                )

        lines.append(COMPLETION_DELIM)
        return "\n".join(lines)

    def _extract_keywords(self, prompt: str) -> str:
        lowered = prompt.lower()
        low_kw = [name for name, _, _, aliases in KNOWN_ENTITIES if any(alias in lowered for alias in aliases)]
        if not low_kw:
            words = re.findall(r"\b\w{3,}\b", prompt)
            low_kw = words[:4] if words else ["Nhà Nguyễn"]
        high_kw = ["Nhà Nguyễn", "lịch sử Việt Nam", "cải cách hành chính"]
        return json.dumps({"high_level_keywords": high_kw, "low_level_keywords": low_kw}, ensure_ascii=False)

    def _summarize_descriptions(self, prompt: str) -> str:
        lines = [ln.strip("- ").strip() for ln in prompt.splitlines() if len(ln.strip()) > 20]
        return " ".join(lines[:3])[:400] if lines else "Thực thể lịch sử triều Nguyễn."

    def _answer_from_context(self, prompt: str, sys_text: str) -> str:
        ctx_body = sys_text
        if "---Source Data---" in sys_text:
            ctx_body = sys_text.split("---Source Data---", 1)[1]
        if "---Response Format---" in ctx_body:
            ctx_body = ctx_body.split("---Response Format---", 1)[0]

        query_words = {w.lower() for w in re.findall(r"\w{3,}", prompt)}
        candidates: List[str] = []
        for ln in ctx_body.splitlines():
            s = ln.strip()
            if not s or s.startswith("```"):
                continue
            if s.startswith("{") and '"content"' in s:
                try:
                    obj = json.loads(s.rstrip(","))
                    if obj.get("content"):
                        candidates.append(str(obj["content"]))
                        continue
                except Exception:
                    pass
            if len(s) >= 25 and not s.startswith("{"):
                candidates.append(s)

        scored: List[Tuple[int, str]] = []
        for cand in candidates:
            words = {w.lower() for w in re.findall(r"\w{3,}", cand)}
            overlap = len(query_words & words)
            if overlap > 0:
                scored.append((overlap, cand))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return "[Mock GraphRAG] Hệ thống đã truy xuất các thực thể và quan hệ liên quan trong đồ thị tri thức Nhà Nguyễn."
        return " ".join(text[:350] for _, text in scored[:3])
