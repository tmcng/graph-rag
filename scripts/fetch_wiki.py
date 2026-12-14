"""Tải và làm sạch nội dung thuần (plain text) từ các bài Wikipedia tiếng Việt ra file JSON."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen

DEFAULT_WIKI_URLS: list[str] = [
    # Nhóm 1: Triều đại & 13 vị Hoàng đế nhà Nguyễn (14 bài)
    "https://vi.wikipedia.org/wiki/Nh%C3%A0_Nguy%E1%BB%85n",
    "https://vi.wikipedia.org/wiki/Gia_Long",
    "https://vi.wikipedia.org/wiki/Minh_M%E1%BA%A1ng",
    "https://vi.wikipedia.org/wiki/Thi%E1%BB%87u_Tr%E1%BB%8B",
    "https://vi.wikipedia.org/wiki/T%E1%BB%B1_%C4%90%E1%BB%A9c",
    "https://vi.wikipedia.org/wiki/D%E1%BB%A5c_%C4%90%E1%BB%A9c",
    "https://vi.wikipedia.org/wiki/Hi%E1%BB%87p_H%C3%B2a",
    "https://vi.wikipedia.org/wiki/Ki%E1%BA%BFn_Ph%C3%BAc",
    "https://vi.wikipedia.org/wiki/H%C3%A0m_Nghi",
    "https://vi.wikipedia.org/wiki/%C4%90%E1%BB%93ng_Kh%C3%A1nh",
    "https://vi.wikipedia.org/wiki/Th%C3%A0nh_Th%C3%A1i",
    "https://vi.wikipedia.org/wiki/Duy_T%C3%A2n",
    "https://vi.wikipedia.org/wiki/Kh%E1%BA%A3i_%C4%90%E1%BB%8Bnh",
    "https://vi.wikipedia.org/wiki/B%E1%BA%A3o_%C4%90%E1%BA%A1i",
    # Nhóm 2: Kinh đô, thiết chế, luật pháp & sử liệu (6 bài)
    "https://vi.wikipedia.org/wiki/Kinh_th%C3%A0nh_Hu%E1%BA%BF",
    "https://vi.wikipedia.org/wiki/Ho%C3%A0ng_th%C3%A0nh_Hu%E1%BA%BF",
    "https://vi.wikipedia.org/wiki/Qu%E1%BA%A7n_th%E1%BB%83_di_t%C3%ADch_C%E1%BB%91_%C4%91%C3%B4_Hu%E1%BA%BF",
    "https://vi.wikipedia.org/wiki/Qu%E1%BB%91c_s%E1%BB%AD_qu%C3%A1n_(nh%C3%A0_Nguy%E1%BB%85n)",
    "https://vi.wikipedia.org/wiki/%C4%90%E1%BA%A1i_Nam_th%E1%BB%B1c_l%E1%BB%A5c",
    "https://vi.wikipedia.org/wiki/Ho%C3%A0ng_Vi%E1%BB%87t_lu%E1%BA%ADt_l%E1%BB%87",
    # Nhóm 3: Danh thần, tướng lĩnh & sĩ phu tiêu biểu (11 bài)
    "https://vi.wikipedia.org/wiki/L%C3%AA_V%C4%83n_Duy%E1%BB%87t",
    "https://vi.wikipedia.org/wiki/Nguy%E1%BB%85n_C%C3%B4ng_Tr%E1%BB%A9",
    "https://vi.wikipedia.org/wiki/Nguy%E1%BB%85n_Tri_Ph%C6%B0%C6%A1ng",
    "https://vi.wikipedia.org/wiki/Phan_Thanh_Gi%E1%BA%A3n",
    "https://vi.wikipedia.org/wiki/Ho%C3%A0ng_Di%E1%BB%87u",
    "https://vi.wikipedia.org/wiki/Tr%C6%B0%C6%A1ng_%C4%90%E1%BB%8Bnh",
    "https://vi.wikipedia.org/wiki/Nguy%E1%BB%85n_Trung_Tr%E1%BB%B1c",
    "https://vi.wikipedia.org/wiki/Nguy%E1%BB%85n_Tr%C6%B0%E1%BB%9Dng_T%E1%BB%99",
    "https://vi.wikipedia.org/wiki/T%C3%B4n_Th%E1%BA%A5t_Thuy%E1%BA%BFt",
    "https://vi.wikipedia.org/wiki/Phan_%C4%90%C3%ACnh_Ph%C3%B9ng",
    "https://vi.wikipedia.org/wiki/Cao_Th%E1%BA%AFng",
    # Nhóm 4: Chiến dịch, hòa ước & phong trào kháng Pháp (9 bài)
    "https://vi.wikipedia.org/wiki/Chi%E1%BA%BFn_tranh_Ph%C3%A1p_%E2%80%93_%C4%90%E1%BA%A1i_Nam",
    "https://vi.wikipedia.org/wiki/Chi%E1%BA%BFn_d%E1%BB%8Bch_Nam_K%E1%BB%B3",
    "https://vi.wikipedia.org/wiki/Cu%E1%BB%99c_n%E1%BB%95i_d%E1%BA%ADy_L%C3%AA_V%C4%83n_Kh%C3%B4i",
    "https://vi.wikipedia.org/wiki/H%C3%B2a_%C6%B0%E1%BB%9Bc_Nh%C3%A2m_Tu%E1%BA%A5t_(1862)",
    "https://vi.wikipedia.org/wiki/Tr%E1%BA%ADn_th%C3%A0nh_H%C3%A0_N%E1%BB%99i_(1873)",
    "https://vi.wikipedia.org/wiki/Tr%E1%BA%ADn_th%C3%A0nh_H%C3%A0_N%E1%BB%99i_(1882)",
    "https://vi.wikipedia.org/wiki/H%C3%B2a_%C6%B0%E1%BB%9Bc_Qu%C3%BD_M%C3%B9i,_1883",
    "https://vi.wikipedia.org/wiki/Phong_tr%C3%A0o_C%E1%BA%A7n_V%C6%B0%C6%A1ng",
    "https://vi.wikipedia.org/wiki/Kh%E1%BB%9Fi_ngh%C4%A9a_H%C6%B0%C6%A1ng_Kh%C3%AA",
    # Nhóm 5 (Mở rộng lên cỡ Medium ~500-600k tokens): Nội trị, nhân vật, chiến dịch & phong trào liền mạch
    "https://vi.wikipedia.org/wiki/V%C3%B5_T%C3%A1nh",
    "https://vi.wikipedia.org/wiki/Ng%C3%B4_T%C3%B9ng_Ch%C3%A2u",
    "https://vi.wikipedia.org/wiki/Tr%E1%BB%8Bnh_Ho%C3%A0i_%C4%90%E1%BB%A9c",
    "https://vi.wikipedia.org/wiki/Tr%C6%B0%C6%A1ng_Minh_Gi%E1%BA%A3ng",
    "https://vi.wikipedia.org/wiki/Phan_B%C3%A1_V%C3%A0nh",
    "https://vi.wikipedia.org/wiki/N%C3%B4ng_V%C4%83n_V%C3%A2n",
    "https://vi.wikipedia.org/wiki/Chi%E1%BA%BFn_tranh_Vi%E1%BB%87t_%E2%80%93_Xi%C3%AAm_(1833%E2%80%931834)",
    "https://vi.wikipedia.org/wiki/T%E1%BB%AB_D%E1%BB%A5",
    "https://vi.wikipedia.org/wiki/Nguy%E1%BB%85n_V%C4%83n_T%C6%B0%E1%BB%9Dng",
    "https://vi.wikipedia.org/wiki/Kh%C3%A2m_%C4%91%E1%BB%8Bnh_Vi%E1%BB%87t_s%E1%BB%AD_Th%C3%B4ng_gi%C3%A1m_c%C6%B0%C6%A1ng_m%E1%BB%A5c",
    "https://vi.wikipedia.org/wiki/Chi%E1%BA%BFn_d%E1%BB%8Bch_B%E1%BA%AFc_K%E1%BB%B3",
    "https://vi.wikipedia.org/wiki/Tr%E1%BA%ADn_C%E1%BA%A7u_Gi%E1%BA%A5y_(1873)",
    "https://vi.wikipedia.org/wiki/Tr%E1%BA%ADn_C%E1%BA%A7u_Gi%E1%BA%A5y_(1883)",
    "https://vi.wikipedia.org/wiki/H%C3%B2a_%C6%B0%E1%BB%9Bc_Gi%C3%A1p_Tu%E1%BA%A5t_(1874)",
    "https://vi.wikipedia.org/wiki/H%C3%B2a_%C6%B0%E1%BB%9Bc_Gi%C3%A1p_Th%C3%A2n_(1884)",
    "https://vi.wikipedia.org/wiki/Qu%C3%A2n_C%E1%BB%9D_%C4%90en",
    "https://vi.wikipedia.org/wiki/L%C6%B0u_V%C4%A9nh_Ph%C3%BAc",
    "https://vi.wikipedia.org/wiki/Kh%E1%BB%9Fi_ngh%C4%A9a_Ba_%C4%90%C3%ACnh",
    "https://vi.wikipedia.org/wiki/Kh%E1%BB%9Fi_ngh%C4%A9a_B%C3%A3i_S%E1%BA%ADy",
    "https://vi.wikipedia.org/wiki/Nguy%E1%BB%85n_Thi%E1%BB%87n_Thu%E1%BA%ADt",
    "https://vi.wikipedia.org/wiki/Nguy%E1%BB%85n_Quang_B%C3%ADch",
    "https://vi.wikipedia.org/wiki/T%E1%BB%91ng_Duy_T%C3%A2n",
    "https://vi.wikipedia.org/wiki/Kh%E1%BB%9Fi_ngh%C4%A9a_Y%C3%AAn_Th%E1%BA%BF",
    "https://vi.wikipedia.org/wiki/Ho%C3%A0ng_Hoa_Th%C3%A1m",
    "https://vi.wikipedia.org/wiki/Phan_B%E1%BB%99i_Ch%C3%A2u",
    "https://vi.wikipedia.org/wiki/Phan_Ch%C3%A2u_Trinh",
    "https://vi.wikipedia.org/wiki/Phong_tr%C3%A0o_%C4%90%C3%B4ng_Du",
    "https://vi.wikipedia.org/wiki/Phong_tr%C3%A0o_Duy_T%C3%A2n",
    "https://vi.wikipedia.org/wiki/%C4%90%C3%B4ng_Kinh_Ngh%C4%A9a_Th%E1%BB%A5c",
    "https://vi.wikipedia.org/wiki/Th%C3%A1i_Phi%C3%AAn",
    "https://vi.wikipedia.org/wiki/Tr%E1%BA%A7n_Cao_V%C3%A2n",
    "https://vi.wikipedia.org/wiki/Nam_Ph%C6%B0%C6%A1ng_Ho%C3%A0ng_h%E1%BA%ADu",
    "https://vi.wikipedia.org/wiki/Ph%C3%A1p_thu%E1%BB%99c",
    "https://vi.wikipedia.org/wiki/Li%C3%AAn_bang_%C4%90%C3%B4ng_D%C6%B0%C6%A1ng",
]

IGNORED_SECTIONS = {
    "xem thêm",
    "chú thích",
    "tham khảo",
    "tài liệu tham khảo",
    "nguồn tham khảo",
    "sách tham khảo",
    "liên kết ngoài",
    "đọc thêm",
    "thư mục",
    "ghi chú",
    "chú giải",
    "tham chiếu",
    "nguồn",
    "cước chú",
    "hình ảnh",
    "thư viện ảnh",
}

HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
BRACKET_NOISE_RE = re.compile(
    r"\[(?:cần dẫn nguồn|cần chú thích|sửa(?:\s*\|\s*sửa mã nguồn)?|\d+)\]",
    flags=re.IGNORECASE,
)


def extract_title_from_input(entry: str) -> str:
    """Trích xuất tiêu đề bài viết từ URL Wikipedia hoặc chuỗi tiêu đề thuần."""
    raw = entry.strip()
    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        path = parsed.path
        if "/wiki/" in path:
            title_part = path.split("/wiki/", 1)[1]
            return unquote(title_part).replace("_", " ").strip()
    return unquote(raw).replace("_", " ").strip()


def fetch_wikipedia_extract(title: str, timeout: int = 30) -> dict[str, Any]:
    """Gọi MediaWiki TextExtracts API để lấy văn bản thuần của một bài viết."""
    api_url = (
        "https://vi.wikipedia.org/w/api.php"
        "?action=query&prop=extracts|info"
        "&explaintext=1&exsectionformat=wiki"
        "&inprop=url&redirects=1&format=json"
        f"&titles={quote(title)}"
    )
    req = Request(
        api_url,
        headers={"User-Agent": "GraphRAGDataCollector/1.0 (https://vi.wikipedia.org)"},
    )
    with urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    pages = payload.get("query", {}).get("pages", {})
    if not pages:
        raise ValueError(f"Không nhận được dữ liệu trang cho: {title}")

    page = next(iter(pages.values()))
    if "missing" in page:
        raise ValueError(f"Bài viết không tồn tại trên vi.wikipedia.org: {title}")

    return {
        "title": str(page.get("title") or title).strip(),
        "url": str(page.get("fullurl") or "").strip(),
        "raw_extract": str(page.get("extract") or ""),
    }


def _clean_text_block(text: str) -> str:
    """Làm sạch các ký tự thừa và khoảng trắng trong một đoạn văn bản."""
    cleaned = text.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    cleaned = BRACKET_NOISE_RE.sub("", cleaned)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in cleaned.splitlines()]
    joined = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", joined)


def clean_wiki_extract(raw_extract: str) -> str:
    """Loại bỏ các mục phụ lục (Xem thêm, Tham khảo, Chú thích...) và mục rỗng."""
    sections: list[tuple[int, str, list[str]]] = []
    current_level = 1
    current_heading = ""
    current_lines: list[str] = []

    for line in raw_extract.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            sections.append((current_level, current_heading, current_lines))
            current_level = len(match.group(1))
            current_heading = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)
    sections.append((current_level, current_heading, current_lines))

    # Lọc bỏ các mục thuộc danh sách phụ lục (kể cả các mục con bên dưới nó)
    filtered: list[tuple[int, str, str]] = []
    skip_until_level: int | None = None
    for level, heading, lines in sections:
        if skip_until_level is not None:
            if level > skip_until_level:
                continue
            skip_until_level = None

        normalized_heading = re.sub(r"\s+", " ", heading).strip().lower()
        if heading and normalized_heading in IGNORED_SECTIONS:
            skip_until_level = level
            continue

        body = _clean_text_block("\n".join(lines))
        filtered.append((level, heading, body))

    # Chỉ giữ lại heading nếu bản thân nó có nội dung hoặc có mục con có nội dung
    keep_flags = [False] * len(filtered)
    for i, (level, heading, body) in enumerate(filtered):
        if body:
            keep_flags[i] = True
            continue
        if not heading:
            continue
        for j in range(i + 1, len(filtered)):
            next_level, _, next_body = filtered[j]
            if next_level <= level:
                break
            if next_body:
                keep_flags[i] = True
                break

    output_parts: list[str] = []
    for keep, (_, heading, body) in zip(keep_flags, filtered):
        if not keep:
            continue
        if heading and body:
            output_parts.append(f"{heading}\n{body}")
        elif heading:
            output_parts.append(heading)
        elif body:
            output_parts.append(body)

    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(output_parts)).strip()


def load_url_list(urls_file: Path | None) -> list[str]:
    """Đọc danh sách URL/tiêu đề từ file hoặc dùng mặc định 40 bài triều Nguyễn."""
    if urls_file is None:
        return list(DEFAULT_WIKI_URLS)
    lines = [
        line.strip()
        for line in urls_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"File URL rỗng: {urls_file}")
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lấy nội dung sạch từ Wikipedia tiếng Việt và lưu ra file JSON."
    )
    parser.add_argument(
        "--urls-file",
        type=Path,
        default=None,
        help="File .txt chứa danh sách URL hoặc tiêu đề Wikipedia (mỗi dòng một bài).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/wiki_nha_nguyen.json"),
        help="Đường dẫn file JSON đầu ra (mặc định: data/wiki_nha_nguyen.json).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Thời gian nghỉ (giây) giữa các request API (mặc định: 0.1).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số bài cần tải (dùng khi test nhanh).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = load_url_list(args.urls_file)
    if args.limit is not None:
        entries = entries[: max(0, args.limit)]

    records: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    for idx, entry in enumerate(entries, start=1):
        title_query = extract_title_from_input(entry)
        page_data = fetch_wikipedia_extract(title_query)
        canonical_title = page_data["title"]
        if canonical_title in seen_titles:
            print(f"[{idx}/{len(entries)}] Bỏ qua bài trùng: {canonical_title}")
            continue
        seen_titles.add(canonical_title)

        cleaned_content = clean_wiki_extract(page_data["raw_extract"])
        records.append(
            {
                "id": len(records) + 1,
                "title": canonical_title,
                "url": page_data["url"],
                "content": cleaned_content,
            }
        )
        print(
            f"[{idx}/{len(entries)}] OK: {canonical_title} ({len(cleaned_content):,} ký tự)"
        )
        if args.delay > 0 and idx < len(entries):
            time.sleep(args.delay)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nĐã lưu {len(records)} bài vào: {args.output}")


if __name__ == "__main__":
    main()
