"""Baseline RAG Pipeline triển khai đầy đủ 5 khối theo kiến trúc đồ án:
1. Chunking (RecursiveCharacterTextSplitter + metadata tên bài)
2. Embedding (BAAI/bge-m3) & Vector Store (FAISS tách riêng build_index / load_index)
3. Reranker (BAAI/bge-reranker-v2-m3 với cờ bật/tắt use_rerank)
4. Gọi LLM linh hoạt chuẩn thư viện openai (Ollama / OpenAI / Gemini / Groq qua .env)
5. Đo latency_seconds bằng time.perf_counter() và token_usage từng câu hỏi
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    from .config import PROJECT_ROOT, RAGConfig
except ImportError:
    from config import PROJECT_ROOT, RAGConfig

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".json"}
INDEX_FILENAME = "index.faiss"
CHUNKS_FILENAME = "chunks.json"
META_FILENAME = "index_meta.json"


# ==============================================================================
# HELPERS: METADATA INDEX & FORMAT NGỮ CẢNH RETRIEVAL
# ==============================================================================


def _compute_rel_data_dir(data_dir: Path) -> Optional[str]:
    """Trả về đường dẫn tương đối so với PROJECT_ROOT nếu nằm trong repo (tránh sai khác giữa các máy)."""
    try:
        return str(data_dir.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return None


def read_index_meta(index_dir: str | Path) -> dict[str, Any]:
    """Đọc file index_meta.json nếu tồn tại, trả về dict rỗng nếu chưa có."""
    meta_path = Path(index_dir) / META_FILENAME
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Không đọc được '%s': %s", meta_path, exc)
        return {}


def is_same_data_dir(index_meta: dict[str, Any], target_data_dir: str | Path) -> bool:
    """Kiểm tra `target_data_dir` có khớp thư mục dữ liệu đã dùng để build index hay không."""
    if not index_meta:
        return True
    target_path = Path(target_data_dir).resolve()

    saved_abs = index_meta.get("data_dir")
    if saved_abs:
        try:
            if Path(saved_abs).resolve() == target_path:
                return True
        except Exception:
            pass

    saved_rel = index_meta.get("data_dir_rel")
    target_rel = _compute_rel_data_dir(target_path)
    if saved_rel and target_rel and saved_rel == target_rel:
        return True

    return False


def get_index_incompatibility_reasons(
    index_meta: dict[str, Any],
    config: RAGConfig,
    expected_data_dir: Optional[str | Path] = None,
) -> list[str]:
    """Kiểm tra đồng bộ giữa `index_meta.json` và `RAGConfig` (data_dir, embedding_model, chunking)."""
    if not index_meta:
        return []

    reasons: list[str] = []
    target_data_dir = expected_data_dir if expected_data_dir is not None else config.data_dir
    if not is_same_data_dir(index_meta, target_data_dir):
        reasons.append(
            f"data_dir (cũ='{index_meta.get('data_dir')}' != mới='{Path(target_data_dir).resolve()}')"
        )

    saved_model = index_meta.get("embedding_model")
    if saved_model and saved_model != config.embedding_model:
        reasons.append(f"embedding_model (cũ='{saved_model}' != mới='{config.embedding_model}')")

    saved_chunk_size = index_meta.get("chunk_size")
    if saved_chunk_size is not None and int(saved_chunk_size) != int(config.chunk_size):
        reasons.append(f"chunk_size (cũ={saved_chunk_size} != mới={config.chunk_size})")

    saved_chunk_overlap = index_meta.get("chunk_overlap")
    if saved_chunk_overlap is not None and int(saved_chunk_overlap) != int(config.chunk_overlap):
        reasons.append(f"chunk_overlap (cũ={saved_chunk_overlap} != mới={config.chunk_overlap})")

    return reasons


def is_index_compatible(
    index_meta: dict[str, Any],
    config: RAGConfig,
    expected_data_dir: Optional[str | Path] = None,
) -> bool:
    """Trả về True nếu FAISS index tương thích hoàn toàn với cấu hình hiện tại."""
    return len(get_index_incompatibility_reasons(index_meta, config, expected_data_dir)) == 0


def format_chunk_for_retrieval(chunk: dict[str, Any]) -> str:
    """Ghép tiêu đề bài viết vào đầu đoạn khi embed/rerank để tránh mất ngữ cảnh ở các chunk giữa bài."""
    text = str(chunk.get("text", "")).strip()
    title = str(chunk.get("metadata", {}).get("title", "")).strip()
    if not title:
        return text
    # Tránh lặp tiêu đề ở chunk đầu tiên vốn đã bắt đầu bằng tiêu đề bài viết
    first_line = text.splitlines()[0].lstrip("#").strip() if text else ""
    if first_line.lower() == title.lower():
        return text
    return f"{title}\n{text}"


# ==============================================================================
# KHỐI 1: ĐỌC TÀI LIỆU & CHIA ĐOẠN (CHUNKING)
# ==============================================================================


def _extract_title_from_text(text: str, fallback_stem: str) -> str:
    """Trích xuất tên bài viết từ dòng tiêu đề đầu tiên hoặc tên file."""
    lines = [line.strip() for line in text.splitlines()]
    non_empty_indices = [idx for idx, line in enumerate(lines) if line]
    if non_empty_indices:
        first_idx = non_empty_indices[0]
        first_line = lines[first_idx].lstrip("#").strip()
        # Coi là tiêu đề nếu dòng đầu ngắn và (là Markdown heading hoặc có dòng trống ngăn cách)
        is_md_heading = lines[first_idx].startswith("#")
        has_blank_after = (first_idx + 1 < len(lines)) and (lines[first_idx + 1] == "")
        if first_line and len(first_line) <= 120 and (is_md_heading or has_blank_after):
            return first_line
    return fallback_stem.replace("_", " ").replace("-", " ").strip()


def _read_single_file(file_path: Path, root_dir: Path) -> list[dict[str, Any]]:
    """Đọc một file (.txt, .md hoặc .json) và chuẩn hóa về danh sách tài liệu thô."""
    suffix = file_path.suffix.lower()
    rel_path = str(file_path.relative_to(root_dir)).replace("\\", "/")

    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8-sig").strip()
        if not content:
            return []
        title = _extract_title_from_text(content, file_path.stem)
        return [
            {
                "text": content,
                "metadata": {
                    "title": title,
                    "source": file_path.name,
                    "file_path": rel_path,
                },
            }
        ]

    if suffix == ".json":
        raw_data = json.loads(file_path.read_text(encoding="utf-8-sig"))
        records = raw_data if isinstance(raw_data, list) else [raw_data]
        docs: list[dict[str, Any]] = []
        for idx, item in enumerate(records):
            if not isinstance(item, dict):
                continue
            text = (
                item.get("text")
                or item.get("content")
                or item.get("body")
                or item.get("passage")
                or ""
            )
            text = str(text).strip()
            if not text:
                continue
            title = str(
                item.get("title")
                or item.get("name")
                or f"{file_path.stem}_{idx}"
            ).strip()
            docs.append(
                {
                    "text": text,
                    "metadata": {
                        "title": title,
                        "source": file_path.name,
                        "file_path": rel_path,
                    },
                }
            )
        return docs

    return []


def _create_text_splitter(chunk_size: int, chunk_overlap: int) -> Any:
    """Khởi tạo RecursiveCharacterTextSplitter với keep_separator='end' để giữ dấu câu ở cuối câu."""
    kwargs: dict[str, Any] = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "separators": ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        "length_function": len,
    }
    try:
        sig = inspect.signature(RecursiveCharacterTextSplitter.__init__)
        if "keep_separator" in sig.parameters:
            return RecursiveCharacterTextSplitter(**kwargs, keep_separator="end")
    except (TypeError, ValueError):
        pass
    return RecursiveCharacterTextSplitter(**kwargs)


def load_and_chunk_documents(
    data_dir: str | Path,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[dict[str, Any]]:
    """Đọc toàn bộ file văn bản trong thư mục `data_dir` và cắt đoạn bằng RecursiveCharacterTextSplitter.

    Tham số `data_dir` được truyền linh hoạt để dễ dàng chuyển từ `data_mock/` sang `data_real/`.
    Mỗi chunk giữ lại đầy đủ metadata tên bài viết (`title`), tên file (`source`), `file_path`, `chunk_id`.
    """
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"Tham số chunking không hợp lệ: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}."
        )

    root_dir = Path(data_dir)
    if not root_dir.exists() or not root_dir.is_dir():
        raise FileNotFoundError(f"Thư mục dữ liệu không tồn tại: {root_dir}")

    files = sorted(
        p
        for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.name.startswith(".")
    )
    if not files:
        raise ValueError(
            f"Không tìm thấy file tài liệu nào ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) trong: {root_dir}"
        )

    splitter = _create_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    all_chunks: list[dict[str, Any]] = []
    global_chunk_id = 0

    for file_path in files:
        raw_docs = _read_single_file(file_path, root_dir)
        for doc in raw_docs:
            pieces = splitter.split_text(doc["text"])
            cleaned_pieces = [p.strip() for p in pieces if p and p.strip()]
            total_in_doc = len(cleaned_pieces)
            for local_idx, cleaned in enumerate(cleaned_pieces):
                all_chunks.append(
                    {
                        "chunk_id": global_chunk_id,
                        "text": cleaned,
                        "metadata": {
                            "title": doc["metadata"]["title"],
                            "source": doc["metadata"]["source"],
                            "file_path": doc["metadata"]["file_path"],
                            "chunk_index_in_doc": local_idx,
                            "total_chunks_in_doc": total_in_doc,
                        },
                    }
                )
                global_chunk_id += 1

    if not all_chunks:
        raise ValueError(f"Không trích xuất được đoạn văn bản hợp lệ nào từ thư mục: {root_dir}")

    logger.info(
        "Đã đọc %d file từ '%s' -> tạo %d chunks (chunk_size=%d, chunk_overlap=%d).",
        len(files),
        root_dir,
        len(all_chunks),
        chunk_size,
        chunk_overlap,
    )
    return all_chunks


# ==============================================================================
# HELPER: TRÍCH XUẤT TOKEN USAGE (OPENAI API & OLLAMA)
# ==============================================================================


def _extract_token_usage(response: Any) -> dict[str, Any]:
    """Lấy số token chính xác từ response.usage (OpenAI-compatible) hoặc prompt_eval_count/eval_count (Ollama)."""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    usage_source = "unavailable"

    # 1. Chuẩn OpenAI API (OpenAI, Gemini, Groq, Ollama /v1 bản mới)
    usage = getattr(response, "usage", None)
    if usage is not None:
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            total_tokens = usage.get("total_tokens")
            if prompt_tokens is None and "prompt_eval_count" in usage:
                prompt_tokens = usage.get("prompt_eval_count")
            if completion_tokens is None and "eval_count" in usage:
                completion_tokens = usage.get("eval_count")
        else:
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            total_tokens = getattr(usage, "total_tokens", None)

        if prompt_tokens is not None or completion_tokens is not None:
            usage_source = "openai_usage"

    # 2. Fallback cho các trường native của Ollama (prompt_eval_count / eval_count)
    if prompt_tokens is None and completion_tokens is None:
        raw_dict: dict[str, Any] = {}
        if isinstance(response, dict):
            raw_dict = response
        else:
            extra = getattr(response, "model_extra", None)
            if isinstance(extra, dict):
                raw_dict.update(extra)
            if hasattr(response, "model_dump"):
                try:
                    dumped = response.model_dump()
                    if isinstance(dumped, dict):
                        raw_dict.update(dumped)
                except Exception:
                    pass

        p_eval = getattr(response, "prompt_eval_count", None)
        if p_eval is None:
            p_eval = raw_dict.get("prompt_eval_count")
        e_eval = getattr(response, "eval_count", None)
        if e_eval is None:
            e_eval = raw_dict.get("eval_count")

        if p_eval is not None or e_eval is not None:
            prompt_tokens = int(p_eval or 0)
            completion_tokens = int(e_eval or 0)
            total_tokens = prompt_tokens + completion_tokens
            usage_source = "ollama_eval_count"

    p_val = int(prompt_tokens) if prompt_tokens is not None else 0
    c_val = int(completion_tokens) if completion_tokens is not None else 0
    t_val = int(total_tokens) if total_tokens is not None else (p_val + c_val)

    return {
        "prompt_tokens": p_val,
        "completion_tokens": c_val,
        "total_tokens": t_val,
        "source": usage_source,
    }


# ==============================================================================
# CLASS CHÍNH: BaselineRAG (5 KHỐI HOÀN CHỈNH)
# ==============================================================================


class BaselineRAG:
    """Hệ thống Baseline RAG chuẩn để đối chứng với GraphRAG.

    Các hàm công khai chính:
    - load_and_chunk_documents(data_dir): Khối 1 - Chunking
    - build_index(data_dir, index_dir): Khối 2a - Tạo & lưu FAISS index xuống ổ cứng
    - load_index(index_dir): Khối 2b - Tải nhanh FAISS index từ ổ cứng (không embed lại)
    - retrieve(question, top_k): Khối 2c - Truy xuất vector top_k đoạn
    - rerank(question, candidates, top_n): Khối 3 - Chấm lại điểm bằng BAAI/bge-reranker-v2-m3
    - call_llm(question, contexts): Khối 4 - Gọi LLM chuẩn OpenAI SDK (.env)
    - query(question, use_rerank=...): Khối 5 - Chạy end-to-end + đo latency & token
    """

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        embedder: Any = None,
        reranker: Any = None,
        llm_client: Any = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.config.validate()

        # Lazy-load các model nặng (chỉ tải khi cần, hoặc nhận từ bên ngoài cho cache/test)
        self._embedder = embedder
        self._embedding_client: Any = None
        self._reranker = reranker
        self._llm_client = llm_client

        # Trạng thái FAISS index trong RAM
        self.index: Any = None
        self.chunks: list[dict[str, Any]] = []
        self.index_meta: dict[str, Any] = {}

    # --------------------------------------------------------------------------
    # Lazy loaders cho Embedding, Reranker và LLM Client (có FP16 trên CUDA)
    # --------------------------------------------------------------------------

    def _should_use_fp16(self) -> bool:
        return bool(self.config.use_fp16 and self.config.device.lower().startswith("cuda"))

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            if self.config.embedding_provider == "api":
                return self._get_embedding_client()

            from sentence_transformers import SentenceTransformer

            use_fp16 = self._should_use_fp16()
            logger.info(
                "Đang tải mô hình embedding '%s' trên thiết bị '%s' (fp16=%s)...",
                self.config.embedding_model,
                self.config.device,
                use_fp16,
            )
            init_kwargs: dict[str, Any] = {"device": self.config.device}
            if use_fp16:
                try:
                    import torch

                    sig = inspect.signature(SentenceTransformer.__init__)
                    if "model_kwargs" in sig.parameters:
                        init_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
                except Exception:
                    pass

            self._embedder = SentenceTransformer(self.config.embedding_model, **init_kwargs)
        return self._embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            use_fp16 = self._should_use_fp16()
            logger.info(
                "Đang tải mô hình reranker '%s' trên thiết bị '%s' (fp16=%s, max_length=%d)...",
                self.config.reranker_model,
                self.config.device,
                use_fp16,
                self.config.reranker_max_length,
            )
            init_kwargs: dict[str, Any] = {"device": self.config.device}
            try:
                sig = inspect.signature(CrossEncoder.__init__)
                params = sig.parameters

                if "max_length" in params:
                    init_kwargs["max_length"] = self.config.reranker_max_length

                if use_fp16:
                    import torch

                    if "model_kwargs" in params:
                        init_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
                    elif "automodel_args" in params:
                        init_kwargs["automodel_args"] = {"torch_dtype": torch.float16}

                # Chuẩn hóa điểm rerank về [0, 1] qua Sigmoid (tránh raw logits gây lỗi st.progress)
                if self.config.normalize_rerank_scores:
                    import torch

                    if "activation_fn" in params:
                        init_kwargs["activation_fn"] = torch.nn.Sigmoid()
                    elif "default_activation_function" in params:
                        init_kwargs["default_activation_function"] = torch.nn.Sigmoid()
            except Exception:
                pass

            self._reranker = CrossEncoder(self.config.reranker_model, **init_kwargs)
        return self._reranker

    def warmup(self, use_rerank: Optional[bool] = None) -> dict[str, float]:
        """Nạp trước Embedding model (và Reranker nếu bật) để loại bỏ cold-start khỏi latency_seconds."""
        active_use_rerank = self.config.use_rerank if use_rerank is None else bool(use_rerank)
        t_total = time.perf_counter()

        t_emb = time.perf_counter()
        self._get_embedder()
        embedder_load_seconds = round(time.perf_counter() - t_emb, 4)

        reranker_load_seconds = 0.0
        if active_use_rerank:
            t_rerank = time.perf_counter()
            self._get_reranker()
            reranker_load_seconds = round(time.perf_counter() - t_rerank, 4)

        return {
            "embedder_load_seconds": embedder_load_seconds,
            "reranker_load_seconds": reranker_load_seconds,
            "total_warmup_seconds": round(time.perf_counter() - t_total, 4),
        }

    def _get_embedding_client(self) -> Any:
        if self._embedding_client is None:
            from openai import OpenAI

            self._embedding_client = OpenAI(
                base_url=self.config.embedding_base_url,
                api_key=self.config.embedding_api_key,
                timeout=self.config.timeout,
                max_retries=4,
            )
        return self._embedding_client

    def _get_llm_client(self) -> Any:
        if self._llm_client is None:
            from openai import OpenAI

            self._llm_client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout,
                max_retries=4,
            )
        return self._llm_client

    def _encode_via_api(self, texts: list[str]) -> np.ndarray:
        """Gọi OpenAI-compatible Embeddings API theo từng batch (tối ưu 100 chunk/request, có backoff khi 429)."""
        client = self._get_embedding_client()
        batch_size = self.config.embedding_batch_size
        vectors: list[list[float]] = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for batch_idx, start in enumerate(range(0, len(texts), batch_size), start=1):
            batch = texts[start : start + batch_size]
            response = None
            for attempt in range(5):
                try:
                    response = client.embeddings.create(
                        model=self.config.embedding_model,
                        input=batch,
                    )
                    break
                except Exception as exc:
                    is_rate_limit = "429" in str(exc) or "RateLimit" in type(exc).__name__
                    if not is_rate_limit or attempt == 4:
                        raise
                    wait_sec = 5.0 * (2**attempt)
                    logger.warning(
                        "Embedding API bị 429 ở batch %d/%d -> đợi %.1fs rồi thử lại...",
                        batch_idx,
                        total_batches,
                        wait_sec,
                    )
                    time.sleep(wait_sec)

            assert response is not None
            if all(getattr(item, "index", None) is not None for item in response.data):
                data_sorted = sorted(response.data, key=lambda item: item.index)
            else:
                data_sorted = list(response.data)
            vectors.extend(item.embedding for item in data_sorted)

            # Giữ nhịp dưới 100 RPM nếu có nhiều batch liên tiếp
            if batch_idx < total_batches:
                time.sleep(0.65)

        return np.asarray(vectors, dtype=np.float32)

    def _encode_texts(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Encode danh sách văn bản (local SentenceTransformer hoặc API) và chuẩn hóa L2."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self._embedder is None and self.config.embedding_provider == "api":
            embeddings = self._encode_via_api(texts)
        else:
            embedder = self._get_embedder()
            embeddings = embedder.encode(
                texts,
                batch_size=self.config.embedding_batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        # Đảm bảo chuẩn hóa L2 (phòng trường hợp custom/mock embedder không tự normalize)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = arr / norms
        return np.ascontiguousarray(arr, dtype=np.float32)

    # --------------------------------------------------------------------------
    # KHỐI 1: CHUNKING (Wrapper trên class)
    # --------------------------------------------------------------------------

    def load_and_chunk_documents(
        self,
        data_dir: Optional[str | Path] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Đọc và chia đoạn toàn bộ tài liệu trong `data_dir`."""
        target_dir = Path(data_dir) if data_dir is not None else self.config.data_dir
        c_size = chunk_size if chunk_size is not None else self.config.chunk_size
        c_overlap = chunk_overlap if chunk_overlap is not None else self.config.chunk_overlap
        return load_and_chunk_documents(
            data_dir=target_dir,
            chunk_size=c_size,
            chunk_overlap=c_overlap,
        )

    # --------------------------------------------------------------------------
    # KHỐI 2: EMBEDDING (BAAI/bge-m3) & FAISS VECTOR STORE (BUILD / LOAD)
    # --------------------------------------------------------------------------

    def build_index(
        self,
        data_dir: Optional[str | Path] = None,
        index_dir: Optional[str | Path] = None,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        """Đọc dữ liệu từ `data_dir`, embed bằng BAAI/bge-m3 và lưu FAISS index xuống `index_dir`.

        Hàm này được tách riêng hoàn toàn với `load_index()` để chỉ cần chạy 1 lần khi tạo/cập nhật dữ liệu.
        """
        import faiss

        t0 = time.perf_counter()
        source_dir = Path(data_dir) if data_dir is not None else self.config.data_dir
        target_index_dir = Path(index_dir) if index_dir is not None else self.config.index_dir
        target_index_dir.mkdir(parents=True, exist_ok=True)

        chunks = self.load_and_chunk_documents(data_dir=source_dir)
        # Ghép tiêu đề bài viết khi tạo vector để các chunk giữa bài không bị mất ngữ cảnh chủ thể
        texts_for_embedding = [format_chunk_for_retrieval(c) for c in chunks]

        logger.info("Đang tạo vector embedding cho %d chunks...", len(texts_for_embedding))
        embeddings = self._encode_texts(texts_for_embedding, show_progress=show_progress)
        dimension = int(embeddings.shape[1])

        # IndexFlatIP trên vector đã chuẩn hóa L2 tương đương Cosine Similarity chính xác 100%
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        # Lưu file FAISS bằng serialize_index để an toàn tuyệt đối với đường dẫn Unicode trên Windows
        index_path = target_index_dir / INDEX_FILENAME
        chunks_path = target_index_dir / CHUNKS_FILENAME
        meta_path = target_index_dir / META_FILENAME

        serialized_index = faiss.serialize_index(index)
        index_path.write_bytes(serialized_index.tobytes())

        chunks_path.write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        build_seconds = round(time.perf_counter() - t0, 4)
        meta = {
            "embedding_model": self.config.embedding_model,
            "dimension": dimension,
            "num_chunks": len(chunks),
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "include_title_in_embedding": True,
            "data_dir": str(source_dir.resolve()),
            "data_dir_rel": _compute_rel_data_dir(source_dir),
            "build_seconds": build_seconds,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        self.index = index
        self.chunks = chunks
        self.index_meta = meta

        logger.info(
            "Đã build và lưu FAISS index thành công tại '%s' (%d chunks, dim=%d, %.2fs).",
            target_index_dir,
            len(chunks),
            dimension,
            build_seconds,
        )
        return meta

    def load_index(
        self,
        index_dir: Optional[str | Path] = None,
        expected_data_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Nạp FAISS index và metadata chunks đã lưu trên ổ cứng (KHÔNG embed lại tài liệu).

        Dùng trực tiếp khi mở ứng dụng Streamlit hoặc chạy batch evaluation.
        """
        import faiss

        target_index_dir = Path(index_dir) if index_dir is not None else self.config.index_dir
        index_path = target_index_dir / INDEX_FILENAME
        chunks_path = target_index_dir / CHUNKS_FILENAME

        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy FAISS index tại '{target_index_dir}'. "
                "Hãy gọi build_index(data_dir) trước để tạo index."
            )

        raw_bytes = index_path.read_bytes()
        index = faiss.deserialize_index(np.frombuffer(raw_bytes, dtype=np.uint8))
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        meta = read_index_meta(target_index_dir)

        incompatibilities = get_index_incompatibility_reasons(
            index_meta=meta,
            config=self.config,
            expected_data_dir=expected_data_dir,
        )
        if incompatibilities:
            logger.warning(
                "Cảnh báo: FAISS index tại '%s' không khớp cấu hình hiện tại (%s). "
                "Hãy gọi build_index(data_dir) hoặc dùng cờ --rebuild nếu muốn đồng bộ lại.",
                target_index_dir,
                "; ".join(incompatibilities),
            )

        if index.ntotal != len(chunks):
            raise ValueError(
                f"Index không đồng bộ: FAISS có {index.ntotal} vector nhưng chunks.json có {len(chunks)} đoạn."
            )

        self.index = index
        self.chunks = chunks
        self.index_meta = meta

        logger.info(
            "Đã nạp FAISS index từ '%s' (%d chunks, dim=%d).",
            target_index_dir,
            len(chunks),
            index.d,
        )
        return meta

    def is_index_loaded(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    # --------------------------------------------------------------------------
    # KHỐI 2c & KHỐI 3: RETRIEVAL (TOP_K) & RERANKER (BAAI/bge-reranker-v2-m3)
    # --------------------------------------------------------------------------

    def retrieve(self, question: str, top_k: Optional[int] = None) -> list[dict[str, Any]]:
        """Truy xuất top_k đoạn văn bản gần nhất từ FAISS vector store."""
        if not self.is_index_loaded():
            raise RuntimeError(
                "Chưa nạp FAISS index. Hãy gọi load_index() hoặc build_index() trước khi truy vấn."
            )

        k = top_k if top_k is not None else self.config.top_k
        if k <= 0:
            raise ValueError(f"top_k phải >= 1 (nhận {k}).")
        k = min(k, len(self.chunks))

        query_vec = self._encode_texts([question], show_progress=False)
        scores, indices = self.index.search(query_vec, k)

        candidates: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if int(idx) < 0 or int(idx) >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]
            candidates.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "metadata": dict(chunk["metadata"]),
                    "vector_score": round(float(score), 6),
                    "rank_vector": rank,
                    "rerank_score": None,
                }
            )
        return candidates

    def rerank(
        self,
        question: str,
        candidates: list[dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Chấm lại điểm các đoạn ứng viên bằng BAAI/bge-reranker-v2-m3 và giữ top_n đoạn tốt nhất."""
        if not candidates:
            return []

        n = top_n if top_n is not None else self.config.top_n
        if n <= 0:
            raise ValueError(f"top_n phải >= 1 (nhận {n}).")

        reranker = self._get_reranker()
        # Ghép tiêu đề bài viết vào đoạn văn bản khi rerank để đồng bộ với bước embedding
        pairs = [(question, format_chunk_for_retrieval(c)) for c in candidates]

        predict_kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(reranker.predict)
            if "batch_size" in sig.parameters:
                predict_kwargs["batch_size"] = self.config.rerank_batch_size
            if "show_progress_bar" in sig.parameters:
                predict_kwargs["show_progress_bar"] = False
        except (TypeError, ValueError):
            pass

        scores = reranker.predict(pairs, **predict_kwargs)

        rescored: list[dict[str, Any]] = []
        for candidate, score in zip(candidates, scores):
            item = dict(candidate)
            item["rerank_score"] = round(float(score), 6)
            rescored.append(item)

        rescored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return rescored[:n]

    # --------------------------------------------------------------------------
    # KHỐI 4: GỌI LLM LINH HOẠT (CHUẨN THƯ VIỆN OPENAI)
    # --------------------------------------------------------------------------

    @staticmethod
    def build_context_prompt(question: str, contexts: list[dict[str, Any]]) -> str:
        """Tạo user prompt có cấu trúc kèm metadata tên bài viết cho từng đoạn ngữ cảnh."""
        if not contexts:
            context_block = "(Không tìm thấy đoạn tài liệu phù hợp nào.)"
        else:
            formatted_parts: list[str] = []
            for i, ctx in enumerate(contexts, start=1):
                title = ctx.get("metadata", {}).get("title", "Không rõ nguồn")
                formatted_parts.append(f"[Đoạn {i} | Bài viết: {title}]\n{ctx['text']}")
            context_block = "\n\n---\n\n".join(formatted_parts)

        return (
            f"Ngữ cảnh tham khảo:\n{context_block}\n\n"
            f"Câu hỏi: {question}\n\n"
            "Hãy trả lời câu hỏi dựa trên ngữ cảnh tham khảo ở trên:"
        )

    def call_llm(
        self,
        question: str,
        contexts: list[dict[str, Any]],
        system_prompt: Optional[str] = None,
        history: Optional[list[dict[str, str]]] = None,
    ) -> dict[str, Any]:
        """Gọi LLM qua chuẩn OpenAI SDK (tương thích Ollama, OpenAI, Gemini, Groq)."""
        client = self._get_llm_client()
        sys_prompt = system_prompt if system_prompt is not None else self.config.system_prompt
        user_prompt = self.build_context_prompt(question, contexts)
        messages = list(history or [])
        if messages:
            sys_prompt += (
                " Khi có lịch sử hội thoại, hãy dùng lịch sử đó để hiểu câu hỏi tiếp nối, "
                "các đại từ, và trả lời trực tiếp các câu hỏi về chính cuộc trò chuyện "
                "(ví dụ: trước đó người dùng hỏi gì, đã trao đổi nội dung nào). "
                "Đối với các sự kiện hay kiến thức thực tế, vẫn chỉ sử dụng tài liệu truy xuất."
            )
            if messages[-1]["role"] == "user":
                user_prompt = messages.pop()["content"] + "\n\n" + user_prompt

        create_kwargs: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": [
                {"role": "system", "content": sys_prompt},
                *messages,
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
        }
        if self.config.max_tokens is not None:
            create_kwargs["max_tokens"] = self.config.max_tokens

        try:
            response = client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            exc_name = type(exc).__name__
            if exc_name == "APIConnectionError":
                raise RuntimeError(
                    f"Không kết nối được tới LLM server tại BASE_URL='{self.config.base_url}' "
                    f"(MODEL_NAME='{self.config.model_name}'). "
                    "Nếu dùng Ollama local: hãy cài đặt & mở Ollama rồi chạy "
                    f"`ollama pull {self.config.model_name}`. "
                    "Nếu dùng Groq / Gemini / OpenAI: hãy cập nhật BASE_URL, API_KEY, MODEL_NAME trong rag_baseline/.env."
                ) from exc
            if exc_name == "NotFoundError" and "11434" in self.config.base_url:
                raise RuntimeError(
                    f"Ollama đang chạy nhưng chưa tải model '{self.config.model_name}'. "
                    f"Hãy mở terminal chạy: `ollama pull {self.config.model_name}` "
                    "hoặc đổi MODEL_NAME trong rag_baseline/.env sang model bạn đã tải (xem bằng `ollama list`)."
                ) from exc
            raise

        answer = ""
        finish_reason: Optional[str] = None
        if getattr(response, "choices", None):
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            message = getattr(choice, "message", None)
            answer = (getattr(message, "content", None) or "").strip()

        if not answer:
            if finish_reason == "length":
                logger.warning(
                    "LLM '%s' trả về nội dung rỗng với finish_reason='length' "
                    "(có thể thinking tokens đã dùng hết max_tokens=%s). Hãy tăng LLM_MAX_TOKENS trong .env.",
                    self.config.model_name,
                    self.config.max_tokens,
                )
            else:
                logger.warning(
                    "LLM '%s' trả về câu trả lời rỗng (finish_reason=%r).",
                    self.config.model_name,
                    finish_reason,
                )

        token_usage = _extract_token_usage(response)
        return {
            "answer": answer,
            "finish_reason": finish_reason,
            "token_usage": token_usage,
            "model_name": getattr(response, "model", None) or self.config.model_name,
        }

    # --------------------------------------------------------------------------
    # KHỐI 5: TRUY VẤN END-TO-END + ĐO THỜI GIAN & TOKEN CHÍNH XÁC
    # --------------------------------------------------------------------------

    def _overview_lead(self, question: str) -> Optional[dict[str, Any]]:
        """Find the opening passage for a chat request about a named article."""
        topic = " ".join(question.casefold().split()).strip(" .?!")
        topic = re.sub(
            r"^(?:(?:hãy|xin|bạn|cho tôi|cho mình) )*(?:nói về|kể về|giới thiệu(?: về)?|"
            r"tóm tắt về|thông tin về|cho biết về) ", "", topic,
        )
        topic = re.sub(r" (?:là ai|là gì)$", "", topic)
        topics = {topic, topic.removeprefix("vua "), topic.removeprefix("hoàng đế ")}
        for chunk in self.chunks:
            meta = chunk["metadata"]
            if meta.get("chunk_index_in_doc") == 0 and meta.get("title", "").casefold() in topics:
                return chunk
        return None

    def query(
        self,
        question: str,
        use_rerank: Optional[bool] = None,
        top_k: Optional[int] = None,
        top_n: Optional[int] = None,
        history: Optional[list[dict[str, str]]] = None,
        retrieval_query: Optional[str] = None,
        include_overview: bool = False,
    ) -> dict[str, Any]:
        """Thực hiện toàn bộ pipeline RAG cho 1 câu hỏi, đo latency_seconds và token_usage."""
        if not question or not question.strip():
            raise ValueError("Câu hỏi không được để trống.")

        active_use_rerank = self.config.use_rerank if use_rerank is None else bool(use_rerank)
        k = top_k if top_k is not None else self.config.top_k
        n = top_n if top_n is not None else self.config.top_n

        if k <= 0:
            raise ValueError(f"top_k phải >= 1 (nhận {k}).")
        if n <= 0:
            raise ValueError(f"top_n phải >= 1 (nhận {n}).")

        # Nếu bật rerank, luôn đảm bảo truy xuất ít nhất max(k, n) ứng viên
        effective_top_k = max(k, n) if active_use_rerank else n

        # Bọc toàn bộ query() bằng time.perf_counter()
        t_total_start = time.perf_counter()

        # Bước 1: Vector retrieval
        t_ret_start = time.perf_counter()
        candidates = self.retrieve(question=retrieval_query or question, top_k=effective_top_k)
        retrieval_seconds = round(time.perf_counter() - t_ret_start, 4)

        # Bước 2: Rerank (có thể bật/tắt qua cờ use_rerank để đối chứng)
        rerank_seconds = 0.0
        if active_use_rerank:
            t_rerank_start = time.perf_counter()
            final_contexts = self.rerank(question=retrieval_query or question, candidates=candidates, top_n=n)
            rerank_seconds = round(time.perf_counter() - t_rerank_start, 4)
        else:
            final_contexts = candidates[:n]

        if include_overview:
            lead = self._overview_lead(question)
            if lead and all(ctx["chunk_id"] != lead["chunk_id"] for ctx in final_contexts):
                final_contexts = [dict(lead, vector_score=None, rerank_score=None), *final_contexts[:n-1]]

        # Bước 3: Gọi LLM và ghi nhận token usage
        t_llm_start = time.perf_counter()
        llm_output = self.call_llm(question=question, contexts=final_contexts, history=history)
        llm_seconds = round(time.perf_counter() - t_llm_start, 4)

        latency_seconds = round(time.perf_counter() - t_total_start, 4)

        return {
            "question": question,
            "answer": llm_output["answer"],
            "finish_reason": llm_output["finish_reason"],
            "use_rerank": active_use_rerank,
            "top_k": effective_top_k,
            "top_n": n,
            "retrieved_candidates": len(candidates),
            "model_name": llm_output["model_name"],
            "latency_seconds": latency_seconds,
            "timing_breakdown": {
                "retrieval_seconds": retrieval_seconds,
                "rerank_seconds": rerank_seconds,
                "llm_seconds": llm_seconds,
            },
            "token_usage": llm_output["token_usage"],
            "contexts": final_contexts,
        }


# ==============================================================================
# CLI DEMO NHANH: python rag_pipeline.py --build --question "..."
# ==============================================================================


def _main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Chạy thử nhanh BaselineRAG.")
    parser.add_argument("--data-dir", type=str, default=None, help="Thư mục tài liệu (mặc định: data_mock/)")
    parser.add_argument("--index-dir", type=str, default=None, help="Thư mục lưu FAISS index (mặc định: index_store/)")
    parser.add_argument("--build", action="store_true", help="Build lại FAISS index từ data_dir")
    parser.add_argument("--question", type=str, default=None, help="Câu hỏi cần truy vấn thử")
    parser.add_argument("--no-rerank", action="store_true", help="Tắt BAAI/bge-reranker-v2-m3 để đối chứng")
    args = parser.parse_args()

    cfg = RAGConfig()
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    if args.index_dir:
        cfg.index_dir = Path(args.index_dir)
    if args.no_rerank:
        cfg.use_rerank = False
    cfg.validate()

    rag = BaselineRAG(config=cfg)

    index_exists = (cfg.index_dir / INDEX_FILENAME).exists()
    existing_meta = read_index_meta(cfg.index_dir) if index_exists else {}
    incompatibilities = (
        get_index_incompatibility_reasons(existing_meta, cfg) if (index_exists and existing_meta) else []
    )
    if incompatibilities and not args.build:
        logger.warning(
            "Phát hiện FAISS index cũ không khớp cấu hình (%s) -> tự động build lại index.",
            "; ".join(incompatibilities),
        )

    if args.build or not index_exists or bool(incompatibilities):
        meta = rag.build_index(data_dir=cfg.data_dir, index_dir=cfg.index_dir)
        print("Build index xong:", json.dumps(meta, ensure_ascii=False, indent=2))
    else:
        meta = rag.load_index(index_dir=cfg.index_dir, expected_data_dir=cfg.data_dir)
        print("Load index xong:", json.dumps(meta, ensure_ascii=False, indent=2))

    if args.question:
        rag.warmup(use_rerank=cfg.use_rerank)
        result = rag.query(args.question, use_rerank=cfg.use_rerank)
        print("\n=== KẾT QUẢ TRUY VẤN ===")
        print(f"Câu hỏi   : {result['question']}")
        print(f"Trả lời   : {result['answer']}")
        print(f"Rerank    : {result['use_rerank']}")
        print(f"Latency   : {result['latency_seconds']}s ({result['timing_breakdown']})")
        print(f"Tokens    : {result['token_usage']}")
        print("Nguồn trích dẫn:")
        for idx, ctx in enumerate(result["contexts"], start=1):
            print(
                f"  {idx}. [{ctx['metadata']['title']}] "
                f"vec={ctx['vector_score']} | rerank={ctx['rerank_score']}"
            )


if __name__ == "__main__":
    _main()
