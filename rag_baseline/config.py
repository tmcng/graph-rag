"""Cấu hình trung tâm cho hệ thống Baseline RAG."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Thư mục gốc của module rag_baseline và thư mục gốc dự án
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Nạp file .env (ưu tiên rag_baseline/.env, sau đó tới project root .env)
load_dotenv(BASE_DIR / ".env", override=False)
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _get_str_env(keys: Sequence[str] | str, default: str) -> str:
    """Đọc chuỗi từ biến môi trường (ưu tiên theo thứ tự keys), tự động strip khoảng trắng thừa."""
    key_list = [keys] if isinstance(keys, str) else list(keys)
    for key in key_list:
        raw = os.getenv(key)
        if raw is not None and raw.strip():
            return raw.strip()
    return default


def _get_bool_env(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_int_env(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _get_optional_int_env(key: str, default: Optional[int]) -> Optional[int]:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    val = int(raw.strip())
    return None if val <= 0 else val


def _get_float_env(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _is_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _detect_default_device() -> str:
    env_device = os.getenv("DEVICE")
    if env_device and env_device.strip():
        requested = env_device.strip()
        if requested.lower().startswith("cuda") and not _is_cuda_available():
            logger.warning(
                "Biến môi trường DEVICE='%s' nhưng PyTorch CUDA không khả dụng -> tự động chuyển về 'cpu'.",
                requested,
            )
            return "cpu"
        return requested
    return "cuda" if _is_cuda_available() else "cpu"


DEFAULT_SYSTEM_PROMPT = (
    "Bạn là một trợ lý AI trả lời câu hỏi dựa trên tài liệu được cung cấp (RAG). "
    "Hãy trả lời chính xác, ngắn gọn, trung thực bằng tiếng Việt và CHỈ sử dụng "
    "thông tin có trong phần Ngữ cảnh bên dưới. Nếu ngữ cảnh không chứa đủ thông tin "
    "để trả lời, hãy nói rõ là tài liệu không đề cập đến thông tin này, tuyệt đối "
    "không tự bịa đặt. Khi trả lời, có thể trích dẫn tên tài liệu nguồn."
)


@dataclass
class RAGConfig:
    """Chứa toàn bộ siêu tham số cho pipeline BaselineRAG."""

    # --- Đường dẫn thư mục ---
    data_dir: Path = field(default_factory=lambda: Path(_get_str_env("DATA_DIR", str(BASE_DIR / "data_mock"))))
    index_dir: Path = field(default_factory=lambda: Path(_get_str_env("INDEX_DIR", str(BASE_DIR / "index_store"))))

    # --- Khối 1: Chunking ---
    chunk_size: int = field(default_factory=lambda: _get_int_env("CHUNK_SIZE", 600))
    chunk_overlap: int = field(default_factory=lambda: _get_int_env("CHUNK_OVERLAP", 100))

    # --- Khối 2: Embedding & FAISS ---
    embedding_provider: str = field(default_factory=lambda: _get_str_env("EMBEDDING_PROVIDER", "local"))
    embedding_model: str = field(default_factory=lambda: _get_str_env("EMBEDDING_MODEL", "BAAI/bge-m3"))
    embedding_base_url: str = field(
        default_factory=lambda: _get_str_env(
            ("EMBEDDING_BASE_URL", "BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"),
            "http://localhost:11434/v1",
        )
    )
    embedding_api_key: str = field(
        default_factory=lambda: _get_str_env(
            ("EMBEDDING_API_KEY", "API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"),
            "ollama",
        )
    )
    embedding_batch_size: int = field(default_factory=lambda: _get_int_env("EMBEDDING_BATCH_SIZE", 100))
    device: str = field(default_factory=_detect_default_device)
    use_fp16: bool = field(default_factory=lambda: _get_bool_env("USE_FP16", True))

    # --- Khối 3: Retrieval & Reranker ---
    reranker_model: str = field(default_factory=lambda: _get_str_env("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    rerank_batch_size: int = field(default_factory=lambda: _get_int_env("RERANK_BATCH_SIZE", 8))
    reranker_max_length: int = field(default_factory=lambda: _get_int_env("RERANKER_MAX_LENGTH", 1024))
    normalize_rerank_scores: bool = field(default_factory=lambda: _get_bool_env("NORMALIZE_RERANK_SCORES", True))
    top_k: int = field(default_factory=lambda: _get_int_env("TOP_K", 15))
    top_n: int = field(default_factory=lambda: _get_int_env("TOP_N", 5))
    use_rerank: bool = field(default_factory=lambda: _get_bool_env("USE_RERANK", True))

    # --- Khối 4: LLM (chuẩn OpenAI API: Ollama / OpenAI / Gemini / Groq) ---
    base_url: str = field(
        default_factory=lambda: _get_str_env(
            ("BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"),
            "http://localhost:11434/v1",
        )
    )
    api_key: str = field(
        default_factory=lambda: _get_str_env(
            ("API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"),
            "ollama",
        )
    )
    model_name: str = field(
        default_factory=lambda: _get_str_env(
            ("MODEL_NAME", "LLM_MODEL_NAME", "OPENAI_MODEL"),
            "qwen2.5:7b",
        )
    )
    temperature: float = field(default_factory=lambda: _get_float_env("LLM_TEMPERATURE", 0.1))
    # Mặc định 2048 để an toàn cả với model suy luận (VD: gemini-2.5-flash, qwen3, deepseek-r1)
    # Đặt LLM_MAX_TOKENS=0 trong .env để bỏ giới hạn (None)
    max_tokens: Optional[int] = field(default_factory=lambda: _get_optional_int_env("LLM_MAX_TOKENS", 2048))
    timeout: float = field(default_factory=lambda: _get_float_env("LLM_TIMEOUT", 120.0))
    system_prompt: str = field(default_factory=lambda: _get_str_env("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT))

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Chuẩn hóa và kiểm tra tính hợp lệ của toàn bộ cấu hình (gọi lại được sau khi chỉnh sửa)."""
        self.data_dir = Path(self.data_dir)
        self.index_dir = Path(self.index_dir)
        self.base_url = self.base_url.strip()
        self.api_key = self.api_key.strip()
        self.model_name = self.model_name.strip()
        self.embedding_provider = self.embedding_provider.strip().lower()
        self.embedding_model = self.embedding_model.strip()
        self.embedding_base_url = self.embedding_base_url.strip()
        self.embedding_api_key = self.embedding_api_key.strip()
        self.reranker_model = self.reranker_model.strip()
        self.device = self.device.strip()

        if self.embedding_provider not in {"local", "api"}:
            raise ValueError(
                f"embedding_provider phải là 'local' hoặc 'api' (nhận '{self.embedding_provider}')."
            )

        if self.device.lower().startswith("cuda") and not _is_cuda_available():
            logger.warning(
                "Cấu hình device='%s' nhưng PyTorch CUDA không khả dụng -> tự động chuyển về 'cpu'.",
                self.device,
            )
            self.device = "cpu"

        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size phải > 0 (nhận {self.chunk_size}).")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) phải nằm trong khoảng [0, chunk_size={self.chunk_size})."
            )
        if self.embedding_batch_size <= 0:
            raise ValueError(f"embedding_batch_size phải > 0 (nhận {self.embedding_batch_size}).")
        if self.rerank_batch_size <= 0:
            raise ValueError(f"rerank_batch_size phải > 0 (nhận {self.rerank_batch_size}).")
        if self.reranker_max_length <= 0:
            raise ValueError(f"reranker_max_length phải > 0 (nhận {self.reranker_max_length}).")
        if self.top_k <= 0:
            raise ValueError(f"top_k phải >= 1 (nhận {self.top_k}).")
        if self.top_n <= 0:
            raise ValueError(f"top_n phải >= 1 (nhận {self.top_n}).")
        if self.top_n > self.top_k:
            # Đảm bảo top_k luôn >= top_n để rerank đủ ứng viên
            self.top_k = self.top_n
        if self.max_tokens is not None and self.max_tokens <= 0:
            self.max_tokens = None

    def to_public_dict(self) -> dict:
        """Xuất cấu hình an toàn để log/lưu kết quả (ẩn api_key)."""
        return {
            "data_dir": str(self.data_dir),
            "index_dir": str(self.index_dir),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_base_url": self.embedding_base_url,
            "embedding_batch_size": self.embedding_batch_size,
            "reranker_model": self.reranker_model,
            "rerank_batch_size": self.rerank_batch_size,
            "reranker_max_length": self.reranker_max_length,
            "normalize_rerank_scores": self.normalize_rerank_scores,
            "top_k": self.top_k,
            "top_n": self.top_n,
            "use_rerank": self.use_rerank,
            "device": self.device,
            "use_fp16": self.use_fp16,
            "base_url": self.base_url,
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


def get_default_config(
    data_dir: Optional[str | Path] = None,
    index_dir: Optional[str | Path] = None,
    use_rerank: Optional[bool] = None,
) -> RAGConfig:
    """Tạo RAGConfig mặc định với khả năng ghi đè nhanh các tham số hay dùng."""
    cfg = RAGConfig()
    if data_dir is not None:
        cfg.data_dir = Path(data_dir)
    if index_dir is not None:
        cfg.index_dir = Path(index_dir)
    if use_rerank is not None:
        cfg.use_rerank = use_rerank
    cfg.validate()
    return cfg
