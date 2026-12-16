"""Cấu hình trung tâm cho module GraphRAG (LightRAG) trong repo nhóm."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Nạp .env theo thứ tự ưu tiên: graph_rag/.env -> rag_baseline/.env -> project root .env
load_dotenv(BASE_DIR / ".env", override=False)
load_dotenv(PROJECT_ROOT / "rag_baseline" / ".env", override=False)
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Đơn giá tham khảo (USD / 1 triệu token): (input, output)
MODEL_PRICING_USD_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3-flash-preview": (0.15, 0.60),
    "gemini-3.6-flash": (0.15, 0.60),
    "deepseek-chat": (0.27, 1.10),
    "llama-3.3-70b": (0.59, 0.79),
    "qwen2.5-14b-instruct": (0.14, 0.28),
}

DEFAULT_USD_TO_VND = 25400.0

VIETNAMESE_SYSTEM_PROMPT = """---Role---
Bạn là trợ lý AI chuyên trả lời câu hỏi dựa trên Đồ thị Tri thức và Ngữ cảnh được cung cấp.

---Goal---
Hãy trả lời câu hỏi bằng tiếng Việt chính xác, ngắn gọn, trung thực và CHỈ sử dụng thông tin trong phần `Source Data` bên dưới.
Nếu ngữ cảnh không đủ thông tin để khẳng định câu trả lời, hãy nói rõ tài liệu không đề cập đến thông tin này, tuyệt đối không tự suy diễn ngoài dữ liệu nguồn.

---Source Data---
{context_data}

---Response Format---
{response_type}
"""


def _get_str_env(keys: Sequence[str] | str, default: str) -> str:
    key_list = [keys] if isinstance(keys, str) else list(keys)
    for key in key_list:
        raw = os.getenv(key)
        if raw is not None and raw.strip():
            return raw.strip()
    return default


def _get_int_env(keys: Sequence[str] | str, default: int) -> int:
    key_list = [keys] if isinstance(keys, str) else list(keys)
    for key in key_list:
        raw = os.getenv(key)
        if raw is not None and raw.strip():
            return int(raw.strip())
    return default


def _get_float_env(keys: Sequence[str] | str, default: Optional[float]) -> Optional[float]:
    key_list = [keys] if isinstance(keys, str) else list(keys)
    for key in key_list:
        raw = os.getenv(key)
        if raw is not None and raw.strip():
            return float(raw.strip())
    return default


def _get_bool_env(keys: Sequence[str] | str, default: bool) -> bool:
    key_list = [keys] if isinstance(keys, str) else list(keys)
    for key in key_list:
        raw = os.getenv(key)
        if raw is not None and raw.strip():
            return raw.strip().lower() in {"1", "true", "yes", "y", "on"}
    return default


def _infer_llm_mode(base_url: str, api_key: str) -> str:
    explicit = os.getenv("GRAPHRAG_LLM_MODE") or os.getenv("LLM_MODE")
    if explicit and explicit.strip():
        return explicit.strip().lower()
    if "11434" in base_url or api_key.lower() == "ollama":
        return "ollama"
    if api_key and api_key not in {"your_api_key_here", ""}:
        return "api"
    return "api"


def _infer_embed_mode(embed_provider: str, embed_base_url: str, llm_mode: str) -> str:
    explicit = os.getenv("GRAPHRAG_EMBED_MODE") or os.getenv("EMBED_MODE")
    if explicit and explicit.strip():
        return explicit.strip().lower()
    if llm_mode == "mock":
        return "mock"
    prov = embed_provider.strip().lower()
    if prov == "local":
        return "hf"
    if prov == "api":
        if "11434" in embed_base_url:
            return "ollama"
        return "openai"
    if prov in {"hf", "openai", "ollama", "mock"}:
        return prov
    return "ollama" if llm_mode == "ollama" else "openai"


def _infer_embed_dim(embed_model: str, embed_mode: str) -> int:
    explicit = os.getenv("GRAPHRAG_EMBED_DIM") or os.getenv("EMBED_DIM")
    if explicit and explicit.strip():
        return int(explicit.strip())
    if embed_mode == "mock":
        return 384
    name = embed_model.lower()
    if "minilm" in name:
        return 384
    if "bge-m3" in name:
        return 1024
    if "text-embedding-3-large" in name:
        return 3072
    if "gemini-embedding" in name:
        return 3072
    return 1536


@dataclass
class GraphRAGConfig:
    """Siêu tham số & cấu hình kết nối LLM/Embedding cho GraphRAGPipeline."""

    data_path: Path = field(
        default_factory=lambda: Path(
            _get_str_env(
                ("GRAPHRAG_DATA_PATH", "DATA_DIR"),
                str(PROJECT_ROOT / "data" / "corpus_nha_nguyen" / "wiki_nha_nguyen.json"),
            )
        )
    )
    index_dir: Path = field(
        default_factory=lambda: Path(
            _get_str_env("GRAPHRAG_INDEX_DIR", str(BASE_DIR / "index_store"))
        )
    )

    llm_mode: str = field(
        default_factory=lambda: _infer_llm_mode(
            _get_str_env(("BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"), "http://127.0.0.1:11434/v1"),
            _get_str_env(("API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"), "ollama"),
        )
    )
    base_url: str = field(
        default_factory=lambda: _get_str_env(
            ("BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"),
            "http://127.0.0.1:11434/v1",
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

    embed_mode: str = field(default="")
    embed_model: str = field(
        default_factory=lambda: _get_str_env(
            ("GRAPHRAG_EMBED_MODEL", "EMBEDDING_MODEL", "EMBED_MODEL_NAME"),
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
    )
    embed_dim: int = 0
    embed_base_url: str = field(
        default_factory=lambda: _get_str_env(
            ("EMBEDDING_BASE_URL", "EMBED_BASE_URL", "BASE_URL", "LLM_BASE_URL"),
            "http://127.0.0.1:11434/v1",
        )
    )
    embed_api_key: str = field(
        default_factory=lambda: _get_str_env(
            ("EMBEDDING_API_KEY", "EMBED_API_KEY", "API_KEY", "LLM_API_KEY"),
            "ollama",
        )
    )

    language: str = field(default_factory=lambda: _get_str_env("GRAPHRAG_LANGUAGE", "Vietnamese"))
    query_mode: str = field(default_factory=lambda: _get_str_env("GRAPHRAG_QUERY_MODE", "hybrid"))
    chunk_token_size: int = field(default_factory=lambda: _get_int_env(("GRAPHRAG_CHUNK_TOKEN_SIZE", "CHUNK_TOKEN_SIZE"), 1200))
    chunk_overlap_token_size: int = field(
        default_factory=lambda: _get_int_env(("GRAPHRAG_CHUNK_OVERLAP", "CHUNK_OVERLAP_TOKEN_SIZE"), 100)
    )
    top_k: int = field(default_factory=lambda: _get_int_env(("GRAPHRAG_TOP_K", "RETRIEVE_TOP_K"), 5))
    chunk_top_k: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_CHUNK_TOP_K", 10))
    max_entity_tokens: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_MAX_ENTITY_TOKENS", 4000))
    max_relation_tokens: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_MAX_RELATION_TOKENS", 4000))
    max_total_tokens: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_MAX_TOTAL_TOKENS", 12000))
    llm_model_max_async: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_MAX_ASYNC", 1))
    embedding_func_max_async: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_EMBED_MAX_ASYNC", 1))
    embedding_batch_num: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_EMBED_BATCH_NUM", 6))
    max_parallel_insert: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_MAX_PARALLEL_INSERT", 1))
    entity_extract_max_gleaning: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_MAX_GLEANING", 0))
    llm_delay_sec: Optional[float] = field(default_factory=lambda: _get_float_env("GRAPHRAG_LLM_DELAY_SEC", None))
    embed_delay_sec: Optional[float] = field(default_factory=lambda: _get_float_env("GRAPHRAG_EMBED_DELAY_SEC", None))
    rate_limit_max_retries: int = field(default_factory=lambda: _get_int_env("GRAPHRAG_MAX_RETRIES", 8))
    fallback_models: list[str] = field(
        default_factory=lambda: [
            m.strip()
            for m in _get_str_env("GRAPHRAG_FALLBACK_MODELS", "").split(",")
            if m.strip()
        ]
    )
    enable_llm_cache: bool = field(default_factory=lambda: _get_bool_env("GRAPHRAG_ENABLE_CACHE", True))
    system_prompt: str = field(default_factory=lambda: _get_str_env("GRAPHRAG_SYSTEM_PROMPT", VIETNAMESE_SYSTEM_PROMPT))
    entity_types: list[str] = field(
        default_factory=lambda: [
            "PERSON",
            "DYNASTY",
            "ORGANIZATION",
            "LOCATION",
            "EVENT",
            "POLICY",
            "DOCUMENT",
            "CONCEPT",
        ]
    )

    def __post_init__(self) -> None:
        if not self.embed_mode:
            raw_provider = _get_str_env("EMBEDDING_PROVIDER", "local")
            self.embed_mode = _infer_embed_mode(raw_provider, self.embed_base_url, self.llm_mode)
        if self.embed_dim <= 0:
            self.embed_dim = _infer_embed_dim(self.embed_model, self.embed_mode)
        if self.llm_delay_sec is None:
            self.llm_delay_sec = 1.0 if self.llm_mode == "api" else 0.0
        if self.embed_delay_sec is None:
            self.embed_delay_sec = 4.0 if self.embed_mode == "openai" else 0.0
        self.validate()

    def validate(self) -> None:
        self.data_path = Path(self.data_path)
        self.index_dir = Path(self.index_dir)
        self.llm_mode = self.llm_mode.strip().lower()
        self.embed_mode = self.embed_mode.strip().lower()
        self.query_mode = self.query_mode.strip().lower()

        if self.llm_mode not in {"api", "ollama", "mock"}:
            raise ValueError(f"llm_mode phải thuộc {{'api', 'ollama', 'mock'}}, nhận '{self.llm_mode}'.")
        if self.embed_mode not in {"openai", "ollama", "hf", "mock"}:
            raise ValueError(f"embed_mode phải thuộc {{'openai', 'ollama', 'hf', 'mock'}}, nhận '{self.embed_mode}'.")
        if self.query_mode not in {"hybrid", "local", "global", "mix", "naive"}:
            raise ValueError(f"query_mode không hợp lệ: '{self.query_mode}'.")
        if self.chunk_overlap_token_size >= self.chunk_token_size:
            raise ValueError("chunk_overlap_token_size phải nhỏ hơn chunk_token_size.")

    @property
    def prompt_version(self) -> str:
        return hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()[:12]

    def get_pricing(self) -> Tuple[float, float]:
        if self.llm_mode in {"ollama", "mock"}:
            return (0.0, 0.0)
        low = self.model_name.lower()
        for key, price in MODEL_PRICING_USD_PER_1M.items():
            if key in low:
                return price
        return (0.15, 0.60)

    def to_public_dict(self) -> Dict[str, object]:
        """Xuất cấu hình an toàn để lưu metadata (không ghi api_key)."""
        return {
            "data_path": str(self.data_path),
            "index_dir": str(self.index_dir),
            "llm_mode": self.llm_mode,
            "base_url": self.base_url,
            "model_name": self.model_name,
            "model_id": self.model_name,
            "fallback_models": list(self.fallback_models),
            "embed_mode": self.embed_mode,
            "embed_model": self.embed_model,
            "embed_dim": self.embed_dim,
            "language": self.language,
            "query_mode": self.query_mode,
            "chunk_size": self.chunk_token_size,
            "chunk_token_size": self.chunk_token_size,
            "chunk_overlap_token_size": self.chunk_overlap_token_size,
            "top_k": self.top_k,
            "chunk_top_k": self.chunk_top_k,
            "max_entity_tokens": self.max_entity_tokens,
            "max_relation_tokens": self.max_relation_tokens,
            "max_total_tokens": self.max_total_tokens,
            "prompt_version": self.prompt_version,
        }


def get_default_config(
    data_path: Optional[str | Path] = None,
    index_dir: Optional[str | Path] = None,
    llm_mode: Optional[str] = None,
    embed_mode: Optional[str] = None,
    query_mode: Optional[str] = None,
) -> GraphRAGConfig:
    """Tạo GraphRAGConfig mặc định với tùy chọn ghi đè nhanh."""
    cfg = GraphRAGConfig()
    if data_path is not None:
        cfg.data_path = Path(data_path)
    if index_dir is not None:
        cfg.index_dir = Path(index_dir)
    if llm_mode is not None:
        cfg.llm_mode = llm_mode
    if embed_mode is not None:
        cfg.embed_mode = embed_mode
    if query_mode is not None:
        cfg.query_mode = query_mode
    cfg.validate()
    return cfg
