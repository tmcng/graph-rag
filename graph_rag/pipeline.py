"""Pipeline GraphRAG (LightRAG 1.4.9 + NetworkX) tích hợp trực tiếp với demo_app và evaluation."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import finalize_share_data, initialize_pipeline_status
from lightrag.utils import EmbeddingFunc

from .config import GraphRAGConfig
from .graph_exporter import (
    compute_graph_stats,
    export_graph_for_analysis,
    extract_query_subgraph,
    load_lightrag_graph,
)
from .mock_backend import MockHashingEmbedder, MockVietnameseLLM
from .tracker import UsageTracker


class _OpenAITokenShim:
    """Cầu nối nhận token usage trực tiếp từ openai_complete_if_cache của LightRAG."""

    def __init__(self) -> None:
        self.last_usage: Dict[str, int] | None = None

    def add_usage(self, token_counts: Dict[str, int]) -> None:
        self.last_usage = token_counts


def _collect_exception_messages(exc: Exception) -> List[str]:
    """Gom toàn bộ thông báo lỗi kể cả response.text/body và exception lồng trong RetryError."""
    candidates = [exc, getattr(exc, "__cause__", None), getattr(exc, "__context__", None)]
    last_attempt = getattr(exc, "last_attempt", None)
    if last_attempt is not None:
        try:
            candidates.append(last_attempt.exception())
        except Exception:
            pass
    messages: List[str] = []
    for err in candidates:
        if err is None:
            continue
        messages.append(f"{type(err).__name__}: {err}")
        body = getattr(err, "body", None)
        if body is not None:
            messages.append(str(body))
        resp = getattr(err, "response", None)
        if resp is not None:
            try:
                messages.append(str(resp.text))
            except Exception:
                pass
    return messages


def _is_daily_quota_error(exc: Exception) -> bool:
    """Nhận diện lỗi hết hạn mức ngày (RPD) để chuyển model dự phòng thay vì chờ 24h."""
    joined = "\n".join(_collect_exception_messages(exc)).lower()
    if any(k in joined for k in ("per day", "perday", "generaterequestsperday", "limit: 0")):
        return True
    if re.search(r"retry in \d+h", joined):
        return True
    return False


def _extract_retry_delay_seconds(exc: Exception, attempt: int) -> Optional[float]:
    """Nhận diện lỗi tạm thời (429 RPM/TPM hoặc 503) và trả về số giây cần đợi."""
    if _is_daily_quota_error(exc):
        return None

    joined = "\n".join(_collect_exception_messages(exc))
    low = joined.lower()
    is_transient = any(
        k in low
        for k in (
            "ratelimit",
            "429",
            "too many requests",
            "quota",
            "503",
            "service unavailable",
            "high demand",
        )
    )
    if not is_transient:
        return None

    match = re.search(r"retry in (\d+(?:\.\d+)?)s", joined, re.IGNORECASE)
    if match:
        return max(3.0, float(match.group(1)) + 2.0)

    backoff = (10.0, 20.0, 30.0, 45.0, 60.0)
    return backoff[min(attempt, len(backoff) - 1)]


async def _call_with_rate_limit_retry(
    coro_factory: Callable[[], Any],
    label: str,
    max_retries: int,
    pace_lock: asyncio.Lock,
    last_call_ts: List[float],
    min_interval_sec: float,
) -> Any:
    """Điều tiết nhịp gọi API và tự động chờ retry khi gặp HTTP 429."""
    for attempt in range(max_retries + 1):
        if min_interval_sec > 0:
            async with pace_lock:
                elapsed = time.monotonic() - last_call_ts[0]
                wait_gap = min_interval_sec - elapsed
                if wait_gap > 0:
                    await asyncio.sleep(wait_gap)
                last_call_ts[0] = time.monotonic()
        try:
            return await coro_factory()
        except Exception as exc:
            delay = _extract_retry_delay_seconds(exc, attempt)
            if delay is None or attempt >= max_retries:
                raise
            print(f"[Rate Limit 429 - {label}] Tam het han muc phut, cho {delay:.1f}s roi thu lai ({attempt + 1}/{max_retries})...")
            await asyncio.sleep(delay)
            if min_interval_sec > 0:
                async with pace_lock:
                    last_call_ts[0] = time.monotonic()


def _run_coro(coro):
    """Chạy coroutine an toàn cả trong script thường lẫn Streamlit/Jupyter."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def load_corpus_documents(
    data_path: str | Path,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Đọc dữ liệu từ wiki_nha_nguyen.json, thư mục .txt, file .json hoặc .jsonl."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu nguồn tại: {path}")

    docs: List[Dict[str, str]] = []
    if path.is_dir():
        json_files = sorted(path.glob("*.json"))
        txt_files = sorted(path.glob("*.txt"))
        if txt_files:
            for fp in txt_files:
                text = fp.read_text(encoding="utf-8-sig").strip()
                if text:
                    docs.append({"id": fp.stem, "title": fp.stem, "text": text})
        elif json_files:
            for jf in json_files:
                docs.extend(load_corpus_documents(jf))
        else:
            raise ValueError(f"Không tìm thấy file .txt hoặc .json trong: {path}")
    elif path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        items = raw if isinstance(raw, list) else raw.get("articles", [raw])
        for idx, item in enumerate(items, start=1):
            if isinstance(item, str) and item.strip():
                docs.append({"id": f"doc_{idx}", "title": f"doc_{idx}", "text": item.strip()})
            elif isinstance(item, dict):
                text = str(item.get("content") or item.get("text") or item.get("context") or "").strip()
                if text:
                    title = str(item.get("title") or item.get("corpus_name") or f"doc_{idx}").strip()
                    doc_id = str(item.get("id") or title)
                    docs.append({"id": doc_id, "title": title, "text": text})
    elif path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                text = str(item.get("content") or item.get("text") or item.get("context") or "").strip()
                if text:
                    title = str(item.get("title") or item.get("corpus_name") or f"doc_{idx}").strip()
                    docs.append({"id": str(item.get("id") or title), "title": title, "text": text})
    elif path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8-sig").strip()
        if text:
            docs.append({"id": path.stem, "title": path.stem, "text": text})
    else:
        raise ValueError(f"Định dạng corpus chưa hỗ trợ: {path.suffix}")

    if limit is not None and limit > 0:
        docs = docs[:limit]
    return docs


class GraphRAGPipeline:
    """Pipeline GraphRAG tiếng Việt dùng LightRAG 1.4.9, xuất NetworkX và đo chi phí đầy đủ."""

    def __init__(self, config: Optional[GraphRAGConfig] = None) -> None:
        self.config = config or GraphRAGConfig()
        self.config.validate()
        self.index_dir = Path(self.config.index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.tracker = UsageTracker(pricing=self.config.get_pricing())
        self._mock_llm = MockVietnameseLLM() if self.config.llm_mode == "mock" else None
        self._mock_embedder = (
            MockHashingEmbedder(self.config.embed_dim) if self.config.embed_mode == "mock" else None
        )
        self._st_model = None
        self._index_meta: Optional[Dict[str, Any]] = None
        self._llm_pace_lock = asyncio.Lock()
        self._llm_last_ts = [0.0]
        self._embed_pace_lock = asyncio.Lock()
        self._embed_last_ts = [0.0]
        self._model_candidates: List[str] = list(
            dict.fromkeys([self.config.model_name, *self.config.fallback_models])
        )
        self._active_model_idx = 0

    @property
    def graph_file_path(self) -> Path:
        return self.index_dir / "graph_chunk_entity_relation.graphml"

    @property
    def index_meta_path(self) -> Path:
        return self.index_dir / "index_meta.json"

    def is_index_available(self) -> bool:
        return self.graph_file_path.exists()

    def load_index_meta(self) -> Dict[str, Any]:
        if self._index_meta is not None:
            return self._index_meta
        if self.index_meta_path.exists():
            try:
                self._index_meta = json.loads(self.index_meta_path.read_text(encoding="utf-8"))
                return self._index_meta
            except Exception:
                return {}
        return {}

    def _build_llm_func(self):
        cfg = self.config
        tracker = self.tracker

        async def _tracked_llm(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list | None = None,
            keyword_extraction: bool = False,
            **kwargs,
        ) -> str:
            t0 = time.perf_counter()
            prompt_text = f"{system_prompt or ''}\n{prompt}"
            api_prompt_tokens: int | None = None
            api_completion_tokens: int | None = None

            if cfg.llm_mode == "mock":
                assert self._mock_llm is not None
                result = await self._mock_llm(
                    prompt,
                    system_prompt=system_prompt,
                    history_messages=history_messages,
                    **kwargs,
                )
            elif cfg.llm_mode in {"api", "ollama"}:
                from lightrag.llm.openai import openai_complete_if_cache

                base_url = cfg.base_url.rstrip("/")
                api_key = cfg.api_key
                if cfg.llm_mode == "ollama":
                    if not base_url.endswith("/v1"):
                        base_url = base_url + "/v1"
                    api_key = api_key or "ollama"
                else:
                    if not api_key or api_key in {"ollama", "your_api_key_here"}:
                        api_key = os.getenv("API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
                    if not api_key:
                        raise ValueError("Thiếu API_KEY cho GraphRAG ở chế độ API.")

                shim = _OpenAITokenShim()
                call_kwargs = dict(kwargs)
                call_kwargs.pop("base_url", None)
                call_kwargs.pop("api_key", None)
                call_kwargs.pop("model_name", None)
                llm_delay = 0.0 if cfg.llm_mode == "ollama" else float(cfg.llm_delay_sec or 0.0)
                while True:
                    active_model = self._model_candidates[self._active_model_idx]
                    try:
                        result = await _call_with_rate_limit_retry(
                            coro_factory=lambda m=active_model: openai_complete_if_cache(
                                m,
                                prompt,
                                system_prompt=system_prompt,
                                history_messages=history_messages or [],
                                base_url=base_url,
                                api_key=api_key,
                                token_tracker=shim,
                                keyword_extraction=keyword_extraction,
                                **call_kwargs,
                            ),
                            label=f"LLM/{active_model}",
                            max_retries=cfg.rate_limit_max_retries,
                            pace_lock=self._llm_pace_lock,
                            last_call_ts=self._llm_last_ts,
                            min_interval_sec=llm_delay,
                        )
                        break
                    except Exception as exc:
                        can_fallback = self._active_model_idx + 1 < len(self._model_candidates)
                        is_switchable = _is_daily_quota_error(exc) or (
                            _extract_retry_delay_seconds(exc, 0) is not None
                        )
                        if is_switchable and can_fallback:
                            next_model = self._model_candidates[self._active_model_idx + 1]
                            print(
                                f"[Fallback] Model '{active_model}' het quota/qua tai -> tu dong chuyen sang '{next_model}'!"
                            )
                            self._active_model_idx += 1
                            continue
                        raise
                if shim.last_usage:
                    api_prompt_tokens = shim.last_usage.get("prompt_tokens")
                    api_completion_tokens = shim.last_usage.get("completion_tokens")
            else:
                raise ValueError(f"llm_mode không hợp lệ: {cfg.llm_mode}")

            elapsed = time.perf_counter() - t0
            tracker.record_call(
                prompt_text=prompt_text,
                completion_text=str(result),
                latency_seconds=elapsed,
                prompt_tokens=api_prompt_tokens,
                completion_tokens=api_completion_tokens,
            )
            return str(result)

        return _tracked_llm

    def _build_embedding_func(self) -> EmbeddingFunc:
        cfg = self.config

        if cfg.embed_mode == "mock":
            assert self._mock_embedder is not None
            return EmbeddingFunc(
                embedding_dim=cfg.embed_dim,
                max_token_size=8192,
                func=self._mock_embedder,
            )

        if cfg.embed_mode in {"openai", "ollama"}:
            from lightrag.llm.openai import openai_embed

            base_url = (cfg.embed_base_url or cfg.base_url).rstrip("/")
            api_key = cfg.embed_api_key or cfg.api_key
            if cfg.embed_mode == "ollama":
                if not base_url.endswith("/v1"):
                    base_url = base_url + "/v1"
                api_key = api_key or "ollama"
            elif not api_key or api_key in {"ollama", "your_api_key_here"}:
                api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY", "")

            embed_delay = 0.0 if cfg.embed_mode == "ollama" else float(cfg.embed_delay_sec or 0.0)

            async def _openai_or_ollama_embed(texts: Sequence[str]) -> np.ndarray:
                return await _call_with_rate_limit_retry(
                    coro_factory=lambda: openai_embed(
                        list(texts),
                        model=cfg.embed_model,
                        base_url=base_url,
                        api_key=api_key,
                    ),
                    label="Embedding",
                    max_retries=cfg.rate_limit_max_retries,
                    pace_lock=self._embed_pace_lock,
                    last_call_ts=self._embed_last_ts,
                    min_interval_sec=embed_delay,
                )

            return EmbeddingFunc(
                embedding_dim=cfg.embed_dim,
                max_token_size=8192,
                func=_openai_or_ollama_embed,
            )

        if cfg.embed_mode == "hf":
            if self._st_model is None:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(cfg.embed_model)

            model_ref = self._st_model
            dim = int(model_ref.get_sentence_embedding_dimension() or cfg.embed_dim)

            async def _st_embed(texts: Sequence[str]) -> np.ndarray:
                vecs = await asyncio.to_thread(
                    model_ref.encode,
                    list(texts),
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return np.asarray(vecs, dtype=np.float32)

            return EmbeddingFunc(
                embedding_dim=dim,
                max_token_size=8192,
                func=_st_embed,
            )

        raise ValueError(f"embed_mode không hợp lệ: {cfg.embed_mode}")

    async def _create_rag(self) -> LightRAG:
        cfg = self.config
        rag = LightRAG(
            working_dir=str(self.index_dir),
            llm_model_func=self._build_llm_func(),
            llm_model_name=cfg.model_name,
            llm_model_max_async=cfg.llm_model_max_async,
            embedding_func_max_async=cfg.embedding_func_max_async,
            embedding_batch_num=cfg.embedding_batch_num,
            max_parallel_insert=cfg.max_parallel_insert,
            entity_extract_max_gleaning=cfg.entity_extract_max_gleaning,
            default_llm_timeout=300,
            default_embedding_timeout=180,
            chunk_token_size=cfg.chunk_token_size,
            chunk_overlap_token_size=cfg.chunk_overlap_token_size,
            top_k=cfg.top_k,
            chunk_top_k=cfg.chunk_top_k,
            max_entity_tokens=cfg.max_entity_tokens,
            max_relation_tokens=cfg.max_relation_tokens,
            max_total_tokens=cfg.max_total_tokens,
            embedding_func=self._build_embedding_func(),
            enable_llm_cache=cfg.enable_llm_cache,
            enable_llm_cache_for_entity_extract=cfg.enable_llm_cache,
            addon_params={
                "language": cfg.language,
                "entity_types": cfg.entity_types,
            },
        )
        await rag.initialize_storages()
        await initialize_pipeline_status()
        return rag

    async def abuild_index(
        self,
        corpus_path: Optional[str | Path] = None,
        limit_articles: Optional[int] = None,
        export_graph_path: Optional[str | Path] = None,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """Dựng đồ thị tri thức LightRAG từ kho tài liệu tiếng Việt và ghi index_meta.json."""
        if reset and self.index_dir.exists():
            for child in self.index_dir.iterdir():
                if child.name == ".gitkeep":
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()

        self.index_dir.mkdir(parents=True, exist_ok=True)
        src_path = Path(corpus_path) if corpus_path is not None else self.config.data_path
        docs = load_corpus_documents(src_path, limit=limit_articles)
        if not docs:
            raise ValueError(f"Không có tài liệu hợp lệ trong: {src_path}")

        texts = [d["text"] for d in docs]
        ids = [d["id"] for d in docs]
        titles = [d["title"] for d in docs]
        corpus_tokens = sum(self.tracker.count_tokens(t) for t in texts)

        self.tracker.set_phase("indexing")
        before = self.tracker.snapshot_phase("indexing")
        t0 = time.perf_counter()

        rag = await self._create_rag()
        try:
            await rag.ainsert(texts, ids=ids, file_paths=titles)
        finally:
            await rag.finalize_storages()
            finalize_share_data()

        build_seconds = round(time.perf_counter() - t0, 4)
        after = self.tracker.snapshot_phase("indexing")
        delta = self.tracker.diff_stats(after, before).to_dict(self.tracker.pricing)

        graph = load_lightrag_graph(self.index_dir)
        graph_stats = compute_graph_stats(graph)

        exported_info = None
        if export_graph_path is not None:
            exported_info = export_graph_for_analysis(self.index_dir, export_graph_path)

        indexing_cost = {
            "build_seconds": build_seconds,
            "llm_calls": delta["llm_calls"],
            "prompt_tokens": delta["prompt_tokens"],
            "completion_tokens": delta["completion_tokens"],
            "total_tokens": delta["total_tokens"],
            "cost_usd": delta["cost_usd"],
            "cost_vnd": delta["cost_vnd"],
            "num_articles": len(docs),
            "corpus_tokens": corpus_tokens,
        }
        meta = {
            "config": self.config.to_public_dict(),
            "indexing_cost": indexing_cost,
            "graph_stats": graph_stats,
            "graphml_path": str(self.graph_file_path),
            "exported_graph": exported_info,
        }
        self.index_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._index_meta = meta
        return meta

    def build_index(
        self,
        corpus_path: Optional[str | Path] = None,
        limit_articles: Optional[int] = None,
        export_graph_path: Optional[str | Path] = None,
        reset: bool = False,
    ) -> Dict[str, Any]:
        return _run_coro(
            self.abuild_index(
                corpus_path=corpus_path,
                limit_articles=limit_articles,
                export_graph_path=export_graph_path,
                reset=reset,
            )
        )

    async def aquery(
        self,
        question: str,
        mode: Optional[str] = None,
        top_k: Optional[int] = None,
        history: Optional[list[dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Truy vấn GraphRAG và trả về output chuẩn tương thích cả demo_app lẫn evaluation."""
        if not self.is_index_available():
            raise RuntimeError(
                f"Chưa có GraphRAG index tại '{self.index_dir}'. "
                "Hãy chạy `python -m graph_rag.build_graph` trước."
            )

        q_mode = mode or self.config.query_mode
        self.tracker.set_phase("querying")
        before = self.tracker.snapshot_phase("querying")
        t0 = time.perf_counter()

        param = QueryParam(
            mode=q_mode,
            top_k=top_k or self.config.top_k,
            chunk_top_k=self.config.chunk_top_k,
            max_entity_tokens=self.config.max_entity_tokens,
            max_relation_tokens=self.config.max_relation_tokens,
            max_total_tokens=self.config.max_total_tokens,
            enable_rerank=False,
            conversation_history=list(history or []),
        )

        rag = await self._create_rag()
        try:
            raw_result = await rag.aquery_llm(
                question,
                param=param,
                system_prompt=self.config.system_prompt,
            )
        finally:
            await rag.finalize_storages()
            finalize_share_data()

        total_latency = round(time.perf_counter() - t0, 4)
        after = self.tracker.snapshot_phase("querying")
        delta = self.tracker.diff_stats(after, before)
        metrics = delta.to_dict(self.tracker.pricing)
        llm_seconds = round(min(total_latency, float(metrics["latency_seconds"])), 4)
        retrieval_seconds = round(max(0.0, total_latency - llm_seconds), 4)

        data = raw_result.get("data", {}) if isinstance(raw_result, dict) else {}
        entities_raw = data.get("entities", [])
        relations_raw = data.get("relationships", [])
        chunks_raw = data.get("chunks", [])
        llm_resp = raw_result.get("llm_response", {}) if isinstance(raw_result, dict) else {}
        answer = (llm_resp.get("content") or "").strip()

        entities: List[str] = [
            str(e.get("entity_name", "")).strip('"')
            for e in entities_raw
            if isinstance(e, dict) and e.get("entity_name")
        ]
        relations: List[str] = []
        for r in relations_raw:
            if not isinstance(r, dict):
                continue
            src = str(r.get("src_id", "")).strip('"')
            tgt = str(r.get("tgt_id", "")).strip('"')
            kw = str(r.get("keywords") or r.get("relation") or "liên quan").strip()
            desc = str(r.get("description") or "").strip()
            relations.append(f"{src} —[{kw}]→ {tgt}: {desc}" if desc else f"{src} —[{kw}]→ {tgt}")

        retrieved_chunks: List[Dict[str, Any]] = []
        contexts: List[Dict[str, str]] = []
        for ch in chunks_raw:
            if not isinstance(ch, dict) or not ch.get("content"):
                continue
            title = str(ch.get("file_path") or ch.get("reference_id") or "Wikipedia Nhà Nguyễn").strip()
            text = str(ch.get("content")).strip()
            retrieved_chunks.append({"title": title, "text": text})
            contexts.append({"title": title, "text": text})

        if not contexts and (entities_raw or relations_raw):
            for e in entities_raw[:5]:
                if isinstance(e, dict) and e.get("entity_name"):
                    contexts.append(
                        {
                            "title": f"Thực thể [{e.get('entity_type', 'ENTITY')}]: {e.get('entity_name')}",
                            "text": str(e.get("description") or ""),
                        }
                    )
            if relations:
                contexts.append(
                    {
                        "title": f"Quan hệ đồ thị ({len(relations)})",
                        "text": "\n".join(relations[:8]),
                    }
                )

        subgraph: Dict[str, Any] = {"nodes": [], "edges": []}
        if self.graph_file_path.exists() and entities:
            full_graph = load_lightrag_graph(self.index_dir)
            subgraph = extract_query_subgraph(full_graph, entities, hops=1)

        return {
            "question": question,
            "query_mode": q_mode,
            "answer": answer,
            "contexts": contexts,
            "retrieved_chunks": retrieved_chunks,
            "entities": entities,
            "relations": relations,
            "subgraph": subgraph,
            "latency_seconds": total_latency,
            "timing_breakdown": {
                "graph_retrieval_seconds": retrieval_seconds,
                "llm_seconds": llm_seconds,
            },
            "token_usage": {
                "prompt_tokens": metrics["prompt_tokens"],
                "completion_tokens": metrics["completion_tokens"],
                "total_tokens": metrics["total_tokens"],
            },
            "cost_usd": metrics["cost_usd"],
            "model_id": self.config.model_name,
            "prompt_version": self.config.prompt_version,
            "chunk_size": self.config.chunk_token_size,
        }

    def query(
        self,
        question: str,
        mode: Optional[str] = None,
        top_k: Optional[int] = None,
        history: Optional[list[dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        return _run_coro(self.aquery(question=question, mode=mode, top_k=top_k, history=history))
