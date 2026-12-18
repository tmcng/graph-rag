"""Adapters thống nhất cho RAG thường, GraphRAG, dữ liệu câu hỏi và báo cáo đánh giá."""

from __future__ import annotations

import json
import hashlib
import importlib.util
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from demo_app.conversation import retrieval_question
from graph_analysis.analyzer import extract_query_subgraph
from graph_analysis.mock_data import (
    SAMPLE_GRAPH_PATH,
    build_sample_eval_report,
    ensure_sample_graph_file,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOADED_MTIME = Path(__file__).stat().st_mtime_ns

_VI_STOPWORDS = {
    "là", "và", "của", "trong", "cho", "với", "từ", "được", "nào", "những", "các",
    "một", "có", "không", "tại", "khi", "về", "đến", "năm", "này", "đó", "để",
    "theo", "như", "trên", "dưới", "gì", "ai", "bao", "nhiêu", "vì", "sao", "hãy",
    "tóm", "tắt", "viết", "ông", "bà", "người", "cuộc", "lần", "đầu", "cuối", "sau",
    "trước", "giữa", "bởi", "làm", "ra", "vào", "đã", "đang", "sẽ", "bị", "do",
}


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[\w]+", text.lower())
    return [w for w in words if len(w) >= 2 and w not in _VI_STOPWORDS]


def _estimate_tokens(text: str) -> int:
    """Ước lượng số token tiếng Việt (~1.45 từ/token hoặc ~3.2 ký tự/token) khi chạy demo offline."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.2))


@dataclass
class PipelineResponse:
    """Cấu trúc kết quả chuẩn hóa dùng chung cho cả RAG thường và GraphRAG trên giao diện."""

    system_name: str
    mode: str  # "live" | "batch_cache" | "demo_offline" | "demo_ppr"
    answer: str
    contexts: list[dict[str, Any]] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    ppr_scores: list[tuple[str, float]] = field(default_factory=list)
    latency_seconds: float = 0.0
    timing_breakdown: dict[str, float] = field(default_factory=dict)
    token_usage: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    note: str = ""
    error: Optional[str] = None
    run_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_all_benchmark_questions(data_dir: Path = PROJECT_ROOT / "data") -> list[dict[str, Any]]:
    """Đọc và gộp toàn bộ bộ câu hỏi benchmark từ các file data/questions_*.json."""
    if not data_dir.exists():
        return []

    questions: list[dict[str, Any]] = []
    for path in sorted(data_dir.glob("questions_*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        items = raw.get("questions") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            continue
        for entry in items:
            if isinstance(entry, dict) and entry.get("question"):
                questions.append(
                    {
                        "id": str(entry.get("id") or f"Q{len(questions) + 1:03d}"),
                        "category": str(entry.get("category") or "unknown"),
                        "question": str(entry.get("question")).strip(),
                        "ground_truth": str(entry.get("ground_truth") or "").strip(),
                        "source_titles": list(entry.get("source_titles") or []),
                        "evidences": list(entry.get("evidences") or []),
                    }
                )

    questions.sort(key=lambda q: q["id"])
    return questions


def discover_graph_files(project_root: Path = PROJECT_ROOT) -> list[tuple[str, Path, bool]]:
    """Tìm file đồ thị thật trong artifacts/graph_rag/ và luôn kèm đồ thị mẫu fallback."""
    discovered: list[tuple[str, Path, bool]] = []
    graph_dir = project_root / "artifacts" / "graph_rag"
    if graph_dir.exists():
        for ext in ("*.graphml", "*.gml", "*.json"):
            for path in sorted(graph_dir.glob(ext)):
                if ext == "*.json":
                    if "result" in path.stem.lower():
                        continue
                    try:
                        data = json.loads(path.read_text(encoding="utf-8-sig"))
                    except (OSError, ValueError):
                        continue
                    if not (isinstance(data, dict) and isinstance(data.get("nodes"), list)
                            and any(isinstance(data.get(key), list) for key in ("links", "edges"))):
                        continue
                discovered.append((f"[Thật] {path.name}", path, False))

    sample_path = ensure_sample_graph_file(SAMPLE_GRAPH_PATH)
    discovered.append((f"[Mẫu] {sample_path.name}", sample_path, True))
    return discovered


def discover_eval_report(project_root: Path = PROJECT_ROOT, filename: str = "eval_report.json") -> tuple[dict[str, Any], bool]:
    """Đọc artifacts/evaluation/eval_report.json nếu có; nếu chưa có thì trả dữ liệu mẫu."""
    report_path = project_root / "artifacts" / "evaluation" / filename
    if report_path.exists():
        data = json.loads(report_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not isinstance(data.get("overall_comparison"), dict):
            raise ValueError("eval_report.json thiếu bảng overall_comparison hợp lệ.")
        return data, bool(data.get("eval_info", {}).get("is_sample"))
    return build_sample_eval_report(), True


def _load_corpus_chunks(
    corpus_path: Path = PROJECT_ROOT / "data" / "corpus_nha_nguyen" / "wiki_nha_nguyen.json",
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[dict[str, str]]:
    """Tách corpus 74 bài Wikipedia Nhà Nguyễn thành các đoạn ~600 ký tự để demo offline."""
    if not corpus_path.exists():
        return []
    try:
        articles = json.loads(corpus_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return []

    chunks: list[dict[str, str]] = []
    step = max(100, chunk_size - overlap)
    for art in articles:
        if not isinstance(art, dict):
            continue
        title = str(art.get("title") or "Wikipedia").strip()
        content = str(art.get("content") or "").strip()
        if not content:
            continue
        for start in range(0, len(content), step):
            piece = content[start : start + chunk_size].strip()
            if len(piece) < 80 and start > 0:
                continue
            chunks.append({"title": title, "text": piece})
            if start + chunk_size >= len(content):
                break
    return chunks


def _search_corpus_chunks(
    question: str,
    chunks: list[dict[str, str]],
    top_n: int = 5,
    use_rerank: bool = True,
) -> list[dict[str, Any]]:
    """Tìm đoạn văn liên quan từ corpus thật dựa trên độ trùng từ khóa tiếng Việt."""
    if not chunks:
        return []

    q_tokens = set(_tokenize(question))
    q_plain_tokens = {_strip_accents(t) for t in q_tokens}
    if not q_tokens:
        return []

    scored: list[tuple[float, float, dict[str, str]]] = []
    for ch in chunks:
        title_norm = ch["title"].lower()
        text_norm = ch["text"].lower()
        t_tokens = set(_tokenize(text_norm))
        title_tokens = set(_tokenize(title_norm))

        overlap = len(q_tokens & t_tokens)
        title_overlap = len(q_tokens & title_tokens)

        if overlap == 0 and title_overlap == 0:
            plain_overlap = len(q_plain_tokens & {_strip_accents(t) for t in t_tokens})
            if plain_overlap < 2:
                continue
            vec_score = plain_overlap / max(1, len(q_plain_tokens)) * 0.55
        else:
            vec_score = (overlap + 1.5 * title_overlap) / max(1, len(q_tokens))

        # Mô phỏng bước rerank ưu tiên các đoạn có mật độ cụm từ khớp sát câu hỏi
        rerank_bonus = 0.0
        if use_rerank:
            bigrams = [f"{w1} {w2}" for w1, w2 in zip(_tokenize(question), _tokenize(question)[1:])]
            phrase_hits = sum(1 for bg in bigrams if bg in text_norm or bg in title_norm)
            rerank_bonus = phrase_hits * 0.12

        rerank_score = min(0.99, vec_score * 0.85 + rerank_bonus) if use_rerank else None
        scored.append((vec_score + rerank_bonus, vec_score, ch))

    scored.sort(key=lambda x: (-x[0], -x[1]))
    results: list[dict[str, Any]] = []
    for combined, vec_s, ch in scored[:top_n]:
        results.append(
            {
                "title": ch["title"],
                "text": ch["text"],
                "vector_score": round(min(0.99, vec_s), 4),
                "rerank_score": round(min(0.99, combined), 4) if use_rerank else None,
            }
        )
    return results


def _load_batch_cache(candidate_paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Nạp kết quả batch có sẵn nếu đã chạy offline trước đó."""
    by_question: dict[str, dict[str, Any]] = {}
    for path in candidate_paths:
        if not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        items = raw.get("results") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            q = str(item.get("question") or "").strip().lower()
            if q and item.get("answer"):
                by_question[q] = item
    return by_question


class BaselineRAGAdapter:
    """Adapter điều phối RAG thường: hỗ trợ Live BaselineRAG, Batch Cache và Demo Offline."""

    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        data_dir: Optional[Path] = None,
        index_dir: Optional[Path] = None,
    ) -> None:
        self.project_root = project_root
        self.data_dir = data_dir or project_root / "data" / "corpus_nha_nguyen"
        self.index_dir = index_dir or project_root / "rag_baseline" / "index_store"
        self._live_rag: Any = None
        self._corpus_chunks: Optional[list[dict[str, str]]] = None

    def is_index_available(self) -> bool:
        if not (self.index_dir / "index.faiss").exists() or not (self.index_dir / "chunks.json").exists():
            return False
        try:
            meta = json.loads((self.index_dir / "index_meta.json").read_text(encoding="utf-8"))
            if meta.get("embedding_model") != self.EMBEDDING_MODEL:
                return False
            if self.data_dir.is_relative_to(self.project_root):
                return meta.get("data_dir_rel") == str(self.data_dir.relative_to(self.project_root)).replace("\\", "/")
            return meta.get("data_dir") == str(self.data_dir.resolve())
        except (OSError, ValueError, TypeError, KeyError):
            return False

    def live_unavailable_reason(self) -> str:
        if not self.is_index_available():
            return "Thiếu FAISS index hoặc chunks.json"
        required = ("faiss", "dotenv", "sentence_transformers", "openai")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if not (importlib.util.find_spec("langchain_text_splitters") or importlib.util.find_spec("langchain")):
            missing.append("langchain-text-splitters")
        return f"Thiếu thư viện: {', '.join(missing)}" if missing else ""

    def _get_chunks(self) -> list[dict[str, str]]:
        if self._corpus_chunks is None:
            self._corpus_chunks = _load_corpus_chunks(
                self.project_root / "data" / "corpus_nha_nguyen" / "wiki_nha_nguyen.json"
            )
        return self._corpus_chunks

    def _get_batch_cache(self) -> dict[str, dict[str, Any]]:
        candidates = sorted((self.project_root / "artifacts" / "rag_baseline").glob("*.json"))
        candidates += sorted((self.project_root / "rag_baseline").glob("batch_results*.json"))
        return _load_batch_cache(candidates)

    def _run_live(self, question: str, use_rerank: bool, history=None) -> PipelineResponse:
        from rag_baseline.config import RAGConfig
        from rag_baseline.rag_pipeline import BaselineRAG

        if self._live_rag is None:
            config = RAGConfig()
            config.data_dir = self.data_dir
            config.index_dir = self.index_dir
            config.embedding_provider = "local"
            config.embedding_model = self.EMBEDDING_MODEL
            config.device = "cpu"
            config.use_fp16 = False
            config.validate()
            rag = BaselineRAG(config=config)
            rag.load_index(expected_data_dir=self.data_dir)
            rag.warmup(use_rerank=use_rerank)
            self._live_rag = rag

        res = self._live_rag.query(
            question=question, use_rerank=use_rerank, history=history,
            retrieval_query=retrieval_question(question, history), include_overview=True,
        )
        if not res.get("answer"):
            raise RuntimeError(f"LLM trả về nội dung trống ({res.get('finish_reason')}).")
        contexts: list[dict[str, Any]] = []
        for ctx in res.get("contexts", []):
            meta = ctx.get("metadata") or {}
            contexts.append(
                {
                    "title": str(meta.get("title") or ctx.get("title") or "Tài liệu"),
                    "text": str(ctx.get("text") or ctx.get("page_content") or ""),
                    "vector_score": ctx.get("vector_score"),
                    "rerank_score": ctx.get("rerank_score"),
                }
            )
        usage = res.get("token_usage") or {}
        return PipelineResponse(
            system_name="RAG thường (FAISS + Rerank)" if use_rerank else "RAG thường (FAISS)",
            mode="live",
            answer=str(res.get("answer") or ""),
            contexts=contexts,
            latency_seconds=float(res.get("latency_seconds") or 0.0),
            timing_breakdown=dict(res.get("timing_breakdown") or {}),
            token_usage={
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            },
            run_config={
                "model_id": res.get("model_name") or self._live_rag.config.model_name,
                "prompt_version": hashlib.sha256(self._live_rag.config.system_prompt.encode()).hexdigest()[:12],
                "chunk_size": self._live_rag.index_meta.get("chunk_size"),
            },
            note=f"Chạy trực tiếp qua BaselineRAG ({res.get('model_name', 'LLM')}).",
        )

    def query(
        self,
        question: str,
        mode: str = "auto",
        use_rerank: bool = True,
        benchmark_item: Optional[dict[str, Any]] = None,
        history: Optional[list[dict[str, str]]] = None,
    ) -> PipelineResponse:
        """Truy vấn RAG thường theo chế độ Auto / Live / Demo Offline."""
        if mode == "live" or (mode == "auto" and self.is_index_available()):
            try:
                return self._run_live(question=question, use_rerank=use_rerank, history=history)
            except Exception as exc:
                if mode == "live":
                    return PipelineResponse(
                        system_name="RAG thường (BaselineRAG)",
                        mode="live",
                        answer="",
                        error=f"Không thể chạy Live BaselineRAG: {exc}",
                    )

        if not history and mode in {"auto", "batch_cache"}:
            if mode == "batch_cache":
                cache = _load_batch_cache([self.project_root / "artifacts" / "rag_baseline/batch_results_rerank.json"])
            else:
                cache = self._get_batch_cache()
            hit = cache.get(question.strip().lower())
            if mode == "batch_cache" and not hit:
                return PipelineResponse("Benchmark", mode, "", error="Chọn một câu trong bộ benchmark đã lưu.")
            if hit:
                usage = hit.get("token_usage") or {}
                raw_ctxs = hit.get("retrieved_chunks") or hit.get("contexts") or []
                norm_ctxs = [
                    c if isinstance(c, dict) else {"title": "Nguồn", "text": str(c)}
                    for c in raw_ctxs
                ]
                return PipelineResponse(
                    system_name="RAG + rerank · Benchmark",
                    mode="batch_cache",
                    answer=str(hit.get("answer") or ""),
                    contexts=norm_ctxs,
                    latency_seconds=float(hit.get("latency_seconds") or 0.0),
                    timing_breakdown=dict(hit.get("timing_breakdown") or {}),
                    token_usage={
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "total_tokens": int(usage.get("total_tokens") or 0),
                    },
                    note="Nạp từ kết quả chạy batch có sẵn.",
                )

        # Fallback: Demo Offline truy xuất thực trên corpus 74 bài Wikipedia Nhà Nguyễn
        t0 = time.perf_counter()
        chunks = self._get_chunks()
        top_contexts = _search_corpus_chunks(retrieval_question(question, history), chunks, top_n=5, use_rerank=use_rerank)
        ret_sec = round(time.perf_counter() - t0, 4)

        if top_contexts:
            excerpts = []
            for idx, ctx in enumerate(top_contexts[:3], start=1):
                snippet = ctx["text"][:260].rsplit(" ", 1)[0]
                excerpts.append(f"{idx}. **[{ctx['title']}]**: {snippet}…")
            answer = (
                "Dựa trên các đoạn văn bản tìm được từ Wikipedia Nhà Nguyễn (chế độ Demo Offline):\n\n"
                + "\n".join(excerpts)
            )
            if benchmark_item and benchmark_item.get("category") == "unanswerable":
                answer = (
                    "Ngữ cảnh truy xuất từ tập tài liệu Nhà Nguyễn không chứa thông tin cụ thể "
                    "để khẳng định câu hỏi này (không đủ căn cứ trả lời)."
                )
        else:
            answer = "Không tìm thấy đoạn văn phù hợp trong corpus Wikipedia Nhà Nguyễn."

        prompt_text = question + "\n" + "\n".join(c["text"] for c in top_contexts)
        prompt_tokens = _estimate_tokens(prompt_text) + 120
        completion_tokens = _estimate_tokens(answer)
        total_sec = round(time.perf_counter() - t0, 4)

        return PipelineResponse(
            system_name="RAG thường (Demo Offline)",
            mode="demo_offline",
            answer=answer,
            contexts=top_contexts,
            latency_seconds=total_sec,
            timing_breakdown={"retrieval_seconds": ret_sec, "rerank_seconds": 0.0, "llm_seconds": 0.0},
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            note="Chế độ Demo Offline (truy xuất trực tiếp trên 74 bài Wikipedia Nhà Nguyễn, chưa gọi LLM/FAISS index).",
        )


class GraphRAGAdapter:
    """Adapter cho GraphRAG (LightRAG/HippoRAG2): hỗ trợ Live module của Cường, Batch Cache và Demo Graph-PPR."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root
        self._corpus_chunks: Optional[list[dict[str, str]]] = None

    def lightrag_unavailable_reason(self) -> str:
        missing = [pkg for pkg in ("lightrag", "tiktoken") if importlib.util.find_spec(pkg) is None]
        folder = Path(os.getenv("GRAPHRAG_INDEX_DIR") or self.project_root / "graph_rag/index_store")
        problems = []
        if missing:
            problems.append("thiếu " + ", ".join(missing))
        if not (folder / "graph_chunk_entity_relation.graphml").is_file() or not (folder / "vdb_chunks.json").is_file():
            problems.append("thiếu chỉ mục LightRAG")
        return ", ".join(problems)

    def is_live_module_available(self) -> bool:
        return all(importlib.util.find_spec(name) is not None for name in ("graph_rag", "lightrag", "tiktoken"))

    def _generate_from_graph(self, question, history, contexts, matched, neighbors, paths, scores, start):
        """Answer from retrieved graph evidence without relying on a LightRAG vector store."""
        from rag_baseline.config import RAGConfig
        from rag_baseline.rag_pipeline import BaselineRAG

        config = RAGConfig()
        if not contexts:
            raise ValueError("Không tìm được bằng chứng trong đồ thị đang chọn.")
        contexts = [dict(c, text=c["text"][:2400]) for c in contexts]
        sources = [{"metadata": {"title": c["title"]}, "text": c["text"]} for c in contexts]
        llm_start = time.perf_counter()
        result = BaselineRAG(config=config).call_llm(question, sources, history=history)
        end = time.perf_counter()
        if not result["answer"]:
            raise RuntimeError(f"LLM trả về nội dung trống ({result.get('finish_reason')}).")
        return PipelineResponse(
            system_name="GraphRAG (GraphML + PageRank)", mode="live", answer=result["answer"],
            contexts=contexts, entities=matched + neighbors[:8], relations=paths, ppr_scores=scores,
            latency_seconds=end - start, token_usage=result["token_usage"],
            timing_breakdown={"graph_retrieval_seconds": llm_start - start, "llm_seconds": end - llm_start},
            run_config={"model_id": result["model_name"], "retriever": "GraphML + Personalized PageRank"},
            note=f"Truy xuất trực tiếp trên đồ thị và sinh câu trả lời bằng {result['model_name']}.",
        )

    def _get_chunks(self) -> list[dict[str, str]]:
        if self._corpus_chunks is None:
            self._corpus_chunks = _load_corpus_chunks(
                self.project_root / "data" / "corpus_nha_nguyen" / "wiki_nha_nguyen.json"
            )
        return self._corpus_chunks

    def _get_batch_cache(self) -> dict[str, dict[str, Any]]:
        candidates = sorted((self.project_root / "artifacts" / "graph_rag").glob("*.json"))
        return _load_batch_cache(candidates)

    def _run_live(self, question: str, history=None) -> PipelineResponse:
        import graph_rag  # type: ignore

        search_text = retrieval_question(question, history)
        if search_text != question:
            topic = search_text[len(question):].strip()
            question = f"Chủ đề các lượt trước: {topic}\nCâu hỏi hiện tại: {question}"

        if hasattr(graph_rag, "query_graph_rag"):
            res = graph_rag.query_graph_rag(question, history=history)
        elif hasattr(graph_rag, "GraphRAGPipeline"):
            pipeline = graph_rag.GraphRAGPipeline()
            res = pipeline.query(question, history=history)
        else:
            raise RuntimeError(
                "Module `graph_rag` chưa cung cấp `query_graph_rag(question)` hoặc `GraphRAGPipeline`."
            )

        usage = res.get("token_usage") or {}
        raw_ctxs = res.get("contexts") or []
        norm_ctxs = [
            c if isinstance(c, dict) else {"title": "GraphRAG Context", "text": str(c)}
            for c in raw_ctxs
        ]
        return PipelineResponse(
            system_name="GraphRAG (Live)",
            mode="live",
            answer=str(res.get("answer") or ""),
            contexts=norm_ctxs,
            entities=list(res.get("entities") or []),
            relations=list(res.get("relations") or []),
            latency_seconds=float(res.get("latency_seconds") or 0.0),
            timing_breakdown=dict(res.get("timing_breakdown") or {}),
            token_usage={
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            },
            run_config={key: res.get(key) for key in ("model_id", "prompt_version", "chunk_size")},
            note="Chạy trực tiếp qua module GraphRAG của nhóm.",
        )

    def query(
        self,
        question: str,
        graph: nx.Graph,
        mode: str = "auto",
        hops: int = 1,
        max_nodes: int = 35,
        benchmark_item: Optional[dict[str, Any]] = None,
        history: Optional[list[dict[str, str]]] = None,
    ) -> PipelineResponse:
        """Use the explicitly selected graph backend for live queries."""
        if mode == "live" or (mode == "auto" and self.is_live_module_available()):
            try:
                return self._run_live(question, history=history)
            except Exception as exc:
                if mode == "live":
                    return PipelineResponse(
                        system_name="GraphRAG (Live)",
                        mode="live",
                        answer="",
                        error=f"Không thể chạy Live GraphRAG: {exc}",
                    )

        if not history and mode in {"auto", "batch_cache"}:
            if mode == "batch_cache":
                cache = _load_batch_cache([self.project_root / "artifacts" / "graph_rag/lightrag_results.json"])
            else:
                cache = self._get_batch_cache()
            hit = cache.get(question.strip().lower())
            if mode == "batch_cache" and not hit:
                return PipelineResponse("Benchmark", mode, "", error="Chọn một câu trong bộ benchmark đã lưu.")
            if hit:
                usage = hit.get("token_usage") or {}
                raw_ctxs = hit.get("contexts") or []
                norm_ctxs = [
                    c if isinstance(c, dict) else {"title": "GraphRAG", "text": str(c)}
                    for c in raw_ctxs
                ]
                return PipelineResponse(
                    system_name="LightRAG · Benchmark",
                    mode="batch_cache",
                    answer=str(hit.get("answer") or ""),
                    contexts=norm_ctxs,
                    entities=list(hit.get("entities") or []),
                    relations=list(hit.get("relations") or []),
                    latency_seconds=float(hit.get("latency_seconds") or 0.0),
                    timing_breakdown=dict(hit.get("timing_breakdown") or {}),
                    token_usage={
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "total_tokens": int(usage.get("total_tokens") or 0),
                    },
                    note="Nạp từ kết quả batch GraphRAG có sẵn.",
                )

        # Shared graph retrieval for live generation and the offline preview.
        t0 = time.perf_counter()
        search_text = retrieval_question(question, history)
        sub_res = extract_query_subgraph(
            graph=graph,
            query_text=search_text,
            hops=hops,
            max_nodes=max_nodes,
        )
        matched = sub_res["matched_nodes"]
        neighbors = sub_res["neighbor_nodes"]
        ppr_scores = sub_res["ppr_scores"]
        paths = sub_res["paths"]

        # Tạo ngữ cảnh từ mô tả thực thể + chuỗi quan hệ đa bước + bài viết liên quan
        contexts: list[dict[str, Any]] = []
        for node in matched[:5]:
            desc = str(graph.nodes[node].get("description") or "").strip() if graph.has_node(node) else ""
            etype = str(graph.nodes[node].get("entity_type") or "ENTITY") if graph.has_node(node) else "ENTITY"
            contexts.append(
                {
                    "title": f"Thực thể [{etype}]: {node}",
                    "text": desc or f"Thực thể trung tâm trong đồ thị liên quan tới câu hỏi.",
                }
            )

        if paths:
            contexts.append(
                {
                    "title": f"Chuỗi quan hệ đồ thị ({len(paths)} cạnh lân cận)",
                    "text": "\n".join(f"• {p}" for p in paths[:8]),
                }
            )

        # Bổ sung đoạn văn bản thực từ corpus gắn với các thực thể tìm được (giống bước local+global của LightRAG)
        entity_query = search_text + " " + " ".join(matched[:4])
        doc_hits = _search_corpus_chunks(entity_query, self._get_chunks(), top_n=2, use_rerank=True)
        contexts.extend(doc_hits)
        if mode == "graph_live":
            try:
                return self._generate_from_graph(
                    question, history, contexts, matched, neighbors, paths, ppr_scores, t0
                )
            except Exception as exc:
                return PipelineResponse("GraphRAG (GraphML + PageRank)", "live", "",
                                        error=f"Không thể chạy GraphRAG trên GraphML: {exc}")

        if benchmark_item and benchmark_item.get("category") == "unanswerable":
            answer = (
                "Đồ thị tri thức Nhà Nguyễn không có thực thể hay quan hệ nào cung cấp thông tin "
                "trả lời câu hỏi này (không đủ bằng chứng trong đồ thị)."
            )
        elif paths:
            entity_summary = ", ".join(f"**{e}**" for e in matched[:4])
            rel_lines = "\n".join(f"- {p}" for p in paths[:5])
            answer = (
                f"Truy xuất theo đồ thị tri thức từ các thực thể hạt giống {entity_summary} "
                f"(mở rộng {hops}-hop + Personalized PageRank) thu được chuỗi liên kết:\n\n"
                f"{rel_lines}"
            )
        else:
            answer = "Chưa tìm thấy chuỗi quan hệ phù hợp trong đồ thị tri thức hiện tại."

        # Mô phỏng chi phí token thực tế hơn cho GraphRAG (kèm entity descriptions + relation context)
        graph_context_text = "\n".join(c["text"] for c in contexts)
        prompt_tokens = _estimate_tokens(question + "\n" + graph_context_text) + len(paths) * 45 + 320
        completion_tokens = _estimate_tokens(answer) + 60
        total_sec = round(time.perf_counter() - t0, 4)

        return PipelineResponse(
            system_name="GraphRAG (Demo Graph-PPR)",
            mode="demo_ppr",
            answer=answer,
            contexts=contexts,
            entities=matched + neighbors[:8],
            relations=paths,
            ppr_scores=ppr_scores,
            latency_seconds=total_sec,
            timing_breakdown={"graph_retrieval_seconds": total_sec},
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            note=(
                "Chế độ Demo Graph-PPR: chạy trực tiếp trích xuất thực thể, mở rộng lân cận & "
                "Personalized PageRank trên file đồ thị đang chọn (chưa gọi LLM LightRAG)."
            ),
        )
