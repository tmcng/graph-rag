"""Unit tests cho toàn bộ 5 khối của module rag_baseline và các tính năng tích hợp trên main."""

from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from rag_baseline.config import RAGConfig
from rag_baseline.rag_pipeline import (
    BaselineRAG,
    _extract_token_usage,
    format_chunk_for_retrieval,
    get_index_incompatibility_reasons,
    load_and_chunk_documents,
)
from rag_baseline.run_batch import load_questions, run_batch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _DummyEmbedder:
    """Embedder tất định gọn nhẹ cho unit test (không cần tải model HuggingFace)."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            low = text.lower()
            for j in range(max(1, len(low) - 2)):
                vecs[i, hash(low[j : j + 3]) % self.dim] += 1.0
        return vecs


class _DummyReranker:
    """CrossEncoder giả lập chấm điểm theo độ trùng từ vựng trong [0, 1]."""

    def predict(self, pairs: list[tuple[str, str]], **kwargs) -> list[float]:
        scores: list[float] = []
        for q, doc in pairs:
            q_words = set(q.lower().split())
            d_words = set(doc.lower().split())
            scores.append(min(1.0, len(q_words & d_words) / max(1, len(q_words))))
        return scores


class _DummyLLMClient:
    """OpenAI-compatible client giả lập ghi lại lịch sử messages gửi đi."""

    def __init__(self) -> None:
        self.seen_messages: list[list[dict[str, str]]] = []
        self.chat = types.SimpleNamespace(completions=self)

    def create(self, model: str, messages: list[dict[str, str]], **kwargs):
        self.seen_messages.append(list(messages))
        choice = types.SimpleNamespace(
            message=types.SimpleNamespace(content=f"Câu trả lời thử nghiệm ({model})"),
            finish_reason="stop",
        )
        usage = types.SimpleNamespace(prompt_tokens=320, completion_tokens=45, total_tokens=365)
        return types.SimpleNamespace(choices=[choice], usage=usage, model=model)


class BaselineRAGTests(unittest.TestCase):
    def test_chunking_mock_and_title_prefixing(self) -> None:
        mock_dir = PROJECT_ROOT / "rag_baseline" / "data_mock"
        chunks = load_and_chunk_documents(mock_dir, chunk_size=600, chunk_overlap=100)
        titles = {c["metadata"]["title"] for c in chunks}
        self.assertEqual(len(titles), 5)
        self.assertGreaterEqual(len(chunks), 30)

        # Chunk đầu không lặp tiêu đề; chunk giữa bài được ghép tiêu đề để giữ ngữ cảnh
        c0 = next(c for c in chunks if c["metadata"]["chunk_index_in_doc"] == 0)
        cmid = next(c for c in chunks if c["metadata"]["chunk_index_in_doc"] > 0)
        self.assertFalse(
            format_chunk_for_retrieval(c0).startswith(f"{c0['metadata']['title']}\n{c0['metadata']['title']}")
        )
        self.assertTrue(format_chunk_for_retrieval(cmid).startswith(f"{cmid['metadata']['title']}\n"))

    def test_load_nguyen_corpus_and_80_questions(self) -> None:
        corpus_dir = PROJECT_ROOT / "data" / "corpus_nha_nguyen"
        data_dir = PROJECT_ROOT / "data"
        if not corpus_dir.exists() or not data_dir.exists():
            self.skipTest("Thiếu bộ dữ liệu Nhà Nguyễn trong data/")

        chunks = load_and_chunk_documents(corpus_dir, chunk_size=600, chunk_overlap=100)
        titles = {c["metadata"]["title"] for c in chunks}
        self.assertEqual(len(titles), 74)
        self.assertGreater(len(chunks), 3000)

        questions = load_questions(data_dir)
        self.assertEqual(len(questions), 80)
        self.assertEqual(questions[0]["id"], "Q001")
        self.assertEqual(questions[-1]["id"], "Q080")

    def test_build_load_query_rerank_history_and_overview(self) -> None:
        mock_dir = PROJECT_ROOT / "rag_baseline" / "data_mock"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            idx_dir = tmp / "index_store"
            cfg = RAGConfig(
                data_dir=mock_dir,
                index_dir=idx_dir,
                chunk_size=600,
                chunk_overlap=100,
                top_k=10,
                top_n=3,
                use_rerank=True,
                model_name="qwen2.5:3b",
            )

            # Khối 2: Tách biệt build_index() và load_index()
            builder = BaselineRAG(config=cfg, embedder=_DummyEmbedder())
            meta = builder.build_index(show_progress=False)
            self.assertTrue((idx_dir / "index.faiss").exists())
            self.assertTrue((idx_dir / "chunks.json").exists())
            self.assertTrue((idx_dir / "index_meta.json").exists())
            self.assertGreater(meta["num_chunks"], 0)

            llm = _DummyLLMClient()
            rag = BaselineRAG(
                config=cfg,
                embedder=_DummyEmbedder(),
                reranker=_DummyReranker(),
                llm_client=llm,
            )
            rag.load_index()
            self.assertTrue(rag.is_index_loaded())

            # Khối 3 & 5: Bật / tắt rerank và đo latency + token
            res_rerank = rag.query("Vua Lý Thái Tổ ban hành Chiếu dời đô năm nào?", use_rerank=True)
            self.assertEqual(len(res_rerank["contexts"]), 3)
            self.assertIsNotNone(res_rerank["contexts"][0]["rerank_score"])
            self.assertEqual(res_rerank["token_usage"]["total_tokens"], 365)
            self.assertGreaterEqual(res_rerank["latency_seconds"], 0.0)

            res_no_rerank = rag.query("Vua Lý Thái Tổ ban hành Chiếu dời đô năm nào?", use_rerank=False)
            self.assertEqual(len(res_no_rerank["contexts"]), 3)
            self.assertIsNone(res_no_rerank["contexts"][0]["rerank_score"])
            self.assertEqual(res_no_rerank["timing_breakdown"]["rerank_seconds"], 0.0)

            # Kiểm tra hỗ trợ lịch sử hội thoại & include_overview (tích hợp Streamlit chat)
            history = [
                {"role": "user", "content": "Cho mình hỏi về nhà Lý"},
                {"role": "assistant", "content": "Nhà Lý trị vì từ 1009 đến 1225."},
            ]
            res_chat = rag.query(
                "Hãy giới thiệu về Hà Nội",
                use_rerank=False,
                history=history,
                include_overview=True,
            )
            self.assertTrue(
                any(
                    ctx["metadata"]["title"] == "Hà Nội" and ctx["metadata"]["chunk_index_in_doc"] == 0
                    for ctx in res_chat["contexts"]
                )
            )
            sent_roles = [m["role"] for m in llm.seen_messages[-1]]
            self.assertEqual(sent_roles, ["system", "user", "assistant", "user"])

            # Phát hiện lệch cấu hình index (chunk_size / embedding_model)
            cfg_changed = RAGConfig(data_dir=mock_dir, index_dir=idx_dir, chunk_size=1000, chunk_overlap=100)
            reasons = get_index_incompatibility_reasons(rag.index_meta, cfg_changed)
            self.assertTrue(any("chunk_size" in r for r in reasons))

    def test_run_batch_and_resume_checkpoint(self) -> None:
        mock_dir = PROJECT_ROOT / "rag_baseline" / "data_mock"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            idx_dir = tmp / "idx"
            q_file = tmp / "questions.json"
            out_file = tmp / "out.json"
            q_file.write_text(
                json.dumps(
                    [
                        {"id": "Q001", "category": "fact_retrieval", "question": "Hà Nội là thủ đô nước nào?"},
                        {"id": "Q002", "category": "fact_retrieval", "question": "Nhà Trần lập năm nào?"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            cfg = RAGConfig(data_dir=mock_dir, index_dir=idx_dir, top_k=6, top_n=2, model_name="qwen2.5:3b")
            llm = _DummyLLMClient()
            rag = BaselineRAG(config=cfg, embedder=_DummyEmbedder(), reranker=_DummyReranker(), llm_client=llm)

            rep1 = run_batch(questions_path=q_file, output_path=out_file, rag=rag, use_rerank=True, resume=False)
            self.assertEqual(rep1["summary"]["succeeded"], 2)
            self.assertEqual(len(llm.seen_messages), 2)

            # Chạy lại với resume=True phải giữ nguyên cả 2 câu mà không gọi thêm LLM
            rep2 = run_batch(questions_path=q_file, output_path=out_file, rag=rag, use_rerank=True, resume=True)
            self.assertEqual(rep2["run_info"]["resumed_count"], 2)
            self.assertEqual(len(llm.seen_messages), 2)

    def test_token_usage_openai_and_ollama_fallback(self) -> None:
        openai_resp = types.SimpleNamespace(
            usage=types.SimpleNamespace(prompt_tokens=150, completion_tokens=25, total_tokens=175)
        )
        u1 = _extract_token_usage(openai_resp)
        self.assertEqual((u1["prompt_tokens"], u1["completion_tokens"], u1["total_tokens"]), (150, 25, 175))
        self.assertEqual(u1["source"], "openai_usage")

        ollama_resp = types.SimpleNamespace(usage=None, prompt_eval_count=210, eval_count=35)
        u2 = _extract_token_usage(ollama_resp)
        self.assertEqual((u2["prompt_tokens"], u2["completion_tokens"], u2["total_tokens"]), (210, 35, 245))
        self.assertEqual(u2["source"], "ollama_eval_count")


if __name__ == "__main__":
    unittest.main()
