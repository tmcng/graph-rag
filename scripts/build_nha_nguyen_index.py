"""Build the live RAG index from the same 74-article corpus used by the demo."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_baseline.config import RAGConfig
from rag_baseline.rag_pipeline import BaselineRAG


def main() -> None:
    corpus_dir = PROJECT_ROOT / "data" / "corpus_nha_nguyen"
    target = PROJECT_ROOT / "rag_baseline" / "index_store"
    staging = PROJECT_ROOT / "rag_baseline" / "index_store_build"
    config = RAGConfig()
    config.data_dir = corpus_dir
    config.index_dir = staging
    config.embedding_provider = "local"
    config.embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    config.device = "cpu"
    config.use_fp16 = False
    config.validate()

    rag = BaselineRAG(config=config)
    meta = rag.build_index(show_progress=True)
    if meta["num_chunks"] < 74:
        raise RuntimeError("Index có quá ít đoạn so với 74 bài nguồn.")
    rag.load_index(expected_data_dir=corpus_dir)
    titles = {c["metadata"]["title"] for c in rag.chunks}
    if len(titles) != 74:
        raise RuntimeError(f"Index chỉ có {len(titles)}/74 bài; chưa thay thế index cũ.")

    for name in ("index.faiss", "chunks.json", "index_meta.json"):
        (staging / name).replace(target / name)
    print(f"Index ready: {meta['num_chunks']} chunks, {len(titles)} articles")


if __name__ == "__main__":
    main()
