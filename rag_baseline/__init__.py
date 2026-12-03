"""Gói Baseline RAG sử dụng BAAI/bge-m3, FAISS, BAAI/bge-reranker-v2-m3 và OpenAI-compatible LLM."""

from .config import RAGConfig, get_default_config
from .rag_pipeline import BaselineRAG, load_and_chunk_documents

__all__ = ["RAGConfig", "get_default_config", "BaselineRAG", "load_and_chunk_documents"]
