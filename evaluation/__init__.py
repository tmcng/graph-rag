"""Module đánh giá pipeline RAG và GraphRAG theo bộ metric của GraphRAG-Bench."""

from .evaluate import evaluate_systems, load_system_results
from .graph_metrics import compute_graph_metrics
from .metrics import (
    JudgeClient,
    compute_evidence_recall_lexical,
    compute_rouge_l,
    compute_source_hit,
)

__all__ = [
    "JudgeClient",
    "compute_evidence_recall_lexical",
    "compute_graph_metrics",
    "compute_rouge_l",
    "compute_source_hit",
    "evaluate_systems",
    "load_system_results",
]
