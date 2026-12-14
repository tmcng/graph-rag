"""Session-only measurements for the interactive demo dashboard."""

from __future__ import annotations

from typing import Any


BATCH_SIZE = 5
TOP1_THRESHOLDS = {
    "demo_offline": 0.60,
    "vector": 0.60,
    "rerank": 0.65,
}


def normalized_question(question: str) -> str:
    return " ".join(question.casefold().split())


def new_live_state() -> dict[str, list[Any]]:
    return {"published": [], "pending": [], "seen": []}


def top1_relevance(mode: str, contexts: list[dict[str, Any]]) -> dict[str, Any]:
    """Gate a free question using the best returned RAG context."""
    if not contexts:
        return {"eligible": False, "reason": "Không có đoạn truy xuất để chấm điểm top 1."}

    top = contexts[0]
    score_name = "vector_score"
    threshold_name = "demo_offline" if mode == "demo_offline" else "vector"
    if mode != "demo_offline" and top.get("rerank_score") is not None:
        score_name = "rerank_score"
        threshold_name = "rerank"

    try:
        score = float(top[score_name])
    except (KeyError, TypeError, ValueError):
        return {"eligible": False, "reason": "Kết quả top 1 không có điểm truy xuất hợp lệ."}

    # Rerank logits are not comparable with normalized scores.
    if not 0.0 <= score <= 1.0:
        return {"eligible": False, "reason": "Điểm top 1 nằm ngoài thang 0–1; chưa thể so ngưỡng."}

    threshold = TOP1_THRESHOLDS[threshold_name]
    return {
        "eligible": score >= threshold,
        "score": score,
        "score_name": score_name,
        "threshold": threshold,
        "reason": f"Top 1 {score_name}={score:.4f}; ngưỡng {threshold:.2f}.",
    }


def record_eligible_question(
    state: dict[str, list[Any]],
    question: str,
    rag_tokens: int,
    graph_tokens: int,
    rag_latency: float,
    graph_latency: float,
) -> str:
    """Publish only after five distinct eligible questions have accumulated."""
    key = normalized_question(question)
    if key in state["seen"]:
        return "duplicate"

    state["seen"].append(key)
    state["pending"].append(
        {
            "question": question,
            "rag_tokens": int(rag_tokens),
            "graph_tokens": int(graph_tokens),
            "rag_latency": float(rag_latency),
            "graph_latency": float(graph_latency),
        }
    )
    if len(state["pending"]) >= BATCH_SIZE:
        state["published"].extend(state["pending"])
        state["pending"].clear()
        return "published"
    return "pending"


def mean_measures(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {}
    count = len(records)
    return {
        key: sum(float(row[key]) for row in records) / count
        for key in ("rag_tokens", "graph_tokens", "rag_latency", "graph_latency")
    }
