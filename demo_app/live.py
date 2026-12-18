"""Run selected adapters concurrently and record session measurements off the UI thread."""

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import streamlit as st

from demo_app.adapters import PipelineResponse
from demo_app.dashboard_state import normalized_question
from demo_app.conversation import history_messages


def classify(question, benchmark):
    if benchmark:
        return benchmark["category"]
    text = normalized_question(question)
    for category, phrases in (
        ("creative_generation", ("hãy viết", "sáng tác", "đóng vai", "soạn ", "viết một", "viết bài")),
        ("contextual_summarization", ("tóm tắt", "tổng hợp", "khái quát", "tổng quan")),
        ("complex_reasoning", ("vì sao", "tại sao", "so sánh", "nếu ", "nguyên nhân", "ảnh hưởng", "mối quan hệ")),
    ):
        if any(p in text for p in phrases):
            return category
    return "fact_retrieval"


@st.cache_resource
def workers():
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="qa")


@st.cache_resource
def writer():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="trace")


def _append(path, records):
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _query(name, adapter, kwargs):
    start = perf_counter()
    try:
        result = adapter.query(**kwargs)
    except Exception as exc:
        mode = "live" if kwargs["mode"] == "graph_live" else kwargs["mode"]
        result = PipelineResponse(name, mode, "", error=str(exc))
    if result.error or not result.latency_seconds:
        result.latency_seconds = perf_counter() - start
    return result


def run_queries(cfg, question, benchmark, adapters, graph=None, turns=()):
    rag, gr = adapters
    tasks = {}
    if cfg.get("rag_mode") == "batch_cache":
        turns = ()
        if benchmark:
            question = benchmark["question"]
    common = dict(question=question, benchmark_item=benchmark)
    if cfg["rag_enabled"]:
        tasks["rag"] = workers().submit(_query, "RAG + rerank", cfg.get("rag_adapter", rag),
                                        dict(**common, mode=cfg.get("rag_mode", "live"), use_rerank=True,
                                             history=history_messages(turns, "rag")))
    if cfg["graphrag_enabled"]:
        tasks["graphrag"] = workers().submit(
            _query, "GraphRAG", gr, dict(**common, graph=graph, hops=cfg["hops"],
                                       history=history_messages(turns, "graphrag"),
                                       max_nodes=min(40, cfg["max_nodes"]),
                                       mode=cfg["graphrag_mode"]))
    results = {key: task.result() for key, task in tasks.items()}
    level = classify(question, benchmark)
    records = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for key, result in results.items():
        if result.mode != "live":
            continue
        records.append({
            "UTC": now, "Pipeline": key, "Nhóm câu hỏi": level,
            "Nguồn nhãn": "Benchmark" if benchmark else "Ước đoán", "Trạng thái": "Lỗi" if result.error else "OK",
            "Tổng (s)": round(result.latency_seconds, 3),
            "Token": result.token_usage.get("total_tokens") or None,
            **{k: v for k, v in result.timing_breakdown.items() if k.endswith("_seconds")},
            **result.run_config,
        })
    if records:
        if "trace_path" not in st.session_state:
            folder = Path(tempfile.mkdtemp(prefix="graph_rag_session_"))
            st.session_state.trace_path = folder / "live.jsonl"
        st.session_state.trace_write = writer().submit(_append, st.session_state.trace_path, records)
        st.session_state.setdefault("live_measurements", []).extend(records)
    return results.get("rag"), results.get("graphrag")
