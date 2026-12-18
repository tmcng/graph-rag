"""Refresh incompatible imports kept alive by an existing Streamlit process."""
from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path
from threading import RLock

_lock = RLock()


def _accepts(method, *names):
    params = inspect.signature(method).parameters
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()) or all(
        name in params for name in names
    )


def refresh_chat_imports():
    """Run before binding the UI imports, without loading optional models on startup."""
    with _lock:
        adapters = importlib.import_module("demo_app.adapters")
        if getattr(adapters, "LOADED_MTIME", None) != Path(adapters.__file__).stat().st_mtime_ns:
            importlib.reload(adapters)
            importlib.reload(sys.modules["demo_app"])

        pipeline = sys.modules.get("rag_baseline.rag_pipeline")
        if pipeline and hasattr(pipeline, "BaselineRAG"):
            cls = pipeline.BaselineRAG
            if (not _accepts(cls.query, "history", "retrieval_query", "include_overview")
                    or not _accepts(cls.call_llm, "history")):
                importlib.reload(pipeline)
                importlib.reload(sys.modules["rag_baseline"])

        live = sys.modules.get("demo_app.live")
        if live and hasattr(live, "run_queries") and not _accepts(live.run_queries, "turns"):
            importlib.reload(live)
