"""Fill dashboard metrics from recorded runs and validated per-context judgments."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .context_precision import CACHE, REPORT, fingerprint, validate_labels
from .evaluate import _save_report, render_markdown_summary

# Snapshot of graph_rag/config.py for the baseline run, not a billing API.
BASELINE_RATES = {"gemini-2.5-flash": (0.15, 0.60)}


def summarize(rows, stats):
    if not rows:
        return
    for field in ("context_precision", "noise_ratio", "cost_usd"):
        if all(r.get(field) is not None for r in rows):
            stats[field] = mean(r[field] for r in rows)
    stats["contexts_count"] = sum(len(r["contexts"]) for r in rows)
    stats["useful_contexts"] = sum(sum(r["context_labels"]) for r in rows)
    if all(r.get("latency_seconds") is not None for r in rows):
        stats["p50"], stats["p95"] = map(float, np.percentile([r["latency_seconds"] for r in rows], [50, 95]))
    for field in ("retrieval_seconds", "graph_retrieval_seconds", "rerank_seconds", "llm_seconds"):
        times = [r["timing_breakdown"].get(field) for r in rows]
        if None not in times:
            stats[field] = mean(times)


def verify_shared_corpus(report):
    rag = report["overall_comparison"].get("rag_rerank", {}).get("indexing_cost") or {}
    graph = report["overall_comparison"].get("lightrag", {}).get("indexing_cost") or {}
    if rag.get("data_dir_rel") != "data/corpus_nha_nguyen" or not graph.get("corpus_tokens"):
        return
    store = Path("rag_baseline/index_store")
    if not (store / "chunks.json").exists() or not (store / "index_meta.json").exists():
        return
    meta = json.loads((store / "index_meta.json").read_text(encoding="utf-8"))
    if meta.get("created_at_utc") != rag.get("created_at_utc"):
        return
    corpus = Path(rag["data_dir_rel"]) / "wiki_nha_nguyen.json"
    articles = json.loads(corpus.read_text(encoding="utf-8-sig"))
    texts = {a["title"]: " ".join(a["content"].split()) for a in articles}
    chunks = json.loads((store / "chunks.json").read_text(encoding="utf-8"))
    if (len(chunks) == rag["num_chunks"] and len(texts) == graph["num_articles"]
            and {c["metadata"]["title"] for c in chunks} == set(texts)
            and all(" ".join(c["text"].split()) in texts[c["metadata"]["title"]] for c in chunks)):
        report["eval_info"]["versions"]["rag_rerank"]["corpus_tokens"] = graph["corpus_tokens"]
        rag.update(corpus_tokens=graph["corpus_tokens"], num_articles=len(texts))


def complete(report, cache, model):
    info = report["eval_info"]
    rows = report["per_question"]
    for row in rows:
        count = len(row["contexts"])
        labels = cache[fingerprint(row, model)] if count else []
        validate_labels(labels, count)
        row["context_labels"] = labels
        row["context_precision"] = sum(labels) / count if count else None
        row["noise_ratio"] = (count - sum(labels)) / count if count else None
        if (row["system"] == "rag_rerank" and row.get("cost_usd") is None
                and row.get("model_name") in BASELINE_RATES
                and row.get("prompt_tokens") is not None and row.get("completion_tokens") is not None):
            price_in, price_out = BASELINE_RATES[row["model_name"]]
            row["cost_usd"] = (row["prompt_tokens"] * price_in + row["completion_tokens"] * price_out) / 1e6
            row["cost_basis"] = "project_estimate"
    verify_shared_corpus(report)
    for method, overall in report["overall_comparison"].items():
        subset = [r for r in rows if r["system"] == method]
        summarize(subset, overall)
        if method == "lightrag":
            source = Path(info["systems"][method].replace("\\", "/"))
            if source == Path("artifacts/graph_rag/lightrag_results.json"):
                # The bundled pipeline sets QueryParam(enable_rerank=False).
                config = json.loads(source.read_text(encoding="utf-8-sig"))["run_info"]["config"]
                overall["rerank_enabled"] = config.get("enable_rerank", False)
        for category, methods in report["by_category"].items():
            if method in methods:
                if "rerank_enabled" in overall:
                    methods[method]["rerank_enabled"] = overall["rerank_enabled"]
                summarize([r for r in subset if r["category"] == category], methods[method])
        if method == "rag_rerank" and overall.get("indexing_cost"):
            cost = overall["indexing_cost"]
            source = Path(info["systems"][method].replace("\\", "/"))
            run = json.loads(source.read_text(encoding="utf-8-sig"))["run_info"]
            if (run["config"].get("embedding_provider") == "local" and cost.get("created_at_utc")
                    and run["index_meta"].get("created_at_utc") == cost["created_at_utc"]):
                cost.update(llm_calls=0, prompt_tokens=0, completion_tokens=0, total_tokens=0,
                            cost_usd=0, embedding_provider="local")
    info["context_judge_model"] = model
    info["baseline_rates_usd_per_million"] = BASELINE_RATES


if __name__ == "__main__":
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    complete(report, json.loads(CACHE.read_text(encoding="utf-8")), report["eval_info"]["judge_model"])
    markdown = render_markdown_summary(report)
    _save_report(REPORT, report)
    REPORT.with_name("eval_summary.md").write_text(markdown, encoding="utf-8")
