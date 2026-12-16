"""CLI chạy hàng loạt bộ câu hỏi benchmark (80 câu) qua GraphRAG -> xuất chuẩn evaluation/evaluate.py."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional

from .config import PROJECT_ROOT, GraphRAGConfig
from .pipeline import GraphRAGPipeline


def load_benchmark_questions(questions_path: str | Path) -> List[Dict[str, Any]]:
    """Đọc 1 file questions_*.json hoặc gộp toàn bộ questions_*.json trong thư mục data/."""
    path = Path(questions_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn câu hỏi: {path}")

    files = sorted(path.glob("questions_*.json")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"Không tìm thấy file questions_*.json trong: {path}")

    normalized: List[Dict[str, Any]] = []
    for fp in files:
        raw = json.loads(fp.read_text(encoding="utf-8-sig"))
        items = raw.get("questions") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            continue
        for entry in items:
            if not isinstance(entry, dict):
                continue
            q_text = str(entry.get("question") or entry.get("query") or "").strip()
            if not q_text:
                continue
            normalized.append(
                {
                    "id": str(entry.get("id") or f"Q{len(normalized) + 1:03d}"),
                    "category": str(entry.get("category") or entry.get("type") or "unknown"),
                    "question": q_text,
                    "ground_truth": entry.get("ground_truth")
                    if "ground_truth" in entry
                    else entry.get("expected_answer", entry.get("reference_answer")),
                    "source_titles": list(entry.get("source_titles") or []),
                    "evidences": list(entry.get("evidences") or []),
                }
            )
    normalized.sort(key=lambda item: item["id"])
    return normalized


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
    Path(tmp.name).replace(path)


def _compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok_items = [r for r in results if r.get("status") == "ok"]
    n_ok = len(ok_items)
    if n_ok == 0:
        return {
            "total_questions": len(results),
            "succeeded": 0,
            "failed": len(results),
            "avg_latency_seconds": 0.0,
            "total_tokens": 0,
            "avg_tokens_per_question": 0.0,
            "total_cost_usd": 0.0,
        }
    total_tokens = sum(int((r.get("token_usage") or {}).get("total_tokens", 0)) for r in ok_items)
    total_latency = sum(float(r.get("latency_seconds") or 0.0) for r in ok_items)
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in ok_items)
    return {
        "total_questions": len(results),
        "succeeded": n_ok,
        "failed": len(results) - n_ok,
        "avg_latency_seconds": round(total_latency / n_ok, 4),
        "total_tokens": total_tokens,
        "avg_tokens_per_question": round(total_tokens / n_ok, 2),
        "total_cost_usd": round(total_cost, 6),
    }


def _load_resume_cache(out_path: Path, expected_mode: str) -> Dict[tuple[str, str], Dict[str, Any]]:
    if not out_path.exists():
        return {}
    try:
        raw = json.loads(out_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    cfg = (raw.get("run_info") or {}).get("config") or {}
    if cfg.get("query_mode") != expected_mode:
        return {}
    cache: Dict[tuple[str, str], Dict[str, Any]] = {}
    for row in raw.get("results", []):
        if (
            isinstance(row, dict)
            and row.get("status") == "ok"
            and str(row.get("answer") or "").strip()
            and row.get("id")
            and row.get("question")
        ):
            cache[(str(row["id"]), str(row["question"]))] = row
    return cache


def run_batch(
    questions_path: str | Path,
    output_path: str | Path,
    config: Optional[GraphRAGConfig] = None,
    query_mode: Optional[str] = None,
    limit: Optional[int] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Chạy batch câu hỏi qua GraphRAGPipeline và xuất chuẩn báo cáo evaluation/evaluate.py."""
    cfg = config or GraphRAGConfig()
    cfg.validate()
    active_mode = query_mode or cfg.query_mode
    questions = load_benchmark_questions(questions_path)
    if limit is not None and limit > 0:
        questions = questions[:limit]

    pipeline = GraphRAGPipeline(config=cfg)
    index_meta = pipeline.load_index_meta()
    indexing_cost = index_meta.get("indexing_cost")
    corpus_tokens = indexing_cost.get("corpus_tokens") if isinstance(indexing_cost, dict) else None

    out_path = Path(output_path)
    resumed = _load_resume_cache(out_path, active_mode) if resume else {}
    if resumed:
        print(f"[Resume] Da giu lai {len(resumed)} cau da hoan thanh truoc do.")

    def _build_report(rows: List[Dict[str, Any]], completed: bool) -> Dict[str, Any]:
        return {
            "run_info": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "questions_source": str(Path(questions_path)),
                "completed": completed,
                "resumed_count": len(resumed),
                "prompt_version": cfg.prompt_version,
                "model_id": cfg.model_name,
                "chunk_size": cfg.chunk_token_size,
                "corpus_tokens": corpus_tokens,
                "config": {**cfg.to_public_dict(), "query_mode": active_mode},
            },
            "indexing_cost": indexing_cost,
            "summary": _compute_summary(rows),
            "results": rows,
        }

    results: List[Dict[str, Any]] = []
    total_q = len(questions)
    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        q_text = item["question"]
        if (qid, q_text) in resumed:
            results.append(resumed[(qid, q_text)])
            continue

        try:
            res = pipeline.query(q_text, mode=active_mode)
            if not str(res.get("answer") or "").strip():
                raise RuntimeError("LLM tra ve cau tra loi rong.")
            row = {
                "id": qid,
                "category": item["category"],
                "question": q_text,
                "ground_truth": item["ground_truth"],
                "answer": res["answer"],
                "contexts": [c["text"] for c in res["contexts"] if c.get("text")],
                "retrieved_chunks": res["retrieved_chunks"],
                "entities": res["entities"],
                "relations": res["relations"],
                "subgraph": res["subgraph"],
                "query_mode": active_mode,
                "model_name": cfg.model_name,
                "latency_seconds": res["latency_seconds"],
                "timing_breakdown": res["timing_breakdown"],
                "token_usage": res["token_usage"],
                "cost_usd": res["cost_usd"],
                "status": "ok",
                "error": None,
            }
            results.append(row)
            print(
                f"[{idx}/{total_q}] {qid} (ok) | {res['latency_seconds']}s | {res['token_usage']['total_tokens']} tok"
            )
        except Exception as exc:
            results.append(
                {
                    "id": qid,
                    "category": item["category"],
                    "question": q_text,
                    "ground_truth": item["ground_truth"],
                    "answer": "",
                    "contexts": [],
                    "retrieved_chunks": [],
                    "entities": [],
                    "relations": [],
                    "subgraph": {"nodes": [], "edges": []},
                    "query_mode": active_mode,
                    "model_name": cfg.model_name,
                    "latency_seconds": 0.0,
                    "timing_breakdown": {"graph_retrieval_seconds": 0.0, "llm_seconds": 0.0},
                    "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "cost_usd": 0.0,
                    "status": "error",
                    "error": str(exc),
                }
            )
            print(f"[{idx}/{total_q}] {qid} (error): {str(exc)[:180]}")

        _write_json_atomic(out_path, _build_report(results, completed=False))

    final_report = _build_report(results, completed=True)
    _write_json_atomic(out_path, final_report)
    return final_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy batch câu hỏi qua GraphRAG (LightRAG).")
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="File questions_*.json hoặc thư mục data/ chứa toàn bộ 80 câu hỏi.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "graph_rag" / "lightrag_results.json",
        help="File JSON đầu ra tương thích evaluation/evaluate.py.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=PROJECT_ROOT / "graph_rag" / "index_store",
        help="Thư mục chứa LightRAG index.",
    )
    parser.add_argument("--query-mode", choices=["hybrid", "local", "global", "mix"], default="hybrid")
    parser.add_argument("--llm-mode", choices=["api", "ollama", "mock"], default=None)
    parser.add_argument("--embed-mode", choices=["openai", "ollama", "hf", "mock"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GraphRAGConfig()
    cfg.index_dir = args.index_dir
    cfg.query_mode = args.query_mode
    if args.llm_mode is not None:
        cfg.llm_mode = args.llm_mode
    if args.embed_mode is not None:
        cfg.embed_mode = args.embed_mode
        if args.embed_mode == "mock":
            cfg.embed_dim = 384
    cfg.validate()

    report = run_batch(
        questions_path=args.questions,
        output_path=args.output,
        config=cfg,
        query_mode=args.query_mode,
        limit=args.limit,
        resume=args.resume,
    )
    print("Da luu ket qua batch GraphRAG ->", args.output)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
