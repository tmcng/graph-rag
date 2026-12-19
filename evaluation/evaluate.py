"""Script đánh giá và so sánh các pipeline RAG / GraphRAG theo GraphRAG-Bench."""

from __future__ import annotations

import argparse
import json
from tempfile import NamedTemporaryFile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    from .graph_metrics import compute_graph_metrics
    from .metrics import (
        JudgeClient,
        JudgeConfig,
        compute_evidence_recall_lexical,
        compute_rouge_l,
        compute_source_hit,
    )
except ImportError:
    from graph_metrics import compute_graph_metrics
    from metrics import (
        JudgeClient,
        JudgeConfig,
        compute_evidence_recall_lexical,
        compute_rouge_l,
        compute_source_hit,
    )

NUMERIC_METRICS = (
    "accuracy",
    "faithfulness",
    "evidence_coverage",
    "rouge_l",
    "evidence_recall",
    "evidence_recall_lexical",
    "context_relevance",
    "source_hit",
    "latency_seconds",
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
)


def load_benchmark_questions(questions_path: str | Path) -> list[dict[str, Any]]:
    """Đọc bộ câu hỏi benchmark từ 1 file JSON hoặc gộp toàn bộ `questions_*.json` trong thư mục."""
    path = Path(questions_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file/thư mục câu hỏi: {path}")

    files = sorted(path.glob("questions_*.json")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"Không tìm thấy file questions_*.json nào trong thư mục: {path}")

    normalized: list[dict[str, Any]] = []
    for file_item in files:
        raw = json.loads(file_item.read_text(encoding="utf-8-sig"))
        items = raw.get("questions") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise ValueError(f"Định dạng file câu hỏi không hợp lệ: {file_item}")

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
    if path.is_dir():
        normalized.sort(key=lambda item: item["id"])
    return normalized


def _normalize_contexts(entry: dict[str, Any]) -> list[str]:
    """Chuẩn hóa trường contexts từ nhiều định dạng output khác nhau (RAG & LightRAG)."""
    raw_ctx = (
        entry.get("contexts")
        or entry.get("retrieved_contexts")
        or entry.get("context")
        or entry.get("retrieved_chunks")
        or []
    )
    if isinstance(raw_ctx, str):
        return [raw_ctx.strip()] if raw_ctx.strip() else []
    if isinstance(raw_ctx, list):
        out: list[str] = []
        for item in raw_ctx:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                txt = str(item.get("text") or item.get("content") or "").strip()
                if txt:
                    out.append(txt)
        return out
    return []


def _extract_token_usage(entry: dict[str, Any]) -> dict[str, Optional[int]]:
    usage = entry.get("token_usage") or entry.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}

    def _to_int(val: Any) -> Optional[int]:
        if val is None:
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    prompt_t = _to_int(usage.get("prompt_tokens", usage.get("input_tokens")))
    comp_t = _to_int(usage.get("completion_tokens", usage.get("output_tokens")))
    total_t = _to_int(usage.get("total_tokens"))
    if total_t is None and prompt_t is not None and comp_t is not None:
        total_t = prompt_t + comp_t
    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": comp_t,
        "total_tokens": total_t,
    }


def load_system_results(results_path: str | Path) -> dict[str, Any]:
    """Đọc file kết quả chạy của một hệ thống (hỗ trợ batch_results.json của rag_baseline và GraphRAG)."""
    path = Path(results_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file kết quả hệ thống: {path}")

    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        items = raw
        meta: dict[str, Any] = {}
    elif isinstance(raw, dict):
        items = raw.get("results") or raw.get("items") or raw.get("data") or []
        meta = {
            "run_info": raw.get("run_info"),
            "indexing_cost": raw.get("indexing_cost") or (raw.get("run_info") or {}).get("index_meta"),
            "summary": raw.get("summary"),
        }
    else:
        raise ValueError(f"Định dạng file kết quả không hợp lệ: {path}")

    by_id: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(items, start=1):
        if not isinstance(entry, dict):
            continue
        qid = str(entry.get("id") or f"Q{idx:03d}")
        answer = str(
            entry.get("answer")
            or entry.get("response")
            or entry.get("prediction")
            or ""
        ).strip()
        contexts = _normalize_contexts(entry)
        retrieved_chunks = list(entry.get("retrieved_chunks") or [])
        tokens = _extract_token_usage(entry)

        raw_latency = entry.get("latency_seconds")
        try:
            latency = float(raw_latency) if raw_latency is not None else None
        except (TypeError, ValueError):
            latency = None

        by_id[qid] = {
            "id": qid,
            "status": str(entry.get("status") or "ok"),
            "answer": answer,
            "contexts": contexts,
            "retrieved_chunks": retrieved_chunks,
            "model_name": entry.get("model_name"),
            "timing_breakdown": entry.get("timing_breakdown") or {},
            "subgraph": entry.get("subgraph") or entry.get("relations"),
            "cost_usd": entry.get("cost_usd"),
            "context_precision": entry.get("context_precision"),
            "latency_seconds": latency,
            **tokens,
        }

    return {"meta": meta, "by_id": by_id, "source_path": str(path)}


def _mean_ignore_none(values: list[Optional[float | int]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def _sum_ignore_none(values: list[Optional[float | int]]) -> Optional[int]:
    valid = [int(v) for v in values if v is not None]
    if not valid:
        return None
    return sum(valid)


def aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tổng hợp giá trị trung bình của các metric cho một nhóm câu hỏi."""
    agg: dict[str, Any] = {"count": len(records)}
    for metric in NUMERIC_METRICS:
        agg[metric] = _mean_ignore_none([r.get(metric) for r in records])
    agg["sum_total_tokens"] = _sum_ignore_none([r.get("total_tokens") for r in records])
    agg["sum_latency_seconds"] = (
        round(sum(float(r["latency_seconds"]) for r in records if r.get("latency_seconds") is not None), 4)
        if any(r.get("latency_seconds") is not None for r in records)
        else None
    )
    return agg


def _load_existing_cache(output_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Đọc các câu đã chấm trước đó để hỗ trợ --resume."""
    if not output_path.exists():
        return {}
    try:
        data = json.loads(output_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}

    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for row in data.get("per_question", []):
        sys_name = row.get("system")
        qid = row.get("id")
        if sys_name and qid:
            cache[(str(sys_name), str(qid))] = row
    return cache


def _save_report(output_path: Path, report: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, delete=False, mode="w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    Path(f.name).replace(output_path)


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_num(val: Optional[float | int], decimals: int = 2) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return f"{val:,}"
    return f"{val:,.{decimals}f}"


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Tạo bảng Markdown đối chiếu kết quả giữa các hệ thống."""
    lines: list[str] = [
        "# Báo cáo đánh giá RAG vs. GraphRAG",
        "",
        f"- **Thời điểm**: {report['eval_info']['timestamp_utc']}",
        f"- **Bộ câu hỏi**: `{report['eval_info']['questions_file']}` ({report['eval_info']['evaluated_questions']} câu)",
        f"- **Chế độ chấm**: {'LLM-as-a-Judge + Lexical' if report['eval_info']['use_llm_judge'] else 'Chỉ Lexical (ROUGE-L & Evidence Recall từ vựng)'}",
        "",
    ]
    if report["eval_info"].get("use_llm_judge"):
        lines.append(f"- Model chấm điểm là `{report['eval_info']['judge_model']}`.")
        if report["eval_info"].get("strict_accuracy"):
            lines.append("- Với câu có đáp án chuẩn, từ chối hoàn toàn nhận 0 điểm Accuracy và Evidence Coverage.")
        sizes = Counter(r.get("judge_batch_size") or 1 for r in report["per_question"])
        details = ", ".join(f"{count} lượt đánh giá theo nhóm {size} câu" for size, count in sorted(sizes.items()))
        lines.append(f"- Cách gửi yêu cầu gồm {details}.")
        if len(sizes) > 1:
            lines.append("Cách nhóm câu và lời nhắc chấm khác nhau có thể ảnh hưởng đến điểm số.")
    models = report["eval_info"].get("answer_models", {})
    for name, counts in models.items():
        if counts:
            details = ", ".join(f"{model} ({count} câu)" for model, count in counts.items())
            lines.append(f"- Model trả lời của `{name}` gồm {details}.")
    if len({model for counts in models.values() for model in counts}) > 1:
        lines.append("Các model trả lời khác nhau nên chưa thể tách riêng ảnh hưởng của phương pháp truy xuất.")
    lines += [
        "",
        "## 1. Tổng quan các hệ thống",
        "",
        "| Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Source Hit | Latency TB (s) | Token TB/câu | Tổng Token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sys_name, stats in report.get("overall_comparison", {}).items():
        lines.append(
            f"| `{sys_name}` | {stats['count']} | "
            f"{_fmt_pct(stats.get('accuracy'))} | "
            f"{_fmt_pct(stats.get('faithfulness'))} | "
            f"{_fmt_pct(stats.get('evidence_coverage'))} | "
            f"{_fmt_pct(stats.get('rouge_l'))} | "
            f"{_fmt_pct(stats.get('evidence_recall'))} | "
            f"{_fmt_pct(stats.get('context_relevance'))} | "
            f"{_fmt_pct(stats.get('source_hit'))} | "
            f"{_fmt_num(stats.get('latency_seconds'), 2)} | "
            f"{_fmt_num(stats.get('total_tokens'), 1)} | "
            f"{_fmt_num(stats.get('sum_total_tokens'))} |"
        )

    if report["eval_info"].get("context_judge_model"):
        lines.extend([
            "", "### Đánh giá từng đoạn và chi phí truy vấn", "",
            "| Hệ thống | Đoạn hữu ích / tổng | Context Precision | Noise Ratio | P50 (s) | P95 (s) | USD ước tính / câu |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, stats in report["overall_comparison"].items():
            lines.append(
                f"| {name} | {stats['useful_contexts']} / {stats['contexts_count']} | "
                f"{_fmt_pct(stats.get('context_precision'))} | {_fmt_pct(stats.get('noise_ratio'))} | "
                f"{_fmt_num(stats.get('p50'), 3)} | {_fmt_num(stats.get('p95'), 3)} | "
                f"{_fmt_num(stats.get('cost_usd'), 6)} |"
            )
        lines.extend([
            "", f"Model `{report['eval_info']['context_judge_model']}` chấm từng đoạn. "
            "Context Precision là trung bình tỷ lệ đoạn hữu ích theo câu. Noise Ratio là phần còn lại.",
            "", "USD là ước tính theo đơn giá trong dự án. Chi phí chưa bao gồm chấm điểm và phần cứng.",
        ])

    lines.extend(["", "## 2. Kết quả theo từng loại câu hỏi", ""])
    lines.append(
        "| Loại câu hỏi | Hệ thống | Số câu | Accuracy | Faithfulness | Evidence Cov. | ROUGE-L | Evidence Recall | Context Rel. | Token TB/câu |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    by_category = report.get("by_category", {})
    for cat, sys_map in by_category.items():
        for sys_name, stats in sys_map.items():
            lines.append(
                f"| `{cat}` | `{sys_name}` | {stats['count']} | "
                f"{_fmt_pct(stats.get('accuracy'))} | "
                f"{_fmt_pct(stats.get('faithfulness'))} | "
                f"{_fmt_pct(stats.get('evidence_coverage'))} | "
                f"{_fmt_pct(stats.get('rouge_l'))} | "
                f"{_fmt_pct(stats.get('evidence_recall'))} | "
                f"{_fmt_pct(stats.get('context_relevance'))} | "
                f"{_fmt_num(stats.get('total_tokens'), 1)} |"
            )

    graph_metrics = report.get("graph_metrics", {})
    if graph_metrics:
        lines.extend(["", "## 3. Chỉ số cấu trúc đồ thị tri thức", ""])
        lines.append(
            "| Đồ thị | Số đỉnh | Số cạnh | Bậc TB | Hệ số phân cụm TB | Số cụm | Thuật toán cụm | Modularity |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
        for g_name, gm in graph_metrics.items():
            lines.append(
                f"| `{g_name}` | {_fmt_num(gm.get('num_nodes'))} | "
                f"{_fmt_num(gm.get('num_edges'))} | "
                f"{_fmt_num(gm.get('avg_degree'), 2)} | "
                f"{_fmt_num(gm.get('avg_clustering'), 4)} | "
                f"{_fmt_num(gm.get('num_communities'))} | "
                f"{gm.get('community_algorithm', '—')} | "
                f"{_fmt_num(gm.get('modularity'), 4)} |"
            )

    lines.append("")
    return "\n".join(lines)


def evaluate_systems(
    questions_path: str | Path,
    system_paths: dict[str, str | Path],
    output_path: str | Path,
    markdown_out: Optional[str | Path] = None,
    graph_paths: Optional[dict[str, str | Path]] = None,
    use_llm: bool = True,
    judge_model: Optional[str] = None,
    judge_delay: float = 0.2,
    resume: bool = False,
    limit: Optional[int] = None,
    judge_batch_size: int = 4,
    strict_accuracy: bool = False,
) -> dict[str, Any]:
    """Chấm điểm toàn bộ các hệ thống trên cùng bộ câu hỏi và xuất JSON + Markdown."""
    if judge_batch_size < 2:
        raise ValueError("Mỗi nhóm chấm cần ít nhất 2 câu.")
    questions = load_benchmark_questions(questions_path)
    if limit is not None:
        questions = questions[: max(0, limit)]

    loaded_systems = {
        name: load_system_results(path) for name, path in system_paths.items()
    }

    versions = {}
    for name, system in loaded_systems.items():
        run = system["meta"].get("run_info") or {}
        config = run.get("config") or {}
        versions[name] = {
            "prompt_version": run.get("prompt_version", config.get("prompt_version")),
            "model_id": run.get("model_id") or config.get("model_id") or config.get("model_name"),
            "chunk_size": run.get("chunk_size", config.get("chunk_size")),
            "corpus_tokens": run.get("corpus_tokens"),
        }
    out_file = Path(output_path)
    checkpoint = out_file.with_name(out_file.name + ".checkpoint")
    cache = _load_existing_cache(checkpoint if use_llm and checkpoint.exists() else out_file) if resume else {}
    judge = (
        JudgeClient(JudgeConfig.from_env(model_override=judge_model, delay_seconds=judge_delay))
        if use_llm
        else None
    )

    if judge:
        judge.config.strict_accuracy = strict_accuracy
    per_question_rows: list[dict[str, Any]] = []
    system_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cat_records: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    # Graph metrics are constant across all checkpoints in this run.
    g_metrics = {name: compute_graph_metrics(path) for name, path in (graph_paths or {}).items()}

    def _build_report_snapshot() -> dict[str, Any]:
        overall = {
            sys_name: aggregate_records(system_records[sys_name])
            for sys_name in system_paths
        }
        # Gắn thêm chi phí indexing nếu hệ thống có khai báo
        for sys_name in system_paths:
            idx_cost = loaded_systems[sys_name]["meta"].get("indexing_cost")
            if idx_cost is not None:
                overall[sys_name]["indexing_cost"] = idx_cost

        by_cat = {
            cat: {
                sys_name: aggregate_records(cat_records[cat][sys_name])
                for sys_name in system_paths
                if cat_records[cat][sys_name]
            }
            for cat in cat_records
        }

        return {
            "eval_info": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "questions_file": str(questions_path),
                "evaluated_questions": len(questions),
                "systems": {k: str(v) for k, v in system_paths.items()},
                "versions": versions,
                "answer_models": {
                    name: dict(Counter(r["model_name"] for r in records if r.get("model_name")))
                    for name, records in system_records.items()
                },
                "use_llm_judge": use_llm,
                "strict_accuracy": strict_accuracy,
                "judge_model": judge.config.model_name if judge else None,
            },
            "overall_comparison": overall,
            "by_category": by_cat,
            "graph_metrics": g_metrics,
            "per_question": per_question_rows,
        }

    for sys_name, sys_bundle in loaded_systems.items():
        by_id = sys_bundle["by_id"]

        def can_resume(q: dict[str, Any]) -> bool:
            qid = q["id"]
            cached_row = cache.get((sys_name, qid))
            return (cached_row is not None
                    and cached_row.get("strict_accuracy", False) == strict_accuracy
                    and cached_row.get("version") == versions[sys_name]
                    and cached_row.get("question") == q["question"]
                    and cached_row.get("answer") == by_id[qid]["answer"]
                    and cached_row.get("contexts") == by_id[qid]["contexts"]
                    and cached_row.get("ground_truth") == q["ground_truth"]
                    and cached_row.get("category") == q["category"]
                    and cached_row.get("evidences") == q["evidences"]
                    and cached_row.get("source_titles") == q["source_titles"]
                    and cached_row.get("judge_model") == (judge.config.model_name if judge else None)
                    and cached_row.get("judged_by_llm") == use_llm)

        pending = [q for q in questions if q["id"] in by_id
                   and by_id[q["id"]]["status"] in ("ok", "success") and not can_resume(q)]
        batch_scores = {}
        cursor = 0
        if judge and len(pending) == 1:
            raise ValueError(f"{sys_name} chỉ còn một câu. Không gửi yêu cầu đơn lẻ.")

        for q_idx, q in enumerate(questions, start=1):
            qid = q["id"]
            if qid not in by_id or by_id[qid]["status"] not in ("ok", "success"):
                continue

            if can_resume(q):
                row = cache[(sys_name, qid)]
                print(f"[{sys_name}] ({q_idx}/{len(questions)}) {qid} -> dùng lại checkpoint")
            else:
                res = by_id[qid]
                answer = res["answer"]
                contexts = res["contexts"]
                evidences = q["evidences"]
                category = q["category"]

                rouge_l = compute_rouge_l(answer, q["ground_truth"])
                ev_recall_lex = compute_evidence_recall_lexical(contexts, evidences)
                source_hit = compute_source_hit(
                    q["source_titles"],
                    res["retrieved_chunks"],
                    contexts,
                )

                gen_scores: dict[str, Any] = {
                    "accuracy": None,
                    "faithfulness": None,
                    "evidence_coverage": None,
                    "gen_reason": "",
                }
                ret_scores: dict[str, Any] = {
                    "context_relevance": None,
                    "evidence_recall_llm": None,
                    "ret_reason": "",
                }

                if judge is not None:
                    if not batch_scores:
                        end = min(cursor + judge_batch_size, len(pending))
                        if len(pending) - end == 1:
                            end += 1
                        items = [
                            {**{k: question[k] for k in ("question", "id", "category", "ground_truth", "evidences")},
                             "answer": by_id[question["id"]]["answer"],
                             "contexts": by_id[question["id"]]["contexts"][:12]}
                            for question in pending[cursor:end]
                        ]
                        print(f"[{sys_name}] Chấm nhóm {items[0]['id']}–{items[-1]['id']} ({len(items)} câu)")
                        batch_scores = judge.judge_batch(items)
                        cursor = end
                    scores = batch_scores.pop(qid)
                    gen_scores = {k: scores[k] for k in gen_scores}
                    ret_scores = {k: scores[k] for k in ret_scores}

                evidence_recall = (
                    ret_scores["evidence_recall_llm"]
                    if ret_scores["evidence_recall_llm"] is not None
                    else ev_recall_lex
                )

                row = {
                    "system": sys_name,
                    "id": qid,
                    "category": category,
                    "question": q["question"],
                    "ground_truth": q["ground_truth"],
                    "answer": answer,
                    "num_contexts": len(contexts),
                    "accuracy": gen_scores["accuracy"],
                    "faithfulness": gen_scores["faithfulness"],
                    "evidence_coverage": gen_scores["evidence_coverage"],
                    "rouge_l": rouge_l,
                    "evidence_recall": evidence_recall,
                    "evidence_recall_lexical": ev_recall_lex,
                    "evidence_recall_llm": ret_scores["evidence_recall_llm"],
                    "context_relevance": ret_scores["context_relevance"],
                    "source_hit": source_hit,
                    "latency_seconds": res["latency_seconds"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["total_tokens"],
                    "gen_reason": gen_scores["gen_reason"],
                    "ret_reason": ret_scores["ret_reason"],
                    "judged_by_llm": use_llm,
                    "strict_accuracy": strict_accuracy,
                    "refusal_only": scores.get("refusal_only") if judge and strict_accuracy else None,
                    "judge_batch_size": len(items) if judge else None,
                }
                print(
                    f"[{sys_name}] ({q_idx}/{len(questions)}) {qid} [{category}] "
                    f"ROUGE-L={row['rouge_l']} Acc={row['accuracy']} Recall={row['evidence_recall']}"
                )

            # Carry batch observations through both new evaluations and resumed reports.
            source = by_id[qid]
            row = dict(row, version=versions[sys_name], evidences=q["evidences"],
                       source_titles=q["source_titles"], judge_model=judge.config.model_name if judge else None)
            for field in ("model_name", "contexts", "timing_breakdown", "subgraph", "cost_usd", "context_precision",
                          "status", "latency_seconds", "prompt_tokens", "completion_tokens", "total_tokens"):
                row[field] = source[field]
            per_question_rows.append(row)
            system_records[sys_name].append(row)
            cat_records[q["category"]][sys_name].append(row)

            # Giữ nguyên checkpoint cũ đến khi chấm xong cả nhóm mới.
            if use_llm and not batch_scores and not can_resume(q):
                _save_report(checkpoint, _build_report_snapshot())

    final_report = _build_report_snapshot()
    if out_file.name == "eval_report.json" and out_file.exists():
        stamp = datetime.fromtimestamp(out_file.stat().st_mtime, timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        previous = out_file.with_name(f"eval_report_{stamp}.json")
        if not previous.exists():
            _save_report(previous, json.loads(out_file.read_text(encoding="utf-8-sig")))
    _save_report(out_file, final_report)
    if use_llm and checkpoint.exists():
        checkpoint.unlink()

    if markdown_out is not None:
        md_path = Path(markdown_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_summary(final_report), encoding="utf-8")

    return final_report


def _parse_labeled_paths(entries: list[str], default_prefix: str) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for idx, raw in enumerate(entries, start=1):
        if "=" in raw:
            name, path_str = raw.split("=", 1)
            key = name.strip() or f"{default_prefix}_{idx}"
            parsed[key] = Path(path_str.strip())
        else:
            p = Path(raw.strip())
            parsed[p.stem or f"{default_prefix}_{idx}"] = p
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đánh giá kết quả RAG thường và GraphRAG trên bộ benchmark tiếng Việt."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/questions_nha_nguyen.json"),
        help="File JSON hoặc thư mục chứa các file questions_*.json.",
    )
    parser.add_argument(
        "--system",
        action="append",
        required=True,
        help="File kết quả của một hệ thống dạng ten=duong_dan.json (có thể truyền nhiều lần).",
    )
    parser.add_argument(
        "--graph",
        action="append",
        default=[],
        help="File đồ thị (.graphml/.gml/.json) dạng ten=duong_dan (tùy chọn).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/evaluation/eval_report.json"),
        help="Đường dẫn file báo cáo JSON (mặc định: artifacts/evaluation/eval_report.json).",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=Path("artifacts/evaluation/eval_summary.md"),
        help="Đường dẫn file bảng tổng hợp Markdown (mặc định: artifacts/evaluation/eval_summary.md).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Chỉ chấm các metric không cần gọi LLM (ROUGE-L, Evidence Recall từ vựng, Source Hit, Token, Latency).",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Ghi đè tên model LLM dùng làm Judge (mặc định lấy JUDGE_MODEL_NAME hoặc MODEL_NAME trong .env).",
    )
    parser.add_argument("--judge-batch-size", type=int, default=4, help="Số câu mỗi yêu cầu Judge (mặc định 4).")
    parser.add_argument(
        "--judge-delay",
        type=float,
        default=0.2,
        help="Thời gian nghỉ giữa các lần gọi LLM Judge (giây).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Tiếp tục từ file --output cũ nếu đã chấm dở trước đó.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Chỉ chấm N câu đầu (tiện test nhanh).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    systems = _parse_labeled_paths(args.system, "system")
    graphs = _parse_labeled_paths(args.graph, "graph") if args.graph else None

    report = evaluate_systems(
        questions_path=args.questions,
        system_paths=systems,
        output_path=args.output,
        markdown_out=args.markdown_out,
        graph_paths=graphs,
        use_llm=not args.no_llm,
        judge_model=args.judge_model,
        judge_delay=args.judge_delay,
        judge_batch_size=args.judge_batch_size,
        resume=args.resume,
        limit=args.limit,
    )
    print(f"\nĐã xuất báo cáo JSON: {args.output}")
    print(f"Đã xuất bảng Markdown: {args.markdown_out}")
    print("Tổng hợp:", json.dumps(report["overall_comparison"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
