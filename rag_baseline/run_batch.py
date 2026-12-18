"""Chạy hàng loạt câu hỏi từ file JSON qua BaselineRAG và xuất file kết quả chấm điểm."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    from .config import BASE_DIR, RAGConfig
    from .rag_pipeline import (
        BaselineRAG,
        INDEX_FILENAME,
        get_index_incompatibility_reasons,
        is_same_data_dir,
        read_index_meta,
    )
except ImportError:
    from config import BASE_DIR, RAGConfig
    from rag_pipeline import (
        BaselineRAG,
        INDEX_FILENAME,
        get_index_incompatibility_reasons,
        is_same_data_dir,
        read_index_meta,
    )

logger = logging.getLogger(__name__)


def load_questions(questions_path: str | Path) -> list[dict[str, Any]]:
    """Đọc danh sách câu hỏi từ 1 file JSON hoặc gộp toàn bộ `questions_*.json` trong thư mục."""
    path = Path(questions_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file/thư mục câu hỏi JSON: {path}")

    files = sorted(path.glob("questions_*.json")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"Không tìm thấy file questions_*.json nào trong thư mục: {path}")

    normalized: list[dict[str, Any]] = []
    for file_item in files:
        raw = json.loads(file_item.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict):
            items = raw.get("questions") or raw.get("data") or raw.get("items")
            if not isinstance(items, list):
                raise ValueError(
                    f"File JSON dạng object phải chứa danh sách trong key 'questions': {file_item}"
                )
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError(f"Định dạng file câu hỏi JSON không hợp lệ: {file_item}")

        for entry in items:
            idx = len(normalized) + 1
            if isinstance(entry, str):
                q_text = entry.strip()
                if not q_text:
                    continue
                normalized.append(
                    {
                        "id": f"Q{idx:03d}",
                        "question": q_text,
                        "ground_truth": None,
                        "category": None,
                    }
                )
            elif isinstance(entry, dict):
                q_text = str(entry.get("question") or entry.get("query") or "").strip()
                if not q_text:
                    continue
                gt = (
                    entry.get("ground_truth")
                    if "ground_truth" in entry
                    else entry.get("expected_answer", entry.get("reference_answer"))
                )
                normalized.append(
                    {
                        "id": str(entry.get("id", f"Q{idx:03d}")),
                        "question": q_text,
                        "ground_truth": gt,
                        "category": entry.get("category") or entry.get("type"),
                    }
                )
    if not normalized:
        raise ValueError(f"Không có câu hỏi hợp lệ nào trong: {path}")
    if path.is_dir():
        normalized.sort(key=lambda item: item["id"])
    return normalized


def compute_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Tổng hợp thống kê độ trễ và lượng token trên toàn bộ batch."""
    total = len(results)
    succeeded_items = [r for r in results if r.get("status") == "ok"]
    failed_count = total - len(succeeded_items)
    empty_answers = sum(1 for r in succeeded_items if not str(r.get("answer", "")).strip())

    if not succeeded_items:
        return {
            "total_questions": total,
            "succeeded": 0,
            "failed": failed_count,
            "empty_answers": 0,
            "latency_seconds": {"avg": 0.0, "min": 0.0, "max": 0.0, "total": 0.0},
            "timing_breakdown_avg": {
                "retrieval_seconds": 0.0,
                "rerank_seconds": 0.0,
                "llm_seconds": 0.0,
            },
            "token_usage": {
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "avg_prompt_tokens": 0.0,
                "avg_completion_tokens": 0.0,
                "avg_total_tokens": 0.0,
            },
        }

    latencies = [float(r["latency_seconds"]) for r in succeeded_items]
    ret_times = [float(r["timing_breakdown"]["retrieval_seconds"]) for r in succeeded_items]
    rerank_times = [float(r["timing_breakdown"]["rerank_seconds"]) for r in succeeded_items]
    llm_times = [float(r["timing_breakdown"]["llm_seconds"]) for r in succeeded_items]

    p_tokens = [int(r["token_usage"]["prompt_tokens"]) for r in succeeded_items]
    c_tokens = [int(r["token_usage"]["completion_tokens"]) for r in succeeded_items]
    t_tokens = [int(r["token_usage"]["total_tokens"]) for r in succeeded_items]
    n_ok = len(succeeded_items)

    return {
        "total_questions": total,
        "succeeded": n_ok,
        "failed": failed_count,
        "empty_answers": empty_answers,
        "latency_seconds": {
            "avg": round(sum(latencies) / n_ok, 4),
            "min": round(min(latencies), 4),
            "max": round(max(latencies), 4),
            "total": round(sum(latencies), 4),
        },
        "timing_breakdown_avg": {
            "retrieval_seconds": round(sum(ret_times) / n_ok, 4),
            "rerank_seconds": round(sum(rerank_times) / n_ok, 4),
            "llm_seconds": round(sum(llm_times) / n_ok, 4),
        },
        "token_usage": {
            "total_prompt_tokens": sum(p_tokens),
            "total_completion_tokens": sum(c_tokens),
            "total_tokens": sum(t_tokens),
            "avg_prompt_tokens": round(sum(p_tokens) / n_ok, 2),
            "avg_completion_tokens": round(sum(c_tokens) / n_ok, 2),
            "avg_total_tokens": round(sum(t_tokens) / n_ok, 2),
        },
    }


def _write_report_atomic(
    out_path: Path,
    report: dict[str, Any],
    max_retries: int = 5,
    ignore_lock_error: bool = False,
) -> None:
    """Ghi file JSON an toàn theo kiểu atomic, có retry tránh lỗi file lock tạm thời trên Windows."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, out_path)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(0.05 * attempt)

    # Dọn file tạm nếu replace thất bại hoàn toàn
    try:
        if tmp_path.exists():
            tmp_path.unlink()
    except OSError:
        pass

    # Fallback ghi trực tiếp khi file chỉ bị khóa rename trên Windows
    try:
        out_path.write_text(payload, encoding="utf-8")
        return
    except PermissionError as exc:
        last_exc = exc

    if ignore_lock_error:
        logger.warning(
            "Bỏ qua lần lưu checkpoint tạm tại '%s' do file đang bị tiến trình khác khóa (%s).",
            out_path,
            last_exc,
        )
        return
    if last_exc is not None:
        raise last_exc


def _check_resume_compatibility(
    prev_report: dict[str, Any],
    expected_signature: dict[str, Any],
) -> list[str]:
    """Kiểm tra file checkpoint cũ có cùng cấu hình thực nghiệm hay không trước khi --resume."""
    run_info = prev_report.get("run_info")
    if not isinstance(run_info, dict):
        return []

    mismatches: list[str] = []
    prev_cfg = run_info.get("config") if isinstance(run_info.get("config"), dict) else {}
    prev_index_meta = run_info.get("index_meta") if isinstance(run_info.get("index_meta"), dict) else {}

    prev_rerank = run_info.get("use_rerank", prev_cfg.get("use_rerank"))
    if prev_rerank is not None and bool(prev_rerank) != bool(expected_signature["use_rerank"]):
        mismatches.append(f"use_rerank (cũ={prev_rerank} != mới={expected_signature['use_rerank']})")

    prev_model = prev_cfg.get("model_name")
    if prev_model and prev_model != expected_signature["model_name"]:
        mismatches.append(f"model_name (cũ='{prev_model}' != mới='{expected_signature['model_name']}')")

    prev_top_n = prev_cfg.get("top_n")
    if prev_top_n is not None and int(prev_top_n) != int(expected_signature["top_n"]):
        mismatches.append(f"top_n (cũ={prev_top_n} != mới={expected_signature['top_n']})")

    if expected_signature["use_rerank"]:
        prev_top_k = prev_cfg.get("top_k")
        if prev_top_k is not None and int(prev_top_k) != int(expected_signature["top_k"]):
            mismatches.append(f"top_k (cũ={prev_top_k} != mới={expected_signature['top_k']})")

    target_data_dir = expected_signature["data_dir"]
    if prev_index_meta and not is_same_data_dir(prev_index_meta, target_data_dir):
        mismatches.append(
            f"data_dir (cũ='{prev_index_meta.get('data_dir')}' != mới='{Path(target_data_dir).resolve()}')"
        )
    elif prev_cfg.get("data_dir"):
        try:
            if Path(prev_cfg["data_dir"]).resolve() != Path(target_data_dir).resolve():
                mismatches.append(
                    f"data_dir (cũ='{prev_cfg['data_dir']}' != mới='{Path(target_data_dir).resolve()}')"
                )
        except Exception:
            pass

    return mismatches


def _load_existing_ok_results(
    output_path: Path,
    expected_signature: Optional[dict[str, Any]] = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Đọc các câu hỏi đã chạy thành công từ checkpoint cũ khi bật --resume (có kiểm tra khớp cấu hình)."""
    if not output_path.exists():
        return {}
    try:
        prev_report = json.loads(output_path.read_text(encoding="utf-8-sig"))
        if expected_signature is not None:
            mismatches = _check_resume_compatibility(prev_report, expected_signature)
            if mismatches:
                logger.warning(
                    "Bỏ qua --resume từ '%s' vì cấu hình checkpoint cũ không khớp (%s) -> chạy lại từ đầu.",
                    output_path,
                    "; ".join(mismatches),
                )
                return {}

        prev_results = prev_report.get("results", [])
        cache: dict[tuple[str, str], dict[str, Any]] = {}
        for r in prev_results:
            if (
                isinstance(r, dict)
                and r.get("status") == "ok"
                and str(r.get("answer", "")).strip()
            ):
                key = (str(r.get("id", "")), str(r.get("question", "")).strip())
                cache[key] = r
        return cache
    except Exception as exc:
        logger.warning("Không đọc được checkpoint cũ tại '%s' (%s) -> chạy lại từ đầu.", output_path, exc)
        return {}


def run_batch(
    questions_path: str | Path,
    output_path: str | Path,
    rag: Optional[BaselineRAG] = None,
    config: Optional[RAGConfig] = None,
    rebuild_index: bool = False,
    use_rerank: Optional[bool] = None,
    top_k: Optional[int] = None,
    top_n: Optional[int] = None,
    resume: bool = False,
    save_checkpoint: bool = True,
) -> dict[str, Any]:
    """Chạy batch câu hỏi từ `questions_path` và lưu báo cáo chấm điểm ra `output_path`.

    - Tự động phát hiện khi `data_dir` khác với index đã lưu để rebuild (tránh chấm nhầm dữ liệu cũ).
    - Hỗ trợ lưu checkpoint sau từng câu (`save_checkpoint=True`) và tiếp tục chạy dở (`resume=True`).
    """
    questions = load_questions(questions_path)

    if rag is None:
        cfg = config or RAGConfig()
        cfg.validate()
        rag = BaselineRAG(config=cfg)
    else:
        cfg = rag.config
        cfg.validate()

    # Nạp hoặc build FAISS index nếu chưa sẵn sàng
    if not rag.is_index_loaded():
        index_file = cfg.index_dir / INDEX_FILENAME
        index_exists = index_file.exists()
        existing_meta = read_index_meta(cfg.index_dir) if index_exists else {}
        incompatibilities = (
            get_index_incompatibility_reasons(existing_meta, cfg)
            if (index_exists and existing_meta)
            else []
        )

        if incompatibilities and not rebuild_index:
            logger.warning(
                "FAISS index tại '%s' không khớp cấu hình hiện tại (%s) "
                "-> tự động rebuild index để tránh chấm nhầm dữ liệu/siêu tham số cũ.",
                cfg.index_dir,
                "; ".join(incompatibilities),
            )

        if rebuild_index or not index_exists or bool(incompatibilities):
            logger.info("Đang build FAISS index từ '%s'...", cfg.data_dir)
            rag.build_index(data_dir=cfg.data_dir, index_dir=cfg.index_dir)
        else:
            logger.info("Đang load FAISS index đã lưu tại '%s'...", cfg.index_dir)
            rag.load_index(index_dir=cfg.index_dir, expected_data_dir=cfg.data_dir)

    active_rerank = cfg.use_rerank if use_rerank is None else bool(use_rerank)
    effective_top_k = top_k if top_k is not None else cfg.top_k
    effective_top_n = top_n if top_n is not None else cfg.top_n
    out_path = Path(output_path)

    # Tải kết quả đã xong nếu bật chế độ resume (chỉ nhận nếu khớp cấu hình)
    resume_signature = {
        "use_rerank": active_rerank,
        "model_name": cfg.model_name,
        "top_k": max(effective_top_k, effective_top_n) if active_rerank else effective_top_n,
        "top_n": effective_top_n,
        "data_dir": cfg.data_dir,
    }
    resumed_cache = _load_existing_ok_results(out_path, expected_signature=resume_signature) if resume else {}
    if resumed_cache:
        logger.info(
            "Chế độ --resume: đã khôi phục %d câu hỏi hoàn thành từ '%s'.",
            len(resumed_cache),
            out_path,
        )

    # Nạp sẵn Embedding & Reranker trước khi bấm giờ để câu Q001 không bị cộng dồn thời gian cold-start
    warmup_timing = rag.warmup(use_rerank=active_rerank)

    def _build_report(current_results: list[dict[str, Any]], completed: bool) -> dict[str, Any]:
        return {
            "run_info": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "questions_file": str(Path(questions_path).resolve()),
                "use_rerank": active_rerank,
                "completed": completed,
                "resumed_count": len(resumed_cache),
                "warmup_timing": warmup_timing,
                "prompt_version": hashlib.sha256(cfg.system_prompt.encode()).hexdigest()[:12],
                "config": cfg.to_public_dict(),
                "index_meta": rag.index_meta,
            },
            "summary": compute_summary(current_results),
            "results": current_results,
        }

    results: list[dict[str, Any]] = []

    try:
        from tqdm import tqdm

        iterator = tqdm(questions, desc="Evaluating BaselineRAG", unit="q")
    except ImportError:
        iterator = questions

    for item in iterator:
        q_id = item["id"]
        q_text = item["question"]
        cache_key = (q_id, q_text)

        if cache_key in resumed_cache:
            results.append(resumed_cache[cache_key])
            continue

        try:
            res = rag.query(
                question=q_text,
                use_rerank=active_rerank,
                top_k=top_k,
                top_n=top_n,
            )
            results.append(
                {
                    "id": q_id,
                    "category": item.get("category"),
                    "question": q_text,
                    "ground_truth": item.get("ground_truth"),
                    "answer": res["answer"],
                    "finish_reason": res.get("finish_reason"),
                    # Danh sách chuỗi text thuần (tiện nạp thẳng vào RAGAS / DeepEval)
                    "contexts": [c["text"] for c in res["contexts"]],
                    # Chi tiết chunk kèm tên bài & điểm vector/rerank để phân tích lỗi
                    "retrieved_chunks": res["contexts"],
                    "use_rerank": res["use_rerank"],
                    "model_name": res["model_name"],
                    "latency_seconds": res["latency_seconds"],
                    "timing_breakdown": res["timing_breakdown"],
                    "token_usage": res["token_usage"],
                    "status": "ok",
                    "error": None,
                }
            )
        except Exception as exc:
            logger.exception("Lỗi khi xử lý câu hỏi %s: %s", q_id, exc)
            results.append(
                {
                    "id": q_id,
                    "category": item.get("category"),
                    "question": q_text,
                    "ground_truth": item.get("ground_truth"),
                    "answer": "",
                    "finish_reason": None,
                    "contexts": [],
                    "retrieved_chunks": [],
                    "use_rerank": active_rerank,
                    "model_name": cfg.model_name,
                    "latency_seconds": 0.0,
                    "timing_breakdown": {
                        "retrieval_seconds": 0.0,
                        "rerank_seconds": 0.0,
                        "llm_seconds": 0.0,
                    },
                    "token_usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "source": "error",
                    },
                    "status": "error",
                    "error": str(exc),
                }
            )

        # Lưu checkpoint ngay sau từng câu hỏi để không mất dữ liệu khi chạy batch lớn
        if save_checkpoint:
            _write_report_atomic(
                out_path,
                _build_report(results, completed=False),
                ignore_lock_error=True,
            )

    final_report = _build_report(results, completed=True)
    _write_report_atomic(out_path, final_report)
    logger.info("Đã xuất kết quả chấm điểm ra: %s", out_path)
    return final_report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chạy hàng loạt câu hỏi JSON qua BaselineRAG và xuất báo cáo chấm điểm."
    )
    parser.add_argument(
        "--questions",
        type=str,
        default=str(BASE_DIR / "questions_sample.json"),
        help="Đường dẫn file JSON chứa danh sách câu hỏi.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(BASE_DIR / "batch_results.json"),
        help="Đường dẫn file JSON lưu kết quả đầu ra.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Thư mục dữ liệu nguồn (VD: data_mock/ hoặc data_real/).",
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default=None,
        help="Thư mục lưu/đọc FAISS index (mặc định: index_store/).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Bắt buộc build lại FAISS index thay vì load từ index_store/.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Tiếp tục từ file --output cũ, bỏ qua các câu hỏi đã chạy thành công.",
    )

    rerank_group = parser.add_mutually_exclusive_group()
    rerank_group.add_argument(
        "--use-rerank",
        dest="use_rerank",
        action="store_true",
        default=None,
        help="Bật BAAI/bge-reranker-v2-m3.",
    )
    rerank_group.add_argument(
        "--no-rerank",
        dest="use_rerank",
        action="store_false",
        help="Tắt reranker để chạy đối chứng (chỉ dùng FAISS top_n).",
    )

    parser.add_argument("--top-k", type=int, default=None, help="Số đoạn truy xuất từ FAISS (mặc định: 15).")
    parser.add_argument("--top-n", type=int, default=None, help="Số đoạn cuối cùng đưa vào LLM (mặc định: 5).")
    parser.add_argument(
        "--embedding-provider",
        choices=["local", "api"],
        default=None,
        help="Ghi đè embedding provider ('local' hoặc 'api').",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help="Ghi đè tên model embedding (VD: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = _build_arg_parser().parse_args()

    cfg = RAGConfig()
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    if args.index_dir:
        cfg.index_dir = Path(args.index_dir)
    if args.top_k is not None:
        cfg.top_k = args.top_k
    if args.top_n is not None:
        cfg.top_n = args.top_n
    if args.use_rerank is not None:
        cfg.use_rerank = args.use_rerank
    if args.embedding_provider is not None:
        cfg.embedding_provider = args.embedding_provider
    if args.embedding_model is not None:
        cfg.embedding_model = args.embedding_model
    cfg.validate()

    report = run_batch(
        questions_path=args.questions,
        output_path=args.output,
        config=cfg,
        rebuild_index=args.rebuild,
        use_rerank=args.use_rerank,
        top_k=cfg.top_k,
        top_n=cfg.top_n,
        resume=args.resume,
    )

    print("\n=== TỔNG KẾT BATCH EVALUATION ===")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
