"""Re-generate answers from frozen passages, using one generator without fallback."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import local

from evaluation.evaluate import evaluate_systems, load_benchmark_questions
from evaluation.retrieval_control import ROOT, OUT, passages
from rag_baseline.config import RAGConfig
from rag_baseline.rag_pipeline import BaselineRAG

BATCH = {"rag_rerank": "rag_baseline/batch_results_rerank.json",
         "lightrag": "graph_rag/lightrag_results.json"}
WORK = OUT / "paired"
LOCAL = local()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def generate(task):
    method, question, chunks, config = task
    if getattr(LOCAL, "config", None) is not config:
        LOCAL.config = config
        LOCAL.rag = BaselineRAG(config)
    start = time.perf_counter()
    result = LOCAL.rag.call_llm(question["question"], chunks)
    if not result["answer"] or result["finish_reason"] == "length":
        raise ValueError(f"Empty or truncated answer: {question['id']}")
    if result["model_name"].removeprefix("models/") != config.model_name:
        raise ValueError(f"Unexpected model {result['model_name']}")
    return method, {**question, **result, "status": "ok", "retrieved_chunks": chunks,
                    "contexts": [c["text"] for c in chunks],
                    "timing_breakdown": {"llm_seconds": time.perf_counter() - start}}


def main():
    config = RAGConfig(model_name="gemini-2.5-flash", temperature=0.0, max_tokens=2048)
    questions = load_benchmark_questions(ROOT / "data")
    if len(questions) != 80 or len({q["id"] for q in questions}) != 80:
        raise ValueError("Expected 80 unique questions")
    WORK.mkdir(parents=True, exist_ok=True)
    paths = {k: WORK / f"{k}.json" for k in BATCH}
    batches, jobs = {}, []
    for key, name in BATCH.items():
        raw = (ROOT / "artifacts" / name).read_bytes()
        src = json.loads(raw)
        index = {r["id"]: r for r in src["results"]}
        prompt = config.system_prompt + BaselineRAG.build_context_prompt("Q", passages([{"text": "x"}]))
        info = {"model_id": config.model_name, "prompt_version": sha256(prompt.encode()).hexdigest()[:12],
                "temperature": config.temperature, "max_tokens": config.max_tokens,
                "source_sha256": sha256(raw).hexdigest(), "chunk_size": 600,
                "protocol": "retrieved_chunks[:5], first 600 characters each, generation only",
                "questions_sha256": sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest()}
        state = {"run_info": info, "results": []}
        if paths[key].exists():
            state = json.loads(paths[key].read_text(encoding="utf-8"))
            if state["run_info"] != info:
                raise ValueError("Checkpoint configuration changed")
        batches[key] = state
        done = {r["id"]: r for r in state["results"]}
        if len(done) != len(state["results"]) or not done.keys() <= {q["id"] for q in questions}:
            raise ValueError(f"Duplicate or unknown checkpoint ID in {key}")
        for q in questions:
            row = index[q["id"]]
            if q["question"] != row["question"] or row["status"] != "ok":
                raise ValueError(q["id"])
            chunks = passages(row["retrieved_chunks"])
            if q["id"] not in done:
                jobs.append((key, q, chunks, config))
            else:
                old = done[q["id"]]
                if (old["model_name"].removeprefix("models/") != config.model_name
                        or old["question"] != q["question"] or old["retrieved_chunks"] != chunks
                        or old["status"] != "ok" or not old["answer"].strip()):
                    raise ValueError(f"Invalid checkpoint: {key} {q['id']}")
    jobs.sort(key=lambda x: x[1]["id"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(jobs), 4):
            failures = []
            for future in [pool.submit(generate, t) for t in jobs[offset:offset+4]]:
                try:
                    method, result = future.result()
                except Exception as exc:
                    failures.append(exc)
                    continue
                batches[method]["results"].append(result)
                save(paths[method], batches[method])
            print("Saved", {m: len(b["results"]) for m,b in batches.items()}, flush=True)
            if failures:
                raise failures[0]
    if any(len(batch["results"]) != len(questions) for batch in batches.values()):
        raise ValueError("Incomplete paired run")
    evaluate_systems(ROOT / "data", paths, OUT / "eval_report_paired.json",
                     OUT / "paired_summary.md", judge_model="gemini-3.5-flash-lite", resume=True)


if __name__ == "__main__":
    main()
