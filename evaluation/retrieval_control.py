"""Offline retrieval ablation on the same questions and text budget."""
import json
import os
from hashlib import sha256
from pathlib import Path
from statistics import mean

from evaluation.metrics import compute_evidence_recall_lexical, normalize_text

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/evaluation"
BUDGET = 3000


def passages(chunks, budget=BUDGET):
    """Keep document boundaries. Use the same prefix limit per passage."""
    result = []
    for item in chunks[:5]:
        if budget <= 0:
            break
        text = item["text"][:min(600, budget)]
        if text.strip():
            title = item.get("title") or item.get("metadata", {}).get("title", "")
            result.append({"text": text, "metadata": {"title": title}})
            budget -= len(text)
    return result


def measure(chunks, row):
    docs = passages(chunks)
    gold = {normalize_text(t) for t in row["source_titles"] if t.strip()}
    got = {normalize_text(d["metadata"]["title"]) for d in docs}
    texts = [d["text"] for d in docs]
    return {
        "source_recall": len(gold & got) / len(gold) if gold else None,
        "lexical_recall": compute_evidence_recall_lexical(texts, row["evidences"]),
        "characters": sum(map(len, texts)),
    }


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from rag_baseline.config import RAGConfig
    from rag_baseline.rag_pipeline import BaselineRAG

    raw = (OUT / "eval_report.json").read_bytes()
    rows = json.loads(raw)["per_question"]
    batch = {}
    for key, path in [("rag_rerank", "rag_baseline/batch_results_rerank.json"),
                      ("lightrag", "graph_rag/lightrag_results.json")]:
        data = json.loads((ROOT / "artifacts" / path).read_text(encoding="utf-8"))
        batch[key] = {r["id"]: r for r in data["results"]}
    config = RAGConfig()
    config.data_dir = ROOT / "data/corpus_nha_nguyen"
    config.index_dir = ROOT / "rag_baseline/index_store"
    config.embedding_provider = "local"
    config.embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    config.device = "cpu"
    config.use_fp16 = False
    rag = BaselineRAG(config)
    rag.load_index()
    scores = []
    for row in rows:
        if row["system"] != "rag_rerank":
            continue
        qid = row["id"]
        hits = rag.retrieve(row["question"], top_k=15)
        variants = {"rag_no_rerank": hits}
        for key, by_id in batch.items():
            saved = by_id[qid]
            if saved["question"] != row["question"] or saved["status"] not in ("ok", "success"):
                raise ValueError(f"Batch mismatch: {key} {qid}")
            variants[key] = saved["retrieved_chunks"]
        if not {c["text"] for c in variants["rag_rerank"]} <= {c["text"] for c in hits}:
            raise ValueError(f"FAISS candidates changed: {qid}")
        for method, chunks in variants.items():
            scores.append({"id": qid, "method": method, **measure(chunks, row)})
    summary = []
    for method in sorted({s["method"] for s in scores}):
        valid = [s for s in scores if s["method"] == method and s["source_recall"] is not None
                 and s["lexical_recall"] is not None]
        summary.append({"method": method, "n": len(valid),
                        **{k: mean(s[k] for s in valid) for k in ("source_recall", "lexical_recall", "characters")}})
    result = {"report_sha256": sha256(raw).hexdigest(), "budget": BUDGET, "summary": summary, "rows": scores}
    (OUT / "retrieval_control.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
