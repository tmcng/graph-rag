"""Prospective query run on a separate split, using the existing two indexes."""
import os
import shutil
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

from evaluation.evaluate import evaluate_systems
from evaluation.mining import BASE, GRAPH
from evaluation.router import NEW, WORK, ROOT, digest, freeze, read

EMBED = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
QUESTIONS = NEW / "nha_nguyen_30.json"


def check(row, question, model):
    if (row["question"] != question["question"] or row["id"] != question["id"]
            or row["model_name"].removeprefix("models/") != model
            or not row["answer"].strip() or row.get("finish_reason") == "length"
            or row["status"] != "ok" or not row["token_usage"]["total_tokens"]):
        raise ValueError(f"Invalid result at {question['id']}")


def collect(method, path, info, questions, build):
    from evaluation.paired_run import save
    state = read(path) if path.exists() else dict(run_info=info, results=[])
    if state["run_info"] != info or len(state["results"]) > len(questions):
        raise ValueError(f"Checkpoint changed in {path}")
    engine = None
    for i,q in enumerate(questions):
        if i < len(state["results"]):
            check(state["results"][i], q, info["model_id"])
            continue
        if engine is None:
            engine = build()
        # No reference answers, labels or routing decisions enter either retriever.
        r = engine.query(q["question"])
        if method == BASE:
            r["retrieved_chunks"] = r["contexts"]
        else:
            r["model_name"] = r["model_id"]
            r.pop("subgraph", None)
            r.pop("cost_usd", None)
        row = dict(r, id=q["id"], status="ok")
        check(row, q, info["model_id"])
        state["results"].append(row)
        save(path, state)
        print(method, i+1, "/", len(questions), flush=True)
        if method == BASE:
            time.sleep(5.1)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from graph_rag.config import GraphRAGConfig
    from graph_rag.pipeline import GraphRAGPipeline
    from rag_baseline.config import RAGConfig
    from rag_baseline.rag_pipeline import BaselineRAG
    from evaluation.metrics import JudgeConfig

    model = freeze()["model"]
    questions = read(QUESTIONS)
    paths = {k: WORK / f"{k}.json" for k in (BASE,GRAPH)}
    index = ROOT / "graph_rag/index_store"
    base = RAGConfig(data_dir=ROOT/"data/corpus_nha_nguyen", index_dir=ROOT/"rag_baseline/index_store",
                     embedding_provider="local", embedding_model=EMBED, device="cpu", use_fp16=False,
                     model_name=model, temperature=0, max_tokens=2048, top_k=15, top_n=5, use_rerank=True)
    for url in (base.base_url, JudgeConfig.from_env().base_url):
        if urlparse(url).hostname != "generativelanguage.googleapis.com":
            raise ValueError("Unexpected Gemini endpoint")
    common = dict(protocol=digest(WORK/"protocol.json"), model_id=model, embedding=EMBED,
                  corpus=digest(base.data_dir/"wiki_nha_nguyen.json"))
    info = dict(common, top_k=15, top_n=5, reranker=base.reranker_model, chunk_size=600,
                index=sha256((base.index_dir/"index.faiss").read_bytes()).hexdigest(),
                prompt_version=sha256(base.system_prompt.encode()).hexdigest())

    def build():
        engine = BaselineRAG(base)
        engine.load_index()
        return engine

    collect(BASE, paths[BASE], info, questions, build)
    with tempfile.TemporaryDirectory() as tmp:
        graph = GraphRAGConfig(index_dir=Path(tmp)/"index", llm_mode="api", fallback_models=[],
                               model_name=model, base_url=base.base_url, api_key=base.api_key,
                               embed_mode="hf", embed_model=EMBED, embed_dim=384, query_mode="hybrid",
                               llm_delay_sec=5.1, rate_limit_max_retries=0, enable_llm_cache=False)
        meta = read(index/"index_meta.json")["config"]
        settings = {k:getattr(graph,k) for k in ("top_k","chunk_top_k","max_entity_tokens",
                    "max_relation_tokens","max_total_tokens","chunk_token_size","embed_model","embed_dim")}
        if any(meta[k] != value for k,value in settings.items()):
            raise ValueError("Graph configuration differs from the index")
        info = dict(common, settings=settings, mode="hybrid", chunk_size=graph.chunk_token_size,
                    prompt_version=graph.prompt_version, index=digest(index/"graph_chunk_entity_relation.graphml"))

        def build_graph():
            shutil.copytree(index, graph.index_dir)
            return GraphRAGPipeline(graph)

        collect(GRAPH, paths[GRAPH], info, questions, build_graph)
    evaluate_systems(QUESTIONS, paths, WORK/"eval_report.json", WORK/"summary.md", resume=True,
                     judge_model=model, judge_delay=7.6, judge_batch_size=4, strict_accuracy=True)


if __name__ == "__main__":
    main()
