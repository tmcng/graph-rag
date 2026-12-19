"""Can shared entities recover missing source titles with two additional reads?"""
import csv
import json
from statistics import mean

import networkx as nx
import numpy as np

from evaluation.context_study import ORIGINAL, CORPUS, paired_test, holm
from evaluation.evaluate import load_benchmark_questions
from evaluation.router import ROOT, OUT, WORK, NEW, read, digest

GRAPHML = ROOT/"artifacts/graph_rag/graph_chunk_entity_relation.graphml"
MAPPING = OUT/"chunk_sources.json"


def source_map():
    # Commit only chunk ID -> title, so analyses work without private index caches.
    cache = ROOT/"graph_rag/index_store/kv_store_text_chunks.json"
    if not MAPPING.exists():
        data = {key:r["file_path"] for key,r in read(cache).items()}
        MAPPING.write_text(json.dumps(data,sort_keys=True,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return read(MAPPING)


def project(graph, mapping):
    articles = sorted(set(mapping.values()))
    idx = {t:i for i,t in enumerate(articles)}
    incidence = np.zeros((len(articles),len(graph)))
    entities = list(graph)
    for j,node in enumerate(entities):
        for chunk in graph.nodes[node]["source_id"].split("<SEP>"):
            incidence[idx[mapping[chunk]],j] = 1
    degree = incidence.sum(axis=1)
    freq = incidence.sum(axis=0)
    # An entity in every article provides no distinction between neighbours.
    weighted = incidence * np.log((1+len(articles))/(1+freq))
    weighted /= np.maximum(1e-12, np.linalg.norm(weighted,axis=1,keepdims=True))
    similarity = weighted @ weighted.T
    np.fill_diagonal(similarity,0)
    hubs = sorted(zip(entities, freq.tolist()),key=lambda x:(-x[1],x[0]))[:10]
    return articles, degree, similarity, (entities,weighted), dict(articles=len(articles),entities=len(entities),
        incidences=int(degree.sum()),shared=int((freq>1).sum()),hubs=hubs,
        connected_pairs=int((similarity>0).sum()//2))


def expand(titles, articles, degree, similarity):
    seeds = list(dict.fromkeys(titles))
    indices = [articles.index(t) for t in seeds]
    available = [i for i,t in enumerate(articles) if t not in seeds]
    if not seeds:
        return [],[]
    scores = sum(similarity[i]/(rank+1) for rank,i in enumerate(indices))
    def top(values):
        return [articles[i] for i in sorted(available,key=lambda i:(-values[i],-degree[i],articles[i]))[:2]]
    return top(degree),top(scores)


def explain(seeds, candidates, network):
    """Decompose the weighted sum of cosine similarities by shared entity."""
    articles, _, _, (entities,weighted), _ = network
    if not seeds:
        return []
    profile = sum(weighted[articles.index(t)]/(i+1) for i,t in enumerate(dict.fromkeys(seeds)))
    output = []
    for title in candidates:
        terms = weighted[articles.index(title)] * profile
        top = [entities[j] for j in np.argsort(-terms,kind="stable")[:4] if terms[j]>0]
        output.append(dict(title=title, score=float(terms.sum()), terms=top))
    return output


def trial(questions, rows, network):
    results = []
    index = {r["id"]:r for r in rows}
    if len(index)!=len(rows) or set(index)!={q["id"] for q in questions}:
        raise ValueError("Unmatched retrieval IDs")
    for q in questions:
        r = index[q["id"]]
        if r["question"]!=q["question"] or r["status"]!="ok":
            raise ValueError(q["id"])
        titles = [c.get("title") or c["metadata"]["title"] for c in r["retrieved_chunks"][:5]]
        popular, linked = expand(titles,*network[:3])
        gold = set(q["source_titles"])
        if not gold:
            continue
        if not gold.issubset(network[0]):
            raise ValueError(f"Missing title at {q['id']}")
        missing = gold-set(titles)
        def recall(extra):
            return len(gold.intersection(titles+extra))/len(gold)
        reasons = explain(titles,linked,network)
        results.append(dict(id=q["id"], sources=len(gold),
                            reasons=" | ".join(f"{r['title']} ({r['score']:.3f}) — "+", ".join(r['terms']) for r in reasons), initial=recall([]), popular=recall(popular),
                            linked=recall(linked), seeds=" | ".join(dict.fromkeys(titles)),
                            extra=" | ".join(linked), recovered=" | ".join(sorted(missing.intersection(linked))),
                            missing=" | ".join(sorted(missing)), control=" | ".join(popular)))
    return results


def main():
    mapping = source_map()
    network = project(nx.read_graphml(GRAPHML),mapping)
    if set(network[0])!={d["title"] for d in read(CORPUS)}:
        raise ValueError("Index and corpus differ")
    output = dict(graph=digest(GRAPHML), mapping=digest(MAPPING), summary=network[-1], tests=[])
    data = [("original",load_benchmark_questions(ROOT/"data"), ORIGINAL)]
    if (WORK/"eval_report.json").exists():
        data.append(("holdout", read(NEW/"nha_nguyen_30.json"),{k:WORK/f"{k}.json" for k in ORIGINAL}))
    rows = []
    for name,questions,paths in data:
        for method,p in paths.items():
            results = trial(questions,read(p)["results"],network)
            rows.extend(dict(split=name,method=method,**r) for r in results)
            test = paired_test([r["linked"]-r["popular"] for r in results])
            test.update(split=name,method=method,
                        **{k:mean(r[k] for r in results) for k in ("initial","popular","linked")},
                        recovered_questions=sum(bool(r["recovered"]) for r in results))
            output["tests"].append(test)
    holm(output["tests"])
    (OUT/"source_network.json").write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    with (OUT/"source_network.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
