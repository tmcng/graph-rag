"""Offline article recommendation from entity baskets. Labels are used only for scoring."""
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import log2
from statistics import mean

import networkx as nx

from evaluation.context_study import ORIGINAL
from evaluation.evaluate import load_benchmark_questions
from evaluation.router import NEW, OUT, ROOT, WORK, digest, read
from evaluation.source_network import GRAPHML, expand, project, source_map

MIN_COUNT = 5
MIN_CONFIDENCE = 0.2


def mine(baskets, min_count=MIN_COUNT, min_confidence=MIN_CONFIDENCE):
    """Apriori through level 2, including single-article transactions in the denominator."""
    baskets = [set(b) for b in baskets]
    counts = Counter(t for b in baskets for t in b)
    frequent = {t for t, n in counts.items() if n >= min_count}
    pairs = Counter(p for b in baskets for p in combinations(sorted(b & frequent), 2))
    rules = []
    for (x, y), n in sorted(pairs.items()):
        if n < min_count:
            continue
        lift = n * len(baskets) / (counts[x] * counts[y])
        for a, b in ((x, y), (y, x)):
            confidence = n / counts[a]
            if confidence >= min_confidence and lift > 1:
                rules.append(dict(source=a, target=b, count=n, source_count=counts[a],
                                  target_count=counts[b], support=n/len(baskets),
                                  confidence=confidence, lift=lift))
    return dict(transactions=len(baskets), singletons=len(frequent),
                pairs=sum(n >= min_count for n in pairs.values()), rules=rules,
                min_count=min_count, min_confidence=min_confidence)


def recommend(seeds, rules, fallback):
    """Rank by evidence from distinct seeds. Use content neighbours for empty slots."""
    seeds = list(dict.fromkeys(seeds))
    votes = defaultdict(float)
    reasons = defaultdict(list)
    for rank, title in enumerate(seeds, 1):
        for rule in rules.get(title, ()):
            candidate = rule["target"]
            if candidate not in seeds:
                votes[candidate] += rule["confidence"] * log2(rule["lift"]) / rank
                reasons[candidate].append(title)
    ranked = sorted(votes, key=lambda t: (-votes[t], t))
    chosen = list(dict.fromkeys(ranked + [t for t in fallback if t not in seeds]))[:2]
    return chosen, {t: reasons[t] for t in chosen if t in reasons}


def metrics(ranked, missing):
    hits = [int(t in missing) for t in ranked]
    ideal = sum(1/log2(i+2) for i in range(min(2,len(missing))))
    dcg = sum(hit/log2(i+2) for i,hit in enumerate(hits))
    return dict(precision=sum(hits)/2, recall=sum(hits)/len(missing), ndcg=dcg/ideal,
                hit=int(any(hits)))


def evaluate(questions, rows, network, index):
    by_id = {r["id"]:r for r in rows}
    if len(by_id)!=len(rows) or set(by_id)!={q["id"] for q in questions}:
        raise ValueError("Unmatched retrieval IDs")
    cases = []
    for q in questions:
        row = by_id[q["id"]]
        if row["question"]!=q["question"] or row["status"]!="ok":
            raise ValueError(q["id"])
        seeds = list(dict.fromkeys(c.get("title") or c["metadata"]["title"]
                                   for c in row["retrieved_chunks"][:5]))
        popular, content = expand(seeds,*network[:3])
        hybrid, reasons = recommend(seeds,index,content)
        gold = set(q["source_titles"])
        if not gold:
            continue
        missing = gold.difference(seeds)
        if missing:
            cases.append(dict(id=q["id"], seeds=seeds, missing=sorted(missing),
                              degree=popular, content=content, hybrid=hybrid, reasons=reasons))
    scores = {}
    for key in ("degree","content","hybrid"):
        values = [metrics(c[key], c["missing"]) for c in cases]
        scores[key] = {k:mean(v[k] for v in values) for k in ("precision","recall","ndcg","hit")} if values else {}
    return dict(n=len(cases), triggered=sum(bool(c["reasons"]) for c in cases),
                changed=sum(c["content"]!=c["hybrid"] for c in cases), scores=scores, cases=cases)


def main():
    graph = nx.read_graphml(GRAPHML)
    mapping = source_map()
    network = project(graph,mapping)
    baskets = ({mapping[c] for c in attrs["source_id"].split("<SEP>")}
               for _,attrs in graph.nodes(data=True))
    result = mine(baskets)
    index = defaultdict(list)
    for rule in result["rules"]:
        index[rule["source"]].append(rule)
    splits = [("original",load_benchmark_questions(ROOT/"data"),ORIGINAL)]
    if (WORK/"eval_report.json").exists():
        splits.append(("holdout",read(NEW/"nha_nguyen_30.json"),{k:WORK/f"{k}.json" for k in ORIGINAL}))
    result["graph"] = digest(GRAPHML)
    result["splits"] = {name:{method:evaluate(questions,read(path)["results"],network,index)
                              for method,path in paths.items()} for name,questions,paths in splits}
    (OUT/"source_rules.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
