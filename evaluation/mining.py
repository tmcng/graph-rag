"""Paired, descriptive analyses of completed benchmark runs. No API calls."""
from collections import defaultdict
from statistics import mean
import math
import re

import networkx as nx
import numpy as np

BASE, GRAPH = "rag_rerank", "lightrag"
SEED = 42
DRAWS = 20_000


def route(question):
    """Fixed rule evaluated retrospectively. No labels, reference sources or answers."""
    text = " ".join(question.casefold().split())
    return GRAPH if re.search(
        r"\b(vì sao|tại sao|nguyên nhân|dẫn đến|ảnh hưởng|hệ quả|so sánh|phân tích|"
        r"liên hệ|quan hệ|tổng hợp|tóm tắt|khái quát|trình bày|viết|đóng vai|sáng tác)\b",
        text) else BASE


def paired_answers(rows):
    indexed = defaultdict(dict)
    for row in rows:
        key = row["system"]
        if key not in (BASE, GRAPH) or row.get("status", "ok") not in ("ok", "success"):
            continue
        score = row.get("accuracy")
        if score is None or not 0 <= score <= 1:
            continue
        pair = indexed[row["id"]]
        if key in pair:
            raise ValueError(f"Trùng {row['id']} trong {key}")
        pair[key] = row
    result = []
    for key in sorted(indexed):
        pair = indexed[key]
        if len(pair) != 2:
            continue
        a, b = pair[BASE], pair[GRAPH]
        if any(a.get(k) != b.get(k) for k in ("question", "category", "ground_truth")):
            raise ValueError(f"Khác đề hoặc đáp án ở {key}")
        if set(a.get("source_titles") or []) != set(b.get("source_titles") or []):
            raise ValueError(f"Khác tài liệu nguồn ở {key}")
        result.append((a, b))
    return result


def interval(deltas, draws=DRAWS):
    values = np.asarray(deltas, dtype=float)
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(SEED)
    samples = rng.choice(values, (draws, len(values))).mean(axis=1)
    return tuple(map(float, np.quantile(samples, [.025, .975])))


def describe(pairs, label):
    delta = [b["accuracy"] - a["accuracy"] for a,b in pairs]
    low, high = interval(delta)
    recall = [(a["evidence_recall"], b["evidence_recall"]) for a,b in pairs
              if a.get("evidence_recall") is not None and b.get("evidence_recall") is not None]
    return {"group": label, "n": len(pairs), "delta": mean(delta), "low": low, "high": high,
            "base": mean(a["accuracy"] for a,b in pairs), "graph": mean(b["accuracy"] for a,b in pairs),
            "recall_n": len(recall), "recall_base": mean(x for x,y in recall) if recall else None,
            "recall_graph": mean(y for x,y in recall) if recall else None,
            "wins": sum(x > 0 for x in delta), "ties": delta.count(0), "losses": sum(x < 0 for x in delta)}


def graph_features(row):
    # This is the exported neighbourhood, not the actual input to the LLM.
    sub = row.get("subgraph")
    if not isinstance(sub, dict) or not sub.get("nodes"):
        return {}
    g = nx.Graph()
    g.add_nodes_from(sub["nodes"])
    g.add_edges_from((e["source"], e["target"]) for e in sub["edges"] if e["source"] != e["target"])
    return {"nodes": len(g), "edges": g.size(), "degree": 2*g.size()/len(g),
            "density": nx.density(g), "clustering": nx.average_clustering(g)}


def correlations(details):
    from scipy.stats import spearmanr
    output = []
    for feature in ("nodes", "edges", "degree", "density", "clustering"):
        for target in ("recall", "accuracy"):
            values = [(r[feature], r[target]) for r in details if feature in r and r[target] is not None
                      and r["sources"] and r["category"] != "unanswerable"]
            if len(values) < 3:
                continue
            x,y = zip(*values)
            if len(set(x)) < 2 or len(set(y)) < 2:
                continue
            rho = float(spearmanr(x,y).statistic)
            if math.isfinite(rho):
                output.append(dict(feature=feature, target=target, n=len(x), rho=rho))
    return output


def analyze(rows):
    pairs = paired_answers(rows)
    if not pairs:
        return {}
    categories, sources = defaultdict(list), defaultdict(list)
    details, routed = [], []
    for a,b in pairs:
        categories[a["category"]].append((a,b))
        count = len({t.strip().casefold() for t in a.get("source_titles") or [] if t.strip()})
        if count and a["category"] != "unanswerable":
            sources[count].append((a,b))
        chosen = b if route(a["question"]) == GRAPH else a
        routed.append(chosen)
        details.append({"id": a["id"], "category": a["category"], "sources": count,
                        "base": a["accuracy"], "accuracy": b["accuracy"], "recall": b.get("evidence_recall"),
                        "delta": b["accuracy"] - a["accuracy"], "route": chosen["system"], **graph_features(b)})
    strategies = []
    for name, group in [(BASE, [a for a,b in pairs]), (GRAPH, [b for a,b in pairs]), ("adaptive", routed)]:
        tokens = [r.get("total_tokens") for r in group]
        strategies.append({"method": name, "accuracy": mean(r["accuracy"] for r in group),
                           "tokens": mean(tokens) if None not in tokens else None,
                           "graph_queries": sum(r["system"] == GRAPH for r in group)})
    return {"overall": describe(pairs, "all"),
            "categories": [describe(v,k) for k,v in categories.items()],
            "sources": [describe(sources[n], n) for n in sorted(sources)],
            "correlations": correlations(details), "strategies": strategies, "details": details}
