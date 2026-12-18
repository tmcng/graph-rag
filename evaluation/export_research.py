"""Rebuild the offline research bundle from a completed benchmark and GraphML."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from evaluation.mining import analyze, paired_answers

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/evaluation"
FIG = ROOT / "artifacts/figures"
LABELS = {"all": "Tất cả", "fact_retrieval": "Tra cứu", "complex_reasoning": "Suy luận",
          "creative_generation": "Sáng tạo", "contextual_summarization": "Tóm tắt",
          "unanswerable": "Không có đáp án"}
ALIASES = {"Nguyễn Ánh": "Gia Long", "Nguyễn Phúc Đảm": "Minh Mạng",
           "Nguyễn Phúc Thì": "Tự Đức", "Vĩnh Thụy": "Bảo Đại"}


def simulate_aliases(graph):
    changes = {}
    for alias, name in ALIASES.items():
        if alias not in graph or name not in graph:
            continue
        if any(graph.nodes[n].get("entity_type") != "PERSON" for n in (alias, name)):
            continue
        if name in graph.nodes[alias].get("description", ""):
            changes[alias] = name
    # Topology only. Do not write collapsed attributes back to the index.
    merged = nx.relabel_nodes(graph, changes, copy=True)
    merged.remove_edges_from(nx.selfloop_edges(merged))
    def stats(g):
        return dict(nodes=len(g), edges=g.size(), isolates=nx.number_of_isolates(g),
                    largest=max(map(len, nx.connected_components(g)), default=0),
                    components=nx.number_connected_components(g), clustering=nx.average_clustering(g))
    return {"before": stats(graph), "after": stats(merged),
            "changes": [{"alias": a, "name": n, "alias_degree": graph.degree(a),
                         "degree": graph.degree(n), "merged_degree": merged.degree(n)} for a,n in changes.items()]}


def export_csv(path, records):
    if not records:
        return
    keys = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def review_set(rows):
    rng = random.Random(42)
    groups = defaultdict(list)
    for pair in paired_answers(rows):
        groups[pair[0]["category"]].append(pair)
    blind, key = [], []
    for category, pairs in groups.items():
        for pair in rng.sample(pairs, min(len(pairs), 4)):
            a,b = rng.sample(pair, 2)
            blind.append({"ID": a["id"], "Nhóm": category, "Câu hỏi": a["question"],
                          "Đáp án": a["ground_truth"], "Bằng chứng": "\n".join(a["evidences"]),
                          "A": a["answer"], "B": b["answer"], "Điểm A": "", "Điểm B": "", "Lý do": ""})
            key.append({"ID": a["id"], "A": a["system"], "B": b["system"]})
    # A fresh export must never overwrite a filled review sheet.
    return blind, key


def figures(data):
    FIG.mkdir(exist_ok=True)
    colors = ["#245286", "#bf2454"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    groups = data["sources"]
    for ax, title, prefix in zip(axes, ["Accuracy", "Evidence Recall"], ["", "recall_"]):
        for i, (method, name) in enumerate(zip(("base","graph"), ("RAG + rerank", "LightRAG"))):
            xs = [g["group"] for g in groups]
            ys = [100*g[prefix+method] if g[prefix+method] is not None else float("nan") for g in groups]
            ax.plot(xs, ys, marker="o", color=colors[i], lw=2.5, label=name)
            for x,y in zip(xs,ys):
                ax.annotate(f"{y:.1f}", (x,y), xytext=(0,9 if y>60 else -16), textcoords="offset points",
                            color=colors[i], ha="center", weight="bold")
        ax.set_xticks(xs, [f"{g['group']} nguồn\n(n={g['recall_n' if prefix else 'n']})" for g in groups])
        ax.set_ylim(0,102)
        ax.set_title(title + " (%)", loc="left", weight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, ncols=2, loc="lower center")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(FIG / "nguon_bang_chung.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    records = [g for g in [data["overall"], *data["categories"]] if g["low"] is not None]
    ax.axvline(0, color="#657386", lw=1, ls="--")
    for i,g in enumerate(records):
        color = colors[int(g["delta"]>0)]
        ax.hlines(i,g["low"]*100,g["high"]*100,color=color,lw=3)
        ax.scatter(g["delta"]*100,i,color=color,s=70)
        ax.text(1.01,i,f"{g['delta']*100:+.1f}  [{g['low']*100:+.1f}, {g['high']*100:+.1f}]",
                va="center", transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(records)), [f"{LABELS.get(g['group'], g['group'])}  (n={g['n']})" for g in records])
    ax.set_ylim(len(records)-.5,-.5)
    ax.set_title("Chênh lệch Accuracy theo cặp • Bootstrap 95%",loc="left",weight="bold",pad=18)
    ax.set_xlabel("LightRAG − RAG + rerank (điểm phần trăm)")
    ax.spines[["left","right","top"]].set_visible(False)
    ax.grid(axis="x",alpha=.15)
    fig.savefig(FIG / "bootstrap_accuracy.png", dpi=300)
    plt.close(fig)


def main():
    raw = (OUT / "eval_report.json").read_bytes()
    rows = json.loads(raw)["per_question"]
    data = analyze(rows)
    if not data or not data["sources"]:
        raise ValueError("Cần báo cáo đủ điểm theo cặp và nguồn chuẩn")
    data["report_sha256"] = hashlib.sha256(raw).hexdigest()
    graph = nx.read_graphml(ROOT / "artifacts/graph_rag/graph_chunk_entity_relation.graphml")
    data["aliases"] = simulate_aliases(graph)
    export_csv(OUT / "mining_by_question.csv", data.pop("details"))
    blind, key = review_set(rows)
    export_csv(OUT / "review_template.csv", blind)
    export_csv(OUT / "review_key.csv", key)
    figures(data)
    (OUT / "mining_summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(data["overall"], data["strategies"])


if __name__ == "__main__":
    main()
