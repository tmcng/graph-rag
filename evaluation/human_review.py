"""Decode one blind review. Partial credit counts as correct for the binary analysis."""
import csv
import json
from math import comb

from evaluation.router import OUT, WORK, BASE, GRAPH, read, digest

FOLDER = OUT / "human"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {r["ID"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate ID in {path}")
    return indexed


def decode(folder, split, wrong):
    template = table(folder/"review_template.csv")
    key = table(folder/"review_key.csv")
    if template.keys() != key.keys() or set(wrong) != {"A","B"}:
        raise ValueError("Mismatch between review and key")
    for side in "AB":
        ids = wrong[side]
        if len(ids) != len(set(ids)) or set(ids)-template.keys():
            raise ValueError(f"Unknown or duplicate ID on side {side}")
    report = read(folder/"eval_report.json")["per_question"]
    lookup = {(r["id"],r["system"]):r for r in report}
    if len(lookup)!=len(report):
        raise ValueError("Duplicate system result")
    rows = []
    for qid, item in template.items():
        if {key[qid]["A"],key[qid]["B"]} != {BASE,GRAPH}:
            raise ValueError(qid)
        for side in "AB":
            method = key[qid][side]
            r = lookup[qid,method]
            if (r["answer"] != item[side] or r["question"] != item["Câu hỏi"]
                    or r["ground_truth"] != item["Đáp án"] or r["category"] != item["Nhóm"]
                    or not r["judged_by_llm"] or not 0 <= r["accuracy"] <= 1):
                raise ValueError(f"Review mismatch at {qid} {side}")
            human = int(qid not in wrong[side])
            machine = int(r["accuracy"] > 0)
            rows.append(dict(split=split,id=qid,category=r["category"],side=side,system=method,
                             human=human,judge=r["judge_model"],accuracy=r["accuracy"],
                             machine=machine,disagreement=int(machine!=human)))
    return rows


def mcnemar(a,b):
    n = a+b
    return min(1.0,2*sum(comb(n,i) for i in range(min(a,b)+1))/2**n)


def agreement(rows, threshold=None):
    n = len(rows)
    human = sum(r["human"] for r in rows)
    labels = [r["machine"] if threshold is None else int(r["accuracy"]>=threshold) for r in rows]
    both = sum(r["human"]*y for r,y in zip(rows,labels))
    machine = sum(labels)
    same = n-human-machine+2*both
    expected = human*machine+(n-human)*(n-machine)
    return dict(n=n,human=human,machine=machine,same=same,human_only=human-both,
                machine_only=machine-both,kappa=(n*same-expected)/(n*n-expected) if expected!=n*n else None)


def summarize(rows):
    pairs = {}
    for r in rows:
        pairs.setdefault(r["id"],{})[r["system"]] = r["human"]
    if len(pairs)*2!=len(rows) or any(set(p)!={BASE,GRAPH} for p in pairs.values()):
        raise ValueError("Expected two systems per ID")
    a = [q for q,p in pairs.items() if p[BASE]>p[GRAPH]]
    b = [q for q,p in pairs.items() if p[GRAPH]>p[BASE]]
    return dict(n=len(pairs),rag_only=a,graph_only=b,both_right=sum(min(p.values()) for p in pairs.values()),
                both_wrong=sum(1-max(p.values()) for p in pairs.values()),p_exact=mcnemar(len(a),len(b)),
                systems={m:agreement([r for r in rows if r["system"]==m]) for m in (BASE,GRAPH)},
                agreement=agreement(rows),sensitivity_ge_half=agreement(rows,.5))


def main():
    wrong = read(FOLDER/"wrong_ids.json")
    data, rows = {}, []
    for split,folder,n in (("original",OUT,20),("holdout",WORK,30)):
        subset = decode(folder,split,wrong[split])
        if len(subset)!=2*n:
            raise ValueError(split)
        data[split] = dict(report=digest(folder/"eval_report.json"),**summarize(subset))
        rows.extend(subset)
    data["combined"] = summarize(rows)
    (FOLDER/"summary.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    with (FOLDER/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
