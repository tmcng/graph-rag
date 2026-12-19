"""Evaluate fixed and learned policies without using answer labels to route at inference."""
import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np

from evaluation.context_study import paired_test, holm
from evaluation.mining import BASE, GRAPH, SEED, route, paired_answers
from evaluation.router import OUT, WORK, NEW, digest, predict, read


def fold_indices(pairs):
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for i,(a,_) in enumerate(pairs):
        groups[a["category"]].append(i)
    folds = [[] for _ in range(5)]
    for category in sorted(groups):
        for j,i in enumerate(rng.permutation(groups[category])):
            folds[j%5].append(int(i))
    return folds


def crossfit(pairs):
    predictions = {}
    for fold, ids in enumerate(fold_indices(pairs)):
        train = [pair for i,pair in enumerate(pairs) if i not in ids]
        estimates = predict(train, [pairs[i][0]["question"] for i in ids])
        for i,s in zip(ids,estimates):
            a = pairs[i][0]
            predictions[a["id"]] = dict(keyword=route(a["question"]), ridge=GRAPH if s>0 else BASE,
                                         predicted_gain=s, fold=fold+1)
    return predictions


def summarize(pairs, predictions):
    if set(predictions) != {a["id"] for a,b in pairs} or len(predictions)!=len(pairs):
        raise ValueError("Incomplete prediction set")
    details = []
    for a,b in pairs:
        rule = predictions[a["id"]]
        if rule["keyword"] not in (BASE, GRAPH) or rule["ridge"] not in (BASE, GRAPH):
            raise ValueError("Unknown method")
        details.append(dict(id=a["id"],question=a["question"],category=a["category"],**rule,
                            base=a["accuracy"],graph=b["accuracy"],actual_gain=b["accuracy"]-a["accuracy"],
                            base_tokens=a["total_tokens"],graph_tokens=b["total_tokens"]))
    ceiling = mean(max(a["accuracy"],b["accuracy"]) for a,b in pairs)
    strategies = []
    for name in (BASE,GRAPH,"keyword","ridge"):
        chosen = [pair[int(row.get(name,name)==GRAPH)] for pair,row in zip(pairs,details)]
        accuracy = mean(r["accuracy"] for r in chosen)
        latency = [r.get("latency_seconds") for r in chosen]
        strategies.append(dict(method=name, accuracy=accuracy, regret=ceiling-accuracy,
                               graph_queries=sum(r["system"]==GRAPH for r in chosen),
                               tokens=mean(r["total_tokens"] for r in chosen),
                               median_seconds=float(np.median(latency)) if None not in latency else None,
                               versus_rag=paired_test([r["accuracy"]-a["accuracy"] for r,(a,b) in zip(chosen,pairs)]),
                               versus_graph=paired_test([r["accuracy"]-b["accuracy"] for r,(a,b) in zip(chosen,pairs)])))
    holm([s[k] for s in strategies[2:] for k in ("versus_rag","versus_graph")])
    return dict(n=len(pairs), oracle=ceiling, methods=strategies,
                gain_mae=mean(abs(r["predicted_gain"]-r["actual_gain"]) for r in details),
                zero_gain_mae=mean(abs(r["actual_gain"]) for r in details), rows=details)


def validate_holdout(rows, protocol, questions):
    pairs = paired_answers(rows)
    index = {q["id"]:q for q in questions}
    if (len(pairs)!=30 or len(rows)!=60 or set(index)!=set(protocol["predictions"])
            or {a["id"] for a,b in pairs} != set(index)):
        raise ValueError("Incomplete holdout")
    for a,b in pairs:
        for r in (a,b):
            q = index[r["id"]]
            if (any(r[k]!=q[k] for k in ("question","category","evidences","source_titles","ground_truth"))
                or not r["strict_accuracy"] or r["judge_model"]!=protocol["model"]
                or r["model_name"].removeprefix("models/")!=protocol["model"]
                or not r["judged_by_llm"] or not r["total_tokens"]):
                raise ValueError(f"Inconsistent holdout row {r['id']}")
    return pairs


def main():
    source = OUT/"eval_report.json"
    train = paired_answers(read(source)["per_question"])
    if len(train)!=80:
        raise ValueError("Incomplete training data")
    results = {"original": dict(report=digest(source),**summarize(train,crossfit(train)))}
    path = WORK/"eval_report.json"
    if path.exists():
        protocol = read(WORK/"protocol.json")
        new = NEW/"nha_nguyen_30.json"
        if protocol["training"]!=digest(source) or protocol["questions"]!=digest(new):
            raise ValueError("Frozen samples changed")
        pairs = validate_holdout(read(path)["per_question"],protocol,read(new))
        for method,column in ((BASE,0),(GRAPH,1)):
            batch = read(WORK/f"{method}.json")
            if batch["run_info"]["protocol"] != digest(WORK/"protocol.json"):
                raise ValueError(f"Different protocol in {method}")
            answers = {r["id"]:r for r in batch["results"]}
            if len(answers)!=len(pairs) or len(batch["results"])!=len(answers):
                raise ValueError("Unmatched answers")
            for pair in pairs:
                row = pair[column]
                generated = answers[row["id"]]
                if (generated["question"]!=row["question"] or generated["answer"].strip()!=row["answer"]
                        or generated["token_usage"]["total_tokens"]!=row["total_tokens"]):
                    raise ValueError(f"Stale holdout scores for {method} {row['id']}")
        results["holdout"] = dict(report=digest(path),**summarize(pairs,protocol["predictions"]))
    (OUT/"policy_study.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (OUT/"policy_predictions.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=["split",*results["original"]["rows"][0]])
        writer.writeheader()
        for split,data in results.items():
            writer.writerows(dict(split=split,**row) for row in data["rows"])


if __name__ == "__main__":
    main()
