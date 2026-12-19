"""Offline checks on matched outputs. Run with python -m evaluation.validation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from evaluation.mining import BASE, GRAPH, SEED, DRAWS, paired_answers, interval, route, describe
from evaluation.retrieval_control import OUT


def agreement(scores):
    """Quadratic weighted kappa on the actual numeric score scale."""
    x, y = zip(*scores)
    observed = mean((a-b)**2 for a,b in scores)
    expected = mean((a-b)**2 for a in x for b in y)
    return dict(n=len(scores), exact=sum(a == b for a,b in scores),
                mae=mean(abs(a-b) for a,b in scores), first=mean(x), second=mean(y),
                quadratic_kappa=1-observed/expected if expected else None)


def checked(rows):
    pairs = paired_answers(rows)
    if not pairs or len(pairs)*2 != len(rows):
        raise ValueError("Incomplete score pairs")
    return pairs


def compare(old, new):
    def index(rows):
        return {(r["system"], r["id"]): r for pair in checked(rows) for r in pair}
    left, right = index(old), index(new)
    if left.keys() != right.keys():
        raise ValueError("Different samples")
    for key, row in left.items():
        if any(row[k] != right[key][k] for k in
               ("question", "ground_truth", "answer", "category", "contexts", "evidences")):
            raise ValueError(f"Different judge inputs at {key}")
    return {method: agreement([(r["accuracy"], right[key]["accuracy"])
                               for key,r in left.items() if method in ("all", key[0])])
            for method in ("all", BASE, GRAPH)}


def routing(rows):
    pairs = checked(rows)
    choices = [int(route(a["question"]) == GRAPH) for a,b in pairs]
    results = {}
    for i, method in enumerate((BASE, GRAPH)):
        diff = [pair[c]["accuracy"] - pair[i]["accuracy"] for pair,c in zip(pairs, choices)]
        low, high = interval(diff)
        results[method] = dict(delta=mean(diff), low=low, high=high)
    return dict(n=len(pairs), graph_queries=sum(choices),
                accuracy=mean(pair[c]["accuracy"] for pair,c in zip(pairs, choices)),
                adaptive_minus=results)


def reviews(path, rows, folder=OUT):
    def read(file):
        with file.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    template = read(folder / "review_template.csv")
    key = {r["ID"]: r for r in read(folder / "review_key.csv")}
    answers = {(r["id"],r["system"]): r for r in rows}
    sheet = read(path)
    by_id = {r["ID"]: r for r in sheet}
    if len(by_id) != len(sheet) or by_id.keys() != key.keys() or len(template) != len(key):
        raise ValueError("Missing or duplicate review IDs")
    scores = []
    for t in template:
        q = t["ID"]
        r = by_id[q]
        if any(t[k] != r[k] for k in ("Câu hỏi","Đáp án","Bằng chứng","A","B","Nhóm")):
            raise ValueError(f"Modified review item {q}")
        for side in "AB":
            ref = answers[q,key[q][side]]
            if ref["answer"] != r[side] or ref["question"] != r["Câu hỏi"]:
                raise ValueError(f"Stale review key at {q}")
            score = float(r["Điểm "+side].replace(",", "."))
            if score not in (0,1) and not (score == .5 and ref["category"] != "unanswerable"):
                raise ValueError(f"Invalid score at {q}")
            scores.append((score, ref["accuracy"]))
    return scores


def controlled(report, original):
    """Require a complete rerun on the same benchmark before comparing scores."""
    rows = report["per_question"]
    pairs = checked(rows)
    def identities(items):
        return {(r["system"],r["id"]): (r["question"], r["ground_truth"], r["category"],
                                         r["evidences"], r["source_titles"]) for r in items}
    if identities(rows) != identities(original):
        raise ValueError("Different benchmark questions or reference data")
    models = {r["model_name"].removeprefix("models/") for r in rows}
    judges = {r["judge_model"] for r in rows}
    if len(models) != 1 or len(judges) != 1 or not all(r["judged_by_llm"] for r in rows):
        raise ValueError("Mixed generator or judge")
    categories = sorted({a["category"] for a,b in pairs})
    source = {(r["system"],r["id"]): r["contexts"] for r in original}
    contexts = {}
    for method in (BASE,GRAPH):
        group = [r for r in rows if r["system"] == method]
        previous = [source[method,r["id"]] for r in group]
        current = [r["contexts"] for r in group]
        contexts[method] = dict(original_chars=mean(sum(map(len,c)) for c in previous),
                                paired_chars=mean(sum(map(len,c)) for c in current),
                                unchanged=sum(a == b for a,b in zip(previous,current)))
    return dict(generator=models.pop(), judge=judges.pop(), contexts=contexts, overall=describe(pairs,"all"),
                categories=[describe([(a,b) for a,b in pairs if a["category"] == name], name)
                            for name in categories], routing=routing(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviews", nargs=2, type=Path, metavar=("FIRST","SECOND"))
    parser.add_argument("--controlled", type=Path, help="Completed same-model eval_report_paired.json")
    parser.add_argument("--holdout-reviews", nargs=2, type=Path, metavar=("FIRST","SECOND"))
    args = parser.parse_args()
    if args.holdout_reviews:
        folder = OUT / "holdout"
        first, second = args.holdout_reviews
        if first.samefile(second):
            raise ValueError("Two independent review sheets required")
        rows = json.loads((folder/"eval_report.json").read_text(encoding="utf-8"))["per_question"]
        a,b = [reviews(path, rows, folder) for path in (first,second)]
        metrics = dict(between=agreement([(x,y) for (x,_),(y,_) in zip(a,b)]),
                       first_vs_current=agreement(a), second_vs_current=agreement(b))
        (folder/"review_validation.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
        return
    result = {"seed": SEED, "draws": DRAWS, "reports": {}, "routing": {}}
    runs = []
    for name in ("eval_report_20261218_060016_599177.json", "eval_report.json"):
        raw = (OUT / name).read_bytes()
        rows = json.loads(raw)["per_question"]
        models = {r["judge_model"] for r in rows}
        if len(models) != 1 or not all(r["judged_by_llm"] for r in rows) or len(rows) != 160:
            raise ValueError(f"Missing or mixed judge scores in {name}")
        result["reports"][name] = dict(sha256=hashlib.sha256(raw).hexdigest(), judge=models.pop())
        result["routing"][name] = routing(rows)
        runs.append(rows)
    result["agreement"] = compare(*runs)
    default_report = OUT / "paired_gemini-3.5-flash-lite" / "eval_report_paired.json"
    if args.controlled or default_report.exists():
        raw = (args.controlled or default_report).read_bytes()
        result["controlled"] = controlled(json.loads(raw), runs[1])
        result["controlled"]["sha256"] = hashlib.sha256(raw).hexdigest()
        strict = default_report.parent / "strict" / default_report.name
        if not args.controlled and strict.exists():
            strict_raw = strict.read_bytes()
            report = json.loads(strict_raw)
            rows = report["per_question"]
            if not all(r.get("strict_accuracy") and type(r.get("refusal_only")) is bool for r in rows):
                raise ValueError("Missing strict refusal labels")
            first = json.loads(raw)["per_question"]
            scores = {(r["system"], r["id"]): r["accuracy"] for r in first}
            audit = controlled(report, runs[1])
            audit["sha256"] = hashlib.sha256(strict_raw).hexdigest()
            audit["agreement_with_first_pass"] = compare(first, rows)
            audit["refusals"] = {}
            for method in (BASE,GRAPH):
                rejected = [r for r in rows if r["system"] == method and r["refusal_only"]
                            and r["category"] != "unanswerable"]
                if any(r["accuracy"] or r["evidence_coverage"] for r in rejected):
                    raise ValueError("Incorrect refusal score")
                audit["refusals"][method] = dict(n=len(rejected), previously_credited=[
                    r["id"] for r in rejected if scores[method,r["id"]] > 0])
            result["controlled_strict"] = audit
            with (strict.parent / "review_refusals.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["ID", "Hệ thống", "Câu hỏi", "Đáp án chuẩn", "Trả lời",
                                 "Điểm lần đầu", "Điểm kiểm tra"])
                for r in sorted(rows, key=lambda row: -len(row["answer"])):
                    if r["refusal_only"] and r["category"] != "unanswerable":
                        writer.writerow([r["id"],r["system"],r["question"],r["ground_truth"],
                                         r["answer"],scores[r["system"],r["id"]],r["accuracy"]])
    if args.reviews:
        if args.reviews[0].samefile(args.reviews[1]):
            raise ValueError("Two independent review sheets required")
        a,b = [reviews(path, runs[1]) for path in args.reviews]
        result["reviews"] = dict(between=agreement([(x,y) for (x,_),(y,_) in zip(a,b)]),
                                 first_vs_current=agreement(a), second_vs_current=agreement(b))
    output = OUT / ("review_validation.json" if args.reviews else "validation.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
