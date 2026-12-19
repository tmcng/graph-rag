"""Counterfactual passage selection on saved retrievals, without generation or gold input."""
import csv
import json
from collections import Counter
from math import log
from statistics import mean

import numpy as np

from evaluation.metrics import normalize_text, tokenize_words
from evaluation.mining import BASE, GRAPH, SEED, DRAWS, interval
from evaluation.router import ROOT, OUT, NEW, WORK, read, digest

CORPUS = ROOT/"data/corpus_nha_nguyen/wiki_nha_nguyen.json"
WIDTHS = (120, 300, 600, 1200, 2400, 4800)
ORIGINAL = {BASE:ROOT/"artifacts/rag_baseline/batch_results_rerank.json",
            GRAPH:ROOT/"artifacts/graph_rag/lightrag_results.json"}


def grams(words, n=5):
    return set(zip(*(words[i:] for i in range(n))))


def inverse_document_frequency(corpus):
    counts = Counter(t for article in corpus for t in set(tokenize_words(article["content"])))
    return {t:log((len(corpus)+1)/(v+.5)) for t,v in counts.items()}


def best_window(text, width, query, idf):
    """One contiguous window per passage. Tie-break by earliest offset."""
    if width <= 0:
        raise ValueError("Expected positive width")
    if len(text) <= width:
        return text
    terms = sorted(set(tokenize_words(query)) & idf.keys())
    def score(start):
        counts = Counter(tokenize_words(text[start:start+width]))
        # Equal character length. BM25 term saturation k1=1.2 without length normalization.
        return sum(idf[t]*2.2*counts[t]/(1.2+counts[t]) for t in terms)

    last = len(text)-width
    offsets = list(range(0,last,max(1,width//2))) + [last]
    start = max(offsets, key=score)
    return text[start:start+width]


def score(chunks, evidence, negatives=()):
    tokens = [tokenize_words(c) for c in chunks]
    bag = {w for words in tokens for w in words}
    spans = {g for words in tokens for g in grams(words)}
    def coverage(gold):
        words,phrases = zip(*gold)
        return (mean(len(g&spans)/len(g) for g in phrases),
                mean(float(len(w&bag)/len(w)>=.65) for w in words))
    phrase, lexical = coverage(evidence)
    other = [coverage(ev) for ev in negatives]
    return dict(chars=sum(map(len,chunks)), phrase=phrase, lexical=lexical,
                placebo_phrase=mean(x for x,y in other) if other else None,
                placebo_lexical=mean(y for x,y in other) if other else None)


def paired_test(differences):
    """Paired bootstrap and two-sided Monte Carlo sign flips under exchangeability."""
    d = np.asarray(differences, dtype=float)
    if d.ndim != 1 or len(d)<2 or not np.isfinite(d).all():
        raise ValueError("Expected finite paired differences for at least two questions")
    lo, hi = interval(d)
    rng = np.random.default_rng(SEED)
    null = (rng.choice([-1,1], (DRAWS,len(d)))*d).mean(axis=1)
    p = (1+int(np.sum(np.abs(null)>=abs(d.mean())-1e-12)))/(DRAWS+1)
    return dict(n=len(d), delta=float(d.mean()), low=lo, high=hi, p=p,
                better=int((d>1e-12).sum()), worse=int((d< -1e-12).sum()))


def holm(records):
    ordered = sorted(records, key=lambda r:r["p"])
    running = 0
    for i,r in enumerate(ordered):
        running = max(running, min(1,(len(records)-i)*r["p"]))
        r["p_holm"] = running


def audit(questions, corpus):
    texts = {normalize_text(r["title"]): normalize_text(r["content"]) for r in corpus}
    positions = []
    for q in questions:
        for e in q["evidences"]:
            needle = normalize_text(e)
            matches = [texts[normalize_text(t)].find(needle) for t in q["source_titles"]]
            found = [m for m in matches if m >= 0]
            positions.append(min(found) if found else -1)
    return dict(n=len(questions), evidence=len(positions), lead=positions.count(0),
                missing=positions.count(-1), median_offset=float(np.median([p for p in positions if p>=0])),
                mean_words=mean(len(tokenize_words(q["question"])) for q in questions))


def trace_evidence(q, chunks, sources):
    """Locate each reference quote, allowing matches in any of its cited articles."""
    titles = [normalize_text(c.get("title") or c["metadata"]["title"]) for c in chunks]
    all_text = [normalize_text(c["text"]) for c in chunks]
    prefix = [normalize_text(c["text"][:600]) for c in chunks[:5]]
    for number,evidence in enumerate(q["evidences"],1):
        text = normalize_text(evidence)
        offsets = {normalize_text(t):sources[normalize_text(t)].find(text) for t in q["source_titles"]}
        matched = {t for t,offset in offsets.items() if offset>=0}
        if not matched:
            stage = "unmapped"
        elif any(text in c for c in prefix):
            stage = "retained"
        elif any(text in c for c in all_text[:5]):
            stage = "clipped"
        elif any(text in c for c in all_text[5:]):
            stage = "after_top5"
        elif matched.intersection(titles):
            stage = "other_passage"
        else:
            stage = "no_source"
        yield dict(id=q["id"],number=number,offset=min((offsets[t] for t in matched),default=-1),
                   stage=stage,source=" | ".join(sorted(matched)), evidence=evidence)


def analyze_split(questions, paths, idf):
    rows = []
    tests = []
    curves = []
    gold = {}
    for q in questions:
        if q["category"] == "unanswerable":
            continue
        ev = [tokenize_words(e) for e in q["evidences"]]
        if not ev or any(len(e)<5 for e in ev):
            raise ValueError("Expected nonempty evidence with at least five tokens")
        gold[q["id"]] = [(set(e),grams(e)) for e in ev]
    for method,path in paths.items():
        raw = read(path)["results"]
        index = {r["id"]:r for r in raw}
        if len(index)!=len(raw) or set(index)!={q["id"] for q in questions}:
            raise ValueError(f"Incomplete or duplicate IDs in {path}")
        for q in questions:
            r = index[q["id"]]
            if r["question"]!=q["question"] or r["status"]!="ok":
                raise ValueError(q["id"])
            if q["category"]=="unanswerable":
                continue
            ev = gold[q["id"]]
            negatives = [gold[t["id"]] for t in questions
                         if t["category"]==q["category"] and t["id"]!=q["id"]]
            chunks = [c["text"] for c in r["retrieved_chunks"][:5]]
            for width in WIDTHS:
                prefix = [c[:width] for c in chunks]
                ranked = [best_window(c,width,q["question"],idf) for c in chunks]
                for policy, selected in (("prefix",prefix),("window",ranked)):
                    rows.append(dict(id=q["id"], category=q["category"], method=method,
                                     width=width, policy=policy, **score(selected,ev,negatives)))
            rows.append(dict(id=q["id"], category=q["category"], method=method,
                             width=0, policy="full", **score(chunks,ev,negatives)))
        for width in (*WIDTHS,0):
            matching = [r for r in rows if r["method"]==method and r["width"]==width]
            for policy in (("prefix","window") if width else ("full",)):
                group = [r for r in matching if r["policy"]==policy]
                curves.append(dict(method=method,width=width,policy=policy,n=len(group),
                                   **{k:mean(r[k] for r in group) for k in ("chars","phrase","lexical","placebo_phrase","placebo_lexical")}))
            if width==600:
                by_id = {(r["id"],r["policy"]):r for r in matching}
                ds = [r["phrase"]-by_id[r["id"],"prefix"]["phrase"] for r in matching if r["policy"]=="window"]
                tests.append(dict(method=method, **paired_test(ds)))
    return curves,tests,rows


def main():
    from evaluation.evaluate import load_benchmark_questions
    corpus = read(CORPUS)
    idf = inverse_document_frequency(corpus)
    study = dict(seed=SEED,draws=DRAWS,corpus=digest(CORPUS),splits={})
    details, traces = [], []
    sources = {normalize_text(d["title"]):normalize_text(d["content"]) for d in corpus}
    inputs = [("original",load_benchmark_questions(ROOT/"data"),ORIGINAL)]
    if (WORK/"eval_report.json").exists():
        inputs.append(("holdout",read(NEW/"nha_nguyen_30.json"),{k:WORK/f"{k}.json" for k in ORIGINAL}))
    for name,qs,paths in inputs:
        curves, tests, rows = analyze_split(qs,paths,idf)
        study["splits"][name] = dict(audit=audit(qs,corpus), curves=curves, tests=tests,
                                    inputs={k:digest(p) for k,p in paths.items()})
        details.extend(dict(split=name,**row) for row in rows)
        study["splits"][name]["stages"] = {}
        for method,path in paths.items():
            index = {r["id"]:r["retrieved_chunks"] for r in read(path)["results"]}
            cases = [dict(split=name,method=method,**case) for q in qs
                     for case in trace_evidence(q,index[q["id"]],sources)]
            traces.extend(cases)
            study["splits"][name]["stages"][method] = {
                label:dict(Counter(r["stage"] for r in cases if condition(r["offset"])))
                for label,condition in [("all",lambda n:True),("lead",lambda n:n==0),("body",lambda n:n>0)]}
    with (OUT/"evidence_trace.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=traces[0])
        writer.writeheader()
        writer.writerows(traces)
    holm([test for s in study["splits"].values() for test in s["tests"]])
    (OUT/"context_study.json").write_text(json.dumps(study,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (OUT/"context_study.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)


if __name__ == "__main__":
    main()
