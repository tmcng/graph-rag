"""Question-only routing. Fit on the historical benchmark before scoring new answers."""
import json
from collections import Counter
from hashlib import sha256

import numpy as np

from evaluation.metrics import tokenize_words
from evaluation.mining import BASE, GRAPH, paired_answers, route
from evaluation.retrieval_control import ROOT, OUT

NEW = ROOT / "data/holdout"
WORK = OUT / "holdout"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def terms(text):
    words = tokenize_words(text)
    return Counter(words + [a+" "+b for a,b in zip(words, words[1:])])


def predict(train, questions):
    """Ridge regression of graph minus baseline accuracy, dual form, alpha=1."""
    if not train:
        raise ValueError("Missing training pairs")
    documents = [terms(a["question"]) for a,_ in train]
    df = Counter(term for doc in documents for term in doc)
    vocab = sorted(df)
    idf = 1 + np.log((1+len(train))/(1+np.array([df[t] for t in vocab])))

    def transform(docs):
        matrix = np.array([[d[t] for t in vocab] for d in docs], dtype=float) * idf
        return matrix / np.maximum(1, np.linalg.norm(matrix, axis=1, keepdims=True))

    x = transform(documents)
    test = transform([terms(q) for q in questions])
    y = np.array([b["accuracy"]-a["accuracy"] for a,b in train])
    center = x.mean(axis=0)
    x -= center
    weights = np.linalg.solve(x @ x.T + np.eye(len(y)), y-y.mean())
    return (y.mean() + (test-center) @ x.T @ weights).tolist()


def freeze():
    source = OUT / "eval_report.json"
    train = paired_answers(read(source)["per_question"])
    path = NEW / "nha_nguyen_30.json"
    new = read(path)
    routes = read(NEW / "routes.json")
    if len(train) != 80 or len(new) != 30 or len(routes) != 30:
        raise ValueError("Unexpected sample size")
    old = {a["id"] for a,_ in train}
    old_text = {tuple(tokenize_words(a["question"])) for a,_ in train}
    if len({q["id"] for q in new}) != 30 or any(
            q["id"] in old or tuple(tokenize_words(q["question"])) in old_text or
            routes[q["id"]] != route(q["question"]) for q in new):
        raise ValueError("Holdout overlap or keyword rule changed")
    scores = predict(train, [q["question"] for q in new])
    manifest = dict(training=digest(source), questions=digest(path),
                    model="gemini-3.5-flash-lite", primary="keyword - rag_rerank",
                    predictions={q["id"]: dict(keyword=routes[q["id"]], ridge=GRAPH if s>0 else BASE,
                                               predicted_gain=round(s,8)) for q,s in zip(new,scores)})
    WORK.mkdir(parents=True, exist_ok=True)
    file = WORK / "protocol.json"
    if file.exists():
        if read(file) != manifest:
            raise ValueError("The frozen protocol differs. Use a separate experiment.")
    else:
        if list(WORK.glob("*.json")):
            raise ValueError("Cannot freeze after collecting answers")
        file.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(Counter(p["ridge"] for p in freeze()["predictions"].values()))
