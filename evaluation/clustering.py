"""Offline document clustering. No index edits, API calls or label-based tuning."""
import csv
import json
import re
import unicodedata
from collections import Counter
from itertools import combinations

import numpy as np

from evaluation.context_study import CORPUS
from evaluation.evaluate import load_benchmark_questions
from evaluation.metrics import normalize_text
from evaluation.router import NEW, OUT, ROOT, read, digest

SEED = 42


def prepare(docs):
    if any(not str(d.get(k) or "").strip() for d in docs for k in ("id","title","content")):
        raise ValueError("Missing ID, title or content")
    audit, texts = [], []
    for d in docs:
        original = d["content"]
        text = normalize_text(original)
        texts.append(text)
        audit.append(dict(id=d["id"], title=d["title"], raw_chars=len(original), clean_chars=len(text),
                          tokens=len(text.split()), whitespace_runs=len(re.findall(r"\s{2,}", original)),
                          nfc_changed=original!=unicodedata.normalize("NFC",original)))
    for values in ([d["id"] for d in docs], [normalize_text(d["title"]) for d in docs], texts):
        if not all(values) or len(set(values)) != len(values):
            raise ValueError("Empty or duplicate normalized document, ID or title")
    return texts, audit


def coordinates(matrix):
    """Factor the document Gram matrix to preserve Euclidean distances in <= n dimensions."""
    gram = (matrix @ matrix.T).toarray()
    values, vectors = np.linalg.eigh(gram)
    return vectors * np.sqrt(np.maximum(values,0))


def fit(x, method, param):
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    if method == "KMeans":
        model = KMeans(n_clusters=param,n_init=20,random_state=SEED)
    elif method == "Ward":
        model = AgglomerativeClustering(n_clusters=param,linkage="ward")
    else:
        model = DBSCAN(eps=param,min_samples=3)
    return model.fit_predict(x), getattr(model, "inertia_", None)


def evaluate(x, method, param):
    from sklearn.metrics import davies_bouldin_score, silhouette_score
    labels, inertia = fit(x,method,param)
    mask = labels >= 0
    sizes = Counter(labels[mask])
    valid = 2 <= len(sizes) < mask.sum()
    return dict(method=method, param=param, k=len(sizes), noise=int((~mask).sum()),
                smallest=min(sizes.values(),default=0), largest=max(sizes.values(),default=0),
                silhouette=float(silhouette_score(x[mask],labels[mask])) if valid else None,
                db=float(davies_bouldin_score(x[mask],labels[mask])) if valid else None,
                inertia=inertia, labels=labels.tolist())


def stability(x, run):
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(20):
        ids = np.sort(rng.choice(len(x),size=int(.8*len(x)),replace=False))
        labels,_ = fit(x[ids],run["method"],run["param"])
        scores.append(adjusted_rand_score(np.array(run["labels"])[ids],labels))
    return float(np.mean(scores))


def source_check(titles, labels, questions):
    """Only inspect source labels after selecting a partition."""
    idx = {title:i for i,title in enumerate(titles)}
    groups = [[(idx[a],idx[b]) for a,b in combinations(sorted(set(q["source_titles"])),2)]
              for q in questions if len(set(q["source_titles"]))>=2]
    if not groups:
        return None
    weights = np.zeros((len(titles),len(titles)))
    for group in groups:
        for i,j in group:
            weights[i,j] += 1/(len(groups)*len(group))
    i,j = np.nonzero(weights)
    def score(y):
        return float(weights[i,j] @ (y[i]==y[j]))
    rng = np.random.default_rng(SEED)
    actual = score(np.array(labels))
    null = np.array([score(rng.permutation(labels)) for _ in range(5000)])
    return dict(n=len(groups), same=actual, random=float(null.mean()),
                p=float((1+(null>=actual-1e-12).sum())/(1+len(null))))


def run():
    import sklearn
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import pairwise_distances

    docs = read(CORPUS)
    texts,audit = prepare(docs)
    titles = [d["title"] for d in docs]
    vocab = TfidfVectorizer(tokenizer=str.split, token_pattern=None, ngram_range=(1,2),
                            sublinear_tf=True, min_df=2, max_df=.85, norm="l2")
    matrix = vocab.fit_transform(texts)
    if np.any(matrix.getnnz(axis=1)==0):
        raise ValueError("Empty document after filtering")
    features = vocab.get_feature_names_out()
    frequencies = Counter()
    for text in texts:
        words = text.split()
        frequencies.update(set(words) | {a+" "+b for a,b in zip(words,words[1:])})
    x = coordinates(matrix)
    pca = PCA(n_components=2,svd_solver="full")
    xy = pca.fit_transform(x)
    runs = [evaluate(x,m,k) for m in ("KMeans","Ward") for k in range(2,11)]
    distances = pairwise_distances(x)
    second = np.sort(distances,axis=1)[:,2]
    for eps in np.unique(np.quantile(second,[.1,.25,.5,.75,.9])):
        runs.append(evaluate(x,"DBSCAN",float(eps)))
    # Pick among complete partitions with at least 3 articles per cluster.
    eligible = [r for r in runs if not r["noise"] and r["smallest"]>=3 and r["silhouette"] is not None]
    best = max(eligible,key=lambda r:r["silhouette"])
    for method in ("KMeans","Ward","DBSCAN"):
        subset = [r for r in eligible if r["method"]==method]
        if subset:
            winner = max(subset,key=lambda r:r["silhouette"])
            winner["ari"] = stability(x,winner)
    labels = np.array(best["labels"])
    clusters = []
    for c in sorted(set(labels)):
        members = np.where(labels==c)[0]
        contrast = matrix[members].mean(axis=0)-matrix[labels!=c].mean(axis=0)
        terms = features[np.argsort(-np.asarray(contrast).ravel())[:8]].tolist()
        center = x[members].mean(axis=0)
        nearest = members[np.argmin(np.linalg.norm(x[members]-center,axis=1))]
        clusters.append(dict(cluster=int(c),size=len(members),example=titles[nearest],terms=terms))
    for row,label,(a,b) in zip(audit,labels,xy):
        row.update(cluster=int(label),pc1=float(a),pc2=float(b))
    result = dict(corpus=digest(CORPUS),seed=SEED,sklearn=sklearn.__version__,
                  before=len(frequencies), rare=sum(n==1 for n in frequencies.values()),
                  common=sum(n>.85*len(docs) for n in frequencies.values()),after=len(features),
                  variance=pca.explained_variance_ratio_.tolist(),selected=runs.index(best),
                  runs=runs,clusters=clusters,articles=audit,
                  source_check={"original":source_check(titles,labels,load_benchmark_questions(ROOT/"data")),
                                "holdout":source_check(titles,labels,read(NEW/"nha_nguyen_30.json"))})
    (OUT/"clustering.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (OUT/"article_audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=audit[0])
        writer.writeheader()
        writer.writerows(audit)


if __name__=="__main__":
    from threadpoolctl import threadpool_limits
    import sklearn.cluster
    with threadpool_limits(limits=1):
        run()
