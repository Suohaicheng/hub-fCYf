"""L0/L1 基线（PPT 05）：编辑距离 / BM25 / TF-IDF，全部在 AFQMC val 上按同一口径评。

口径：分数越高越相似；在 val 上搜 101 个阈值取 weighted-F1 最优（与 BERT 路线一致），
同时报 F1(正例)、ACC、AUC。
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "v3_hardneg"))
from lib_v3 import find_threshold, load_jsonl

def norm(s): return re.sub(r"\s+", "", s)
def bigrams(s):
    s = norm(s)
    return [s[i:i+2] for i in range(len(s)-1)] or [s]

def levenshtein_sim(a, b):
    a, b = norm(a), norm(b)
    if not a and not b: return 1.0
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return 1.0 - prev[-1] / max(len(a), len(b), 1)

class BM25Pair:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
    def fit(self, docs):
        self.tok = [bigrams(d) for d in docs]
        self.dl = np.array([len(t) for t in self.tok], float)
        self.avgdl = self.dl.mean()
        df = {}
        for t in self.tok:
            for w in set(t): df[w] = df.get(w, 0) + 1
        n = len(docs)
        self.idf = {w: float(np.log(1 + (n - d + 0.5) / (d + 0.5))) for w, d in df.items()}
    def score(self, q, d):
        toks, dl = bigrams(q), len(bigrams(d))
        tf = {}
        for w in bigrams(d): tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in toks:
            if w not in tf or w not in self.idf: continue
            f = tf[w]
            s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

def evaluate(name, sims, labels, outdir):
    thr, _ = find_threshold(labels, sims)
    pred = (sims >= thr).astype(int)
    m = {"method": name, "n": int(len(labels)), "threshold": float(thr),
         "accuracy": float(accuracy_score(labels, pred)),
         "f1_weighted": float(f1_score(labels, pred, average="weighted", zero_division=0)),
         "f1_pos": float(f1_score(labels, pred, average="binary", zero_division=0)),
         "auc": float(roc_auc_score(labels, sims)),
         "majority_base": float(max(labels.mean(), 1 - labels.mean()))}
    print(f"{name:14s} thr={thr:.2f} ACC={m['accuracy']:.4f} F1w={m['f1_weighted']:.4f} F1pos={m['f1_pos']:.4f} AUC={m['auc']:.4f}")
    np.savez_compressed(Path(outdir) / f"sims_{name}.npz", sims=sims, labels=labels)
    return m

def main():
    out = ROOT / "experiments/v4/runs/baselines"
    out.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(ROOT / "data/afqmc/validation.jsonl")
    labels = np.array([int(r["label"]) for r in rows])
    res = []
    edi = np.array([levenshtein_sim(r["sentence1"], r["sentence2"]) for r in rows])
    res.append(evaluate("edit_distance", edi, labels, out))
    bm = BM25Pair(); bm.fit([r["sentence2"] for r in rows])
    bms = np.array([bm.score(r["sentence1"], r["sentence2"]) for r in rows])
    bms = bms / (bms.max() or 1.0)
    res.append(evaluate("bm25_pair", bms, labels, out))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2,2), min_df=1, sublinear_tf=True)
    A = vec.fit_transform([r["sentence1"] for r in rows] + [r["sentence2"] for r in rows])
    n = len(rows)
    tf = np.array([A[i].multiply(A[n+i]).sum() / (np.sqrt(A[i].multiply(A[i]).sum()) * np.sqrt(A[n+i].multiply(A[n+i]).sum()) + 1e-9)
                   for i in range(n)]).ravel()
    res.append(evaluate("tfidf_pair", tf.astype(float), labels, out))
    (out / "baselines.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
