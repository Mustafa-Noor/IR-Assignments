"""Week 9 — Neural IR: hybrid lexical-semantic scoring and a neural ranking model (lecture notes §1.2, §3, §4).

Hybrid (the Week 9 task: "combines lexical and semantic scores"):

    score(q, d) = α · BM25'(q, d) + (1 − α) · cos'(q, d)        ' = scaled to [0, 1] over the candidates

Neural ranker (§3.1–3.2). For each query-document pair a feature vector X goes into a small network:

    H = ReLU(W₁ X + b₁)          s(Q, D) = W₂ H + b₂

X holds the features §3.1 lists: keyword overlap, TF-IDF, BM25, field BM25, embedding cosine and document length.
The network is trained pairwise (§4.1): for a relevant document p and a non-relevant one n of the same query,
it lowers the RankNet loss log(1 + e^−(s_p − s_n)), so relevant documents learn to score higher.

Training uses only the dev queries, with relevance labels from the dev events; test queries are never seen.
At search time the network re-ranks the hybrid's top 100.
"""
import hashlib
import json

import numpy as np

from combined.fast.rankers import top
from week5.metrics import average_precision

FEATURES = ["Keyword overlap", "TF-IDF", "BM25", "Field BM25", "Embedding cosine", "Length |d|/avg"]
RERANK = 100


def cache_path(rankers, name, params, suffix):
    """Where a model fitted on dev queries is saved. The name carries the BM25 settings it was fitted with."""
    key = json.dumps({k: params[k] for k in ("k1", "b", "weights")}, sort_keys=True)
    return rankers.c.folder / f"{name}_{rankers.track}_{hashlib.md5(key.encode()).hexdigest()[:8]}{suffix}"


def minmax(values, mask):
    """Scale the scores of the candidates to [0, 1]; everything else is 0."""
    out = np.zeros(len(values))
    if mask.any():
        v = values[mask]
        lo, hi = v.min(), v.max()
        out[mask] = (v - lo) / (hi - lo) if hi > lo else 1.0
    return out


def mean_ap(rankings, queries):
    return float(np.mean([average_precision(r.tolist(), q["relevant"]) for r, q in zip(rankings, queries)]))


class Hybrid:
    ALPHAS = [round(a * 0.1, 1) for a in range(11)]

    def __init__(self, rankers, emb, params, dev):
        self.r, self.emb, self.k1, self.b = rankers, emb, params["k1"], params["b"]
        path = cache_path(rankers, "hybrid", params, ".json")
        if not path.exists():
            sweep = {str(a): mean_ap([self.rank(q["text"], alpha=a) for q in dev], dev) for a in self.ALPHAS}
            path.write_text(json.dumps({"alpha": float(max(sweep, key=sweep.get)), "sweep": sweep}, indent=1))
        saved = json.loads(path.read_text())
        self.alpha, self.sweep = saved["alpha"], saved["sweep"]

    def parts(self, query):
        """(BM25', cos', candidates): BM25 matches plus the 1,000 nearest documents by embedding."""
        bm25, hit = self.r.bm25_scores(query, self.k1, self.b)
        cos = self.emb.scores(query)
        candidates = hit.copy()
        candidates[top(cos, cos > 0, 1000)] = True
        return minmax(bm25, candidates), minmax(cos, candidates), candidates

    def scores(self, query, alpha=None):
        lexical, semantic, candidates = self.parts(query)
        a = self.alpha if alpha is None else alpha
        return a * lexical + (1 - a) * semantic, candidates

    def rank(self, query, depth=1000, alpha=None):
        s, candidates = self.scores(query, alpha)
        return top(s, candidates, depth)


def features(rankers, emb, params, query, docs):
    """X for each document: one row per document, one column per FEATURES entry, lexical scores scaled per query."""
    docs = np.asarray(docs, np.int64)
    k1, b = params["k1"], params["b"]

    def scaled(values):
        v = values[docs]
        return v / v.max() if v.max() > 0 else v

    return np.column_stack([
        rankers.coverage(query)[docs],
        scaled(rankers.weighted_sum_scores(query)[0]),
        scaled(rankers.bm25_scores(query, k1, b)[0]),
        scaled(rankers.field_bm25_scores(query, params["weights"], k1, b)[0]),
        emb.scores(query)[docs],
        rankers.index.doc_len[docs] / rankers.index.avg_len,
    ])


def linear_score(X, W, b):
    """s = W X + b: the output layer, and the whole model of the notes' worked example (§3.3)."""
    return np.asarray(X) @ np.asarray(W) + b


class MLP:
    """One hidden layer: H = ReLU(W₁X + b₁), s = W₂H + b₂. Inputs are standardized with the training mean and spread."""

    def __init__(self, n_in, hidden=16, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(1 / hidden), hidden)
        self.b2 = 0.0
        self.mean, self.std = np.zeros(n_in), np.ones(n_in)

    def hidden(self, X):
        return np.maximum(0, ((X - self.mean) / self.std) @ self.W1 + self.b1)

    def score(self, X):
        return linear_score(self.hidden(X), self.W2, self.b2)

    def train_pairwise(self, X, pairs, epochs=400, lr=0.01):
        """Full-batch Adam on the RankNet loss over (positive row, negative row) pairs. Returns the loss curve."""
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-9
        Z = (X - self.mean) / self.std
        p, n = pairs[:, 0], pairs[:, 1]
        params = [self.W1, self.b1, self.W2]
        m = [np.zeros_like(w) for w in params] + [0.0]
        v = [np.zeros_like(w) for w in params] + [0.0]
        curve = []
        for step in range(1, epochs + 1):
            pre = Z @ self.W1 + self.b1
            H = np.maximum(0, pre)
            s = H @ self.W2 + self.b2
            diff = s[p] - s[n]
            loss = np.logaddexp(0, -diff).mean()
            g_diff = -1 / (1 + np.exp(diff)) / len(pairs)            # d loss / d (s_p − s_n)
            g_s = np.bincount(p, g_diff, len(s)) - np.bincount(n, g_diff, len(s))
            g_W2, g_b2 = H.T @ g_s, g_s.sum()
            g_pre = np.outer(g_s, self.W2) * (pre > 0)
            grads = [Z.T @ g_pre, g_pre.sum(axis=0), g_W2, g_b2]
            for i, g in enumerate(grads):                              # Adam
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                update = lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
                if i < 3:
                    params[i] -= update
                else:
                    self.b2 -= update
            if step % 20 == 0:
                curve.append(round(float(loss), 4))
        return curve

    def save(self, path, info):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, mean=self.mean, std=self.std,
                 info=json.dumps(info))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        net = cls(z["W1"].shape[0], z["W1"].shape[1])
        net.W1, net.b1, net.W2, net.b2, net.mean, net.std = z["W1"], z["b1"], z["W2"], float(z["b2"]), z["mean"], z["std"]
        return net, json.loads(str(z["info"]))


class NeuralRanker:
    """The hybrid finds candidates; the network re-orders its top 100."""

    def __init__(self, hybrid, params, dev, negatives=30, seed=0):
        self.hybrid, self.r, self.emb, self.params = hybrid, hybrid.r, hybrid.emb, params
        path = cache_path(self.r, "neural", params, ".npz")
        if not path.exists():
            self.fit(path, dev, negatives, seed)
        self.net, self.info = MLP.load(path)

    def fit(self, path, dev, negatives, seed):
        rng = np.random.default_rng(seed)
        rows, pairs, start = [], [], 0
        for q in dev:
            docs = self.hybrid.rank(q["text"], RERANK)
            if not len(docs):
                continue
            rows.append(features(self.r, self.emb, self.params, q["text"], docs))
            rel = np.array([d in q["relevant"] for d in docs.tolist()])
            pos, neg = np.flatnonzero(rel), np.flatnonzero(~rel)
            for i in pos:
                for j in rng.choice(neg, min(negatives, len(neg)), replace=False):
                    pairs.append((start + i, start + j))
            start += len(docs)
        X, pairs = np.vstack(rows), np.array(pairs)
        net = MLP(X.shape[1])
        curve = net.train_pairwise(X, pairs)
        net.save(path, {"queries": len(dev), "rows": int(len(X)), "pairs": int(len(pairs)), "hidden": net.W1.shape[1],
                        "features": FEATURES, "loss": curve})

    def rank(self, query, depth=1000):
        first = self.hybrid.rank(query, max(depth, RERANK))
        head = first[:RERANK]
        if not len(head):
            return first
        s = self.net.score(features(self.r, self.emb, self.params, query, head))
        order = np.lexsort((head, -s))
        return np.r_[head[order], first[RERANK:]][:depth]
