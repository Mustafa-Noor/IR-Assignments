"""Week 13 — Fusing retrieval scores (lecture notes §1, §3).

Four models from four weeks each answer the query, and their evidence is fused into one ranking:

    B = BM25 (Week 4, lexical)          F = Field BM25 (Week 4, structure)
    I = Inference network (Week 10)     S = Word embeddings (Week 9, semantic)

Weighted score fusion (§3):
    FinalScore = αB + βF + γI + δS,     α + β + γ + δ = 1,     each score scaled to [0, 1] over the candidates
The notes' example uses freshness and authority; SODA dialogues have neither (no dates, no sources), so those two
slots hold the structure and inference evidence the collection does have. The weights are chosen on dev queries
by trying every split in steps of 0.1 (286 of them).

Reciprocal rank fusion (§3.2), with no weights to tune:
    RRF(d) = Σ_m 1 / (60 + rank_m(d))
"""
import itertools
import json

import numpy as np

from combined.fast.rankers import top
from week9.neural import cache_path, mean_ap, minmax

SOURCES = ["BM25", "Field BM25", "Inference network", "Word embeddings"]
RRF_K = 60
DEPTH = 1000


def weighted_sum(scores, weights):
    """Σ w_i · score_i: the notes' FinalScore = αB + βS + γF + δA, and Week 10's weighted evidence."""
    return float(np.dot(weights, scores))


def simplex(step=0.1, n=4):
    """Every weight vector with n parts in multiples of step that add up to 1."""
    units = round(1 / step)
    return [tuple(round(c * step, 2) for c in combo) for combo in itertools.product(range(units + 1), repeat=n)
            if sum(combo) == units]


class Sources:
    """The four models' scores for one query, computed once and shared by both fusion methods."""

    def __init__(self, rankers, inference, emb, params):
        self.r, self.inference, self.emb, self.p = rankers, inference, emb, params

    def raw(self, query, boolean):
        """{source: (scores for every document, documents it retrieves)}"""
        bm25 = self.r.bm25_scores(query, self.p["k1"], self.p["b"])
        field = self.r.field_bm25_scores(query, self.p["weights"], self.p["k1"], self.p["b"])
        belief, seen = self.inference.scores(boolean)
        cos = self.emb.scores(query)
        near = np.zeros(len(cos), bool)
        near[top(cos, cos > 0, DEPTH)] = True
        return {"BM25": bm25, "Field BM25": field, "Inference network": (belief, seen), "Word embeddings": (cos, near)}

    def lists(self, query, boolean):
        """Each source's own top 1,000, and the union of them: the candidates both fusions rank."""
        raw = self.raw(query, boolean)
        ranked = {name: top(s, hit, DEPTH) for name, (s, hit) in raw.items()}
        candidates = np.zeros(self.r.index.N, bool)
        for ids in ranked.values():
            candidates[ids] = True
        return raw, ranked, candidates

    def scaled(self, query, boolean):
        """(sources x documents) scores in [0, 1] over the candidates, plus the candidates and each source's list."""
        raw, ranked, candidates = self.lists(query, boolean)
        return np.vstack([minmax(raw[n][0], candidates) for n in SOURCES]), candidates, ranked


class WeightedFusion:
    def __init__(self, sources, dev):
        self.sources = sources
        path = cache_path(sources.r, "fusion", sources.p, ".json")
        if not path.exists():
            path.write_text(json.dumps(self.fit(dev), indent=1))
        saved = json.loads(path.read_text())
        self.weights, self.best = saved["weights"], saved["top"]

    def fit(self, dev):
        """Try every weight split on the dev queries and keep the best MAP."""
        cached = []
        for q in dev:                                  # keep only the candidates' columns: small even on 1.49M dialogues
            S, candidates, _ = self.sources.scaled(q["text"], q["boolean"])
            ids = np.flatnonzero(candidates)
            cached.append((S[:, ids], ids))
        results = {}
        for w in simplex():
            rankings = [ids[top(np.asarray(w) @ S, np.ones(len(ids), bool), DEPTH)] for S, ids in cached]
            results[w] = mean_ap(rankings, dev)
        best = sorted(results, key=results.get, reverse=True)
        return {"weights": dict(zip(SOURCES, best[0])), "top": [{"weights": dict(zip(SOURCES, w)), "MAP": round(results[w], 4)}
                                                             for w in best[:8]],
                "single": {n: round(results[tuple(1.0 if i == j else 0.0 for j in range(4))], 4) for i, n in enumerate(SOURCES)}}

    def scores(self, query, boolean):
        S, candidates, ranked = self.sources.scaled(query, boolean)
        return np.array([self.weights[n] for n in SOURCES]) @ S, candidates, S

    def rank(self, query, boolean, depth=DEPTH):
        final, candidates, _ = self.scores(query, boolean)
        return top(final, candidates, depth)


class ReciprocalRankFusion:
    def __init__(self, sources, k=RRF_K):
        self.sources, self.k = sources, k

    def scores(self, query, boolean):
        _, ranked, candidates = self.sources.lists(query, boolean)
        rrf = np.zeros(len(candidates))
        for ids in ranked.values():
            rrf[ids] += 1.0 / (self.k + np.arange(1, len(ids) + 1))
        return rrf, candidates, ranked

    def rank(self, query, boolean, depth=DEPTH):
        rrf, candidates, _ = self.scores(query, boolean)
        return top(rrf, candidates, depth)
