"""Week 10 — Belief network over several evidence sources (lecture notes §3–4, and the Week 10 task:
"a ranking module that combines at least four evidence sources").

Nodes and edges:   E_1 … E_n  ->  R          each evidence node is a parent of the relevance node

Evidence, each a value in [0, 1] for a document:
    narrative match, opening match, body match, closing match   BM25 inside that one field (like title, abstract …)
    semantic similarity                                          Week 9's embedding cosine
    term coverage                                                share of the query's words present

The conditional probability P(R | E_1 … E_n) is a noisy-OR, the usual way a belief network combines causes
that each may, on their own, signal relevance:

    P(R | E) = 1 − Π_i (1 − p_i · E_i)

p_i is how reliable evidence i is: the chance that a document it ranks in its own top 10 is relevant, measured
on the dev queries. So, as §4.2 asks, reliable evidence produces a stronger belief than weak evidence. The
Dialogue-only track has no narrative, so it uses the other five.
"""
import json

import numpy as np

from combined.fast.rankers import top
from week9.neural import cache_path, minmax

FIELD_EVIDENCE = {"narrative": "Narrative match", "opening": "Opening match", "body": "Body match", "closing": "Closing match"}


def noisy_or(evidence, reliability):
    """P(R | E) = 1 − Π (1 − p_i E_i). evidence: (sources x documents); reliability: one p per source."""
    E, p = np.asarray(evidence, float), np.asarray(reliability, float)
    return 1 - np.prod(1 - p[:, None] * E, axis=0)


class BeliefNetwork:
    def __init__(self, rankers, emb, params, dev):
        self.r, self.emb, self.k1, self.b = rankers, emb, params["k1"], params["b"]
        self.names = [FIELD_EVIDENCE[f] for f in rankers.fields] + ["Semantic similarity", "Term coverage"]
        path = cache_path(rankers, "belief", params, ".json")
        if not path.exists():
            path.write_text(json.dumps(self.fit(dev), indent=1))
        self.reliability = json.loads(path.read_text())["reliability"]

    def evidence(self, query):
        """(sources x documents) evidence in [0, 1], and the candidate documents (any query word, or near in meaning)."""
        coverage = self.r.coverage(query)
        cos = self.emb.scores(query)
        candidates = coverage > 0
        candidates[top(cos, cos > 0, 1000)] = True
        rows = [minmax(self.r.bm25_scores(query, self.k1, self.b, self.r.c.index(f))[0], candidates) for f in self.r.fields]
        rows += [minmax(np.maximum(cos, 0), candidates), coverage]
        return np.vstack(rows), candidates

    def fit(self, dev):
        """p_i = precision of evidence i's own top 10, over the dev queries."""
        hits = np.zeros(len(self.names))
        for q in dev:
            E, candidates = self.evidence(q["text"])
            for i, row in enumerate(E):
                best = top(row, candidates & (row > 0), 10)
                hits[i] += sum(d in q["relevant"] for d in best.tolist()) / 10
        return {"reliability": dict(zip(self.names, (hits / len(dev)).round(4).tolist())), "queries": len(dev)}

    def scores(self, query):
        E, candidates = self.evidence(query)
        belief = noisy_or(E, [self.reliability[n] for n in self.names])
        return np.where(candidates, belief, 0.0), candidates, E

    def rank(self, query, depth=1000):
        belief, candidates, _ = self.scores(query)
        return top(belief, candidates, depth)
