"""Every model behind one interface, grouped the way the slides group them.

family follows the slides' taxonomy: classical, probabilistic, structured, set-theoretic, algebraic,
plus the search-engine foundations, browsing and classification, and the later lectures' neural (Week 9) and
fusion (Week 13). Week 10's inference and belief networks are probabilistic extensions, so they join probabilistic.
kind:  "ranked" returns a ranking, "set" returns an unordered set, "graded" returns a ranked set.
"""
from dataclasses import dataclass
from typing import Callable

from combined.collection import Collection
from combined.fast.rankers import Rankers
from setmodels.extended_boolean import ExtendedBoolean
from setmodels.fuzzy import Fuzzy
from week1.preprocess import preprocess
from week7.gvsm import GVSM
from week7.lsi import LSI
from week9.embeddings import Embeddings
from week9.neural import Hybrid, NeuralRanker
from week10.belief import BeliefNetwork
from week10.inference import InferenceNetwork
from week13.fusion import ReciprocalRankFusion, Sources, WeightedFusion

# Structural links between a dialogue's nodes (the role of slide 17's links between paper sections).
EDGES = {("narrative", "opening"), ("narrative", "body"), ("narrative", "closing"),
         ("opening", "body"), ("body", "closing")}
DEFAULTS = {"k1": 1.2, "b": 0.75, "lam": 0.7, "theta": 0.2, "p": 2.0, "k": 800,
            "weights": {"narrative": 1.0, "opening": 1.0, "body": 1.0, "closing": 1.0}}


@dataclass
class Model:
    name: str
    week: int
    family: str
    kind: str
    run: Callable          # query dict -> document ids


def learned_models(collection, track, p, dev, rankers):
    """Weeks 9, 10 and 13. Anything they learn (embeddings, α, network weights, reliabilities, fusion weights) is
    fitted on the dev queries the first time, then loaded from the index folder."""
    emb = Embeddings(collection, track)
    hybrid = Hybrid(rankers, emb, p, dev)
    inference = InferenceNetwork(rankers)
    sources = Sources(rankers, inference, emb, p)
    return {"emb": emb, "hybrid": hybrid, "neural": NeuralRanker(hybrid, p, dev), "inference": inference,
            "belief": BeliefNetwork(rankers, emb, p, dev), "sources": sources,
            "fusion": WeightedFusion(sources, dev), "rrf": ReciprocalRankFusion(sources)}


def track_params(track, params=None):
    p = {**DEFAULTS, **(params or {})}
    if track == "dialogue":                      # field weights are tuned with the narrative, which this track lacks
        p["weights"] = {f: w for f, w in DEFAULTS["weights"].items() if f != "narrative"}
    return p


def build_models(collection, track="all", params=None, with_algebraic=True, dev=None):
    """dev: the dev queries, needed by the Week 9–13 models, which learn from them. Without it they are left out."""
    p = track_params(track, params)
    r = Rankers(collection, track)
    fuzzy = Fuzzy(r.index, collection.terms, p["theta"])
    extended = ExtendedBoolean(r, p["p"])
    models = [
        Model("Term overlap", 1, "foundations", "ranked", lambda q: r.overlap(q["text"])),
        Model("TF-IDF sum", 2, "foundations", "ranked", lambda q: r.weighted_sum(q["text"])),
        Model("Boolean", 3, "classical", "set", lambda q: r.boolean(q["boolean"])),
        Model("VSM cosine", 3, "classical", "ranked", lambda q: r.vsm(q["text"])),
        Model("BIM", 4, "probabilistic", "ranked", lambda q: r.bim(q["text"])),
        Model("BM25", 4, "probabilistic", "ranked", lambda q: r.bm25(q["text"], p["k1"], p["b"])),
        Model("Field BM25", 4, "structured", "ranked", lambda q: r.field_bm25(q["text"], p["weights"], p["k1"], p["b"])),
        Model("Overlapped lists", 4, "structured", "graded", lambda q: r.overlapped(q["text"])),
        Model("Non-overlapped lists", 4, "structured", "ranked", lambda q: r.non_overlapped(q["text"])),
        Model("Proximal nodes", 4, "structured", "ranked",
              lambda q: r.proximal(q["text"], EDGES, p["lam"], p["k1"], p["b"])),
        Model("Fuzzy (AND)", 6, "set-theoretic", "graded", lambda q: fuzzy.rank(q["boolean"])),
        Model("Fuzzy (OR)", 6, "set-theoretic", "graded", lambda q: fuzzy.rank(q["boolean"].replace(" AND ", " OR "))),
        Model("Extended Boolean", 6, "set-theoretic", "graded", lambda q: extended.rank(q["boolean"])),
    ]
    context = {"rankers": r, "fuzzy": fuzzy, "extended": extended, "params": p}
    if with_algebraic:
        gvsm = GVSM(r)
        lsi = LSI(r.index, collection.folder, track, p["k"])
        models.append(Model("GVSM", 7, "algebraic", "ranked", lambda q: gvsm.rank(preprocess(q["text"]))))
        models.append(Model("LSI", 7, "algebraic", "ranked", lambda q: lsi.rank(q["text"])))
        context.update(gvsm=gvsm, lsi=lsi)
    if dev is not None:
        m = learned_models(collection, track, p, dev, r)
        models += [
            Model("Word embeddings", 9, "neural", "ranked", lambda q: m["emb"].rank(q["text"])),
            Model("Hybrid BM25+embedding", 9, "neural", "ranked", lambda q: m["hybrid"].rank(q["text"])),
            Model("Neural ranker", 9, "neural", "ranked", lambda q: m["neural"].rank(q["text"])),
            Model("Inference network", 10, "probabilistic", "ranked", lambda q: m["inference"].rank(q["boolean"])),
            Model("Belief network", 10, "probabilistic", "ranked", lambda q: m["belief"].rank(q["text"])),
            Model("Weighted fusion", 13, "fusion", "ranked", lambda q: m["fusion"].rank(q["text"], q["boolean"])),
            Model("Reciprocal rank fusion", 13, "fusion", "ranked", lambda q: m["rrf"].rank(q["text"], q["boolean"])),
        ]
        context["learned"] = m
    return models, context


def learned_report(m):
    """What the Week 9–13 models learned on the dev queries, for the Tuning page."""
    return {"embeddings": {**m["emb"].info, "neighbours": {w: [x for x, _ in m["emb"].nearest(w)] for w in
                                                           ("doctor", "exam", "dog", "car", "birthday", "money")
                                                           if m["emb"].nearest(w)}},
            "hybrid_alpha": {"alpha": m["hybrid"].alpha, "sweep": m["hybrid"].sweep},
            "neural": m["neural"].info, "belief": m["belief"].reliability,
            "fusion": {"weights": m["fusion"].weights, "top": m["fusion"].best}}


def open_collection(size):
    return Collection(size)
