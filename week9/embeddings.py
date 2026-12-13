"""Week 9 — Neural IR: learned embeddings (lecture notes §2–3).

An embedding turns a word, query or document into a vector, with related meanings placed close together.
Here the vectors are learned from the collection itself by a small neural network, skip-gram with negative
sampling (Mikolov et al., 2013), written in NumPy:

    for a word w and a word c seen in the same dialogue turn, raise σ(v_w · u_c);
    for k random "noise" words n, lower σ(v_w · u_n).

    loss = −log σ(v_w·u_c) − Σ_n log σ(−v_w·u_n)

Words used in similar turns end up with similar vectors, so "physician" can sit near "doctor" even if the two
never appear in the same dialogue. Then the pipeline of §3:

    query -> embedding:     q = Σ_t idf(t) · v_t,  normalized
    document -> embedding:  d = Σ_t (1 + log tf) · idf(t) · v_t,  normalized
    score(q, d) = cos(q, d)

No pretrained model is downloaded: the network trains on this collection in a minute or two, and the vectors are
saved beside the index.
"""
import json
import time

import numpy as np
import scipy.sparse as sp

from combined.fast.rankers import top
from week1.preprocess import preprocess
from week7.lsi import blocks, term_document_matrix

DIM = 100
WINDOW_CAP = 16           # words kept from one turn; longer turns are sampled
MAX_REGIONS = 400_000     # turns used for training; a sample on large collections
MAX_PAIRS = 30_000_000
NEGATIVES = 5
BATCH = 4096


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def scatter_add(M, rows, values):
    """M[rows] += values, adding repeated rows together (np.add.at, done as one sparse product)."""
    unique, inverse = np.unique(rows, return_inverse=True)
    S = sp.csr_matrix((np.ones(len(rows), np.float32), (inverse, np.arange(len(rows)))), shape=(len(unique), len(rows)))
    M[unique] += S @ values


def turn_term_matrix(collection, track, kept, rng):
    """Training turns as a sparse turns x words matrix, over the words kept for this track."""
    regions = collection.index("regions")
    field = np.asarray(collection.region_field)
    allowed = np.flatnonzero(field > 0) if track == "dialogue" else np.arange(len(field))
    sample = np.sort(rng.permutation(allowed)[:MAX_REGIONS])
    chosen = np.zeros(len(field), bool)
    chosen[sample] = True
    position = np.full(len(collection.terms), -1, np.int64)
    position[kept] = np.arange(len(kept))
    ptr = np.asarray(regions.ptr)
    rows, cols = [], []
    for start in range(0, int(ptr[-1]), 5_000_000):
        chunk = np.asarray(regions.docs[start:start + 5_000_000])
        terms = np.searchsorted(ptr, np.arange(start, start + len(chunk)), side="right") - 1
        keep = chosen[chunk] & (position[terms] >= 0)
        rows.append(chunk[keep])
        cols.append(position[terms[keep]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    _, rows = np.unique(rows, return_inverse=True)
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(rows.max() + 1, len(kept)))


def training_pairs(turns, rng, sample=1e-3):
    """(word, context) pairs: every ordered pair of different words in one turn.
    Very frequent words are dropped at random first (keep with probability √(t/f) + t/f), as in word2vec."""
    counts = np.asarray(turns.sum(axis=0)).ravel()
    f = counts / counts.sum()
    keep_p = np.minimum(1.0, np.sqrt(sample / np.maximum(f, 1e-12)) + sample / np.maximum(f, 1e-12))
    coo = turns.tocoo()
    keep = rng.random(len(coo.col)) < keep_p[coo.col]
    row, col = coo.row[keep], coo.col[keep]
    order = np.lexsort((rng.random(len(row)), row))            # shuffle words inside each turn
    row, col = row[order], col[order]
    starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    lengths = np.minimum(np.diff(np.r_[starts, len(row)]), WINDOW_CAP)     # a long turn keeps a random 16 words
    centers, contexts = [], []
    for L in range(2, WINDOW_CAP + 1):
        group = starts[lengths == L]
        if not len(group):
            continue
        words = col[group[:, None] + np.arange(L)]               # one row per turn
        i, j = np.nonzero(~np.eye(L, dtype=bool))
        centers.append(words[:, i].ravel())
        contexts.append(words[:, j].ravel())
    centers, contexts = np.concatenate(centers), np.concatenate(contexts)
    if len(centers) > MAX_PAIRS:
        pick = rng.choice(len(centers), MAX_PAIRS, replace=False)
        centers, contexts = centers[pick], contexts[pick]
    return centers.astype(np.int64), contexts.astype(np.int64), counts


def skipgram(centers, contexts, counts, dim=DIM, epochs=None, lr=0.025, seed=0):
    """Train the network. Returns the input vectors (one row per word) and the loss after each step of 5%."""
    rng = np.random.default_rng(seed)
    V = len(counts)
    W = ((rng.random((V, dim)) - 0.5) / dim).astype(np.float32)       # input vectors v
    C = np.zeros((V, dim), np.float32)                                  # output vectors u
    noise = counts ** 0.75
    noise_cdf = np.cumsum(noise / noise.sum())
    epochs = epochs or int(np.clip(round(15_000_000 / max(len(centers), 1)), 1, 5))
    steps = epochs * ((len(centers) + BATCH - 1) // BATCH)
    curve, running, done = [], [], 0
    for _ in range(epochs):
        order = rng.permutation(len(centers))
        for start in range(0, len(order), BATCH):
            pick = order[start:start + BATCH]
            c, o = centers[pick], contexts[pick]
            n = np.minimum(np.searchsorted(noise_cdf, rng.random((len(pick), NEGATIVES))), V - 1)
            rate = np.float32(lr * max(1.0 - done / steps, 1e-4))
            wc, uo, un = W[c], C[o], C[n]
            pos = sigmoid(np.einsum("bd,bd->b", wc, uo))
            neg = sigmoid(np.einsum("bd,bkd->bk", wc, un))
            running.append(float(-np.log(pos + 1e-9).mean() - np.log(1 - neg + 1e-9).sum(axis=1).mean()))
            g_pos, g_neg = (pos - 1)[:, None], neg[:, :, None]           # d loss / d score
            grad_w = g_pos * uo + (g_neg * un).sum(axis=1)
            scatter_add(C, np.r_[o, n.ravel()], np.vstack([-rate * g_pos * wc, (-rate * g_neg * wc[:, None, :]).reshape(-1, dim)]))
            scatter_add(W, c, -rate * grad_w)
            done += 1
            if done % max(steps // 20, 1) == 0:
                curve.append(round(float(np.mean(running)), 4))
                running = []
    return W, curve


class Embeddings:
    """Word vectors trained once per collection and track, plus every document's vector, saved to disk."""

    def __init__(self, collection, track="all", dim=DIM):
        self.c, self.track, self.dim = collection, track, dim
        self.index = collection.index(track)
        base = collection.folder / f"emb_{track}_{dim}"
        if not (base.parent / f"{base.name}_info.json").exists():      # written last, so it marks a finished fit
            self.fit(base)
        self.E = np.load(f"{base}_E.npy")
        self.kept = np.load(f"{base}_kept.npy")
        self.idf = np.load(f"{base}_idf.npy")
        self.docs = np.load(f"{base}_docs.npy", mmap_mode="r")
        self.info = json.loads((base.parent / f"{base.name}_info.json").read_text())
        self.position = {int(t): i for i, t in enumerate(self.kept)}

    def fit(self, base, seed=0):
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        At, kept, idf = term_document_matrix(self.index)
        turns = turn_term_matrix(self.c, self.track, kept, rng)
        centers, contexts, counts = training_pairs(turns, rng)
        W, curve = skipgram(centers, contexts, counts, self.dim, seed=seed)
        E = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        E[counts == 0] = 0                                       # never seen in training: no meaning learned
        docs = np.lib.format.open_memmap(f"{base}_docs.npy", "w+", np.float32, (At.shape[0], self.dim))
        row = 0
        for block in blocks(At):
            d = block @ E
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            docs[row:row + len(d)] = d
            row += len(d)
        docs.flush()
        np.save(f"{base}_E.npy", E.astype(np.float32))
        np.save(f"{base}_kept.npy", kept)
        np.save(f"{base}_idf.npy", idf)
        info = {"turns": int(turns.shape[0]), "words": int(len(kept)), "pairs": int(len(centers)), "dim": self.dim,
                "negatives": NEGATIVES, "loss": curve, "seconds": round(time.perf_counter() - start, 1)}
        (base.parent / f"{base.name}_info.json").write_text(json.dumps(info, indent=1))

    def vector(self, query):
        """q = Σ idf(t) · v_t over the query's words, normalized. Zeros if no word has a vector."""
        q = np.zeros(self.dim, np.float32)
        for term in preprocess(query):
            t = self.index.vocab.get(term)
            i = None if t is None else self.position.get(t)
            if i is not None:
                q += self.idf[i] * self.E[i]
        norm = np.linalg.norm(q)
        return q / norm if norm else q

    def scores(self, query):
        """cos(q, d) for every document."""
        return np.asarray(self.docs @ self.vector(query), np.float64)

    def rank(self, query, depth=1000):
        s = self.scores(query)
        return top(s, s > 0, depth)

    def nearest(self, term, k=5):
        """The words whose vectors point most nearly the same way, [(word, cosine)]."""
        t = self.index.vocab.get(term)
        i = None if t is None else self.position.get(t)
        if i is None or not self.E[i].any():
            return []
        sims = self.E @ self.E[i]
        order = np.argpartition(-sims, k + 1)[:k + 1]
        order = order[np.argsort(-sims[order])]
        return [(self.c.terms[int(self.kept[j])], float(sims[j])) for j in order if j != i][:k]
