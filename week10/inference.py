"""Week 10 — Inference network (lecture notes §2), in the form of INQUERY (Turtle & Croft, 1991).

Evidence flows: document -> term nodes -> query operator nodes -> information need.

    term node:     bel(t | d) = δ + (1 − δ) · ntf · nidf          δ = 0.4, the belief when t is absent
                   ntf  = tf / (tf + 0.5 + 1.5 · |d| / avgdl)
                   nidf = log((N + 0.5) / df) / log(N + 1)
    AND node:      bel = Π bel_i
    OR node:       bel = 1 − Π (1 − bel_i)
    NOT node:      bel = 1 − bel
    information need = the belief at the root of the query's operator tree

Unlike the Boolean model, a document missing one query word is not thrown out: its belief for that word
falls to δ, so the AND node lowers it instead of zeroing it. The query structure is the Boolean one from
Week 3 ("AI AND retrieval AND NOT image"), so the notes' worked example runs as written.
"""
import math

import numpy as np

from combined.fast.rankers import top
from setmodels.extended_boolean import normalize_query
from week1.preprocess import preprocess
from week3.boolean import BooleanQueryError, to_postfix

DEFAULT = 0.4


def and_node(beliefs):
    return np.prod(beliefs, axis=0)


def or_node(beliefs):
    return 1 - np.prod(1 - np.asarray(beliefs), axis=0)


def not_node(belief):
    return 1 - belief


class InferenceNetwork:
    def __init__(self, rankers, default=DEFAULT):
        self.r, self.index, self.default = rankers, rankers.index, default

    def nidf(self, df):
        N = self.r.N
        return math.log((N + 0.5) / df) / math.log(N + 1) if df else 0.0

    def term_belief(self, stem):
        """bel(t | d) for every document: δ where t is absent."""
        bel = np.full(self.index.N, self.default)
        docs, tfs = self.index.postings(stem)
        if len(docs):
            tf = tfs.astype(np.float64)
            ntf = tf / (tf + 0.5 + 1.5 * self.index.doc_len[docs] / self.index.avg_len)
            bel[docs] = self.default + (1 - self.default) * ntf * self.nidf(len(docs))
        return bel

    def tree(self, query):
        """The query's operator nodes in evaluation order: [('TERM', word, stems) or operator]."""
        out = []
        for tok in to_postfix(normalize_query(query)):
            out.append(("TERM", tok[1], preprocess(tok[1])) if isinstance(tok, tuple) else tok)
        return out

    def scores(self, query):
        """(belief in the information need for every document, documents holding any query word)."""
        stack, seen = [], np.zeros(self.index.N, bool)
        for node in self.tree(query):
            if isinstance(node, tuple):
                stems = node[2]
                for s in stems:
                    seen[self.index.postings(s)[0]] = True
                stack.append(and_node([self.term_belief(s) for s in stems]) if stems else np.ones(self.index.N))
            elif node == "NOT":
                if not stack:
                    raise BooleanQueryError("NOT needs an operand")
                stack.append(not_node(stack.pop()))
            else:
                if len(stack) < 2:
                    raise BooleanQueryError(f"{node} needs two operands")
                b, a = stack.pop(), stack.pop()
                stack.append(and_node([a, b]) if node == "AND" else or_node([a, b]))
        if len(stack) != 1:
            raise BooleanQueryError("Malformed query")
        return stack[0], seen & (self.index.doc_len > 0)

    def rank(self, query, depth=1000):
        bel, seen = self.scores(query)
        return top(bel, seen, depth)
