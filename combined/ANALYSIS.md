# Combined IR system: every model on SODA

**Setup.** 22 retrieval models: 15 from Weeks 1–7 scored at every size, and 7 from Weeks 9, 10 and 13 (neural, inference
network, belief network and fusion) scored on 10,005 dialogues so far. Also Naive Bayes, K-Means, filtering and three browsing models, on real
dialogues from [SODA](https://huggingface.co/datasets/allenai/soda) (Kim et al., EMNLP 2023; CC BY 4.0).

| | |
|---|---|
| Documents | **All 1,486,896 dialogues.** 10,005 and 200,010 subsets were also scored, to show how size changes things |
| Queries | 2,000 test queries, plus 500 separate dev queries for tuning, the same at every size |
| Relevance | A dialogue is relevant if it came from the same event as the query, about 11 per query |
| Not indexed | `head`, `tail` and `literal`, which hold the answer, and character names |
| Tracks | Dialogue + narrative, and Dialogue only |
| Settings | Tuned on the dev queries of the 200,010 collection, then used unchanged on the full set |

Regenerate (the full set needs about 9 GB of disk and an hour or two):

```
python -m data.fetch_soda
python -m combined.collection 200000
python -m combined.evaluate 200000
python -m combined.collection full
python -m combined.evaluate full 200000
python -m combined.extras full
```

Runs repeat exactly: two runs of the 10,000-dialogue collection under different Python hash seeds gave identical scores.

## Scoreboard, all 1,486,896 dialogues

Top 10 results per query, averaged over the 2,000 test queries. Sorted by F1@10.

| Model | Week | Dialogue + narrative: P@10 | R@10 | F1@10 | MAP | Dialogue only: F1@10 | MAP |
|---|---|---|---|---|---|---|---|
| **Field BM25** | 4 | 0.233 | 0.229 | 0.223 | 0.220 | 0.043 | 0.037 |
| Proximal nodes | 4 | 0.186 | 0.184 | 0.179 | 0.176 | 0.041 | 0.034 |
| Overlapped lists | 4 | 0.207 | 0.149 | 0.162 | 0.136 | 0.036 | 0.022 |
| **BM25** | 4 | 0.153 | 0.154 | 0.148 | 0.145 | 0.045 | 0.039 |
| Extended Boolean | 6 | 0.157 | 0.129 | 0.134 | 0.115 | 0.035 | 0.023 |
| Term overlap | 1 | 0.126 | 0.127 | 0.122 | 0.117 | 0.033 | 0.026 |
| Boolean | 3 | 0.121 | 0.094 | 0.100 | does not rank | 0.028 | does not rank |
| Fuzzy (AND) | 6 | 0.106 | 0.097 | 0.097 | 0.087 | 0.026 | 0.018 |
| BIM | 4 | 0.097 | 0.099 | 0.095 | 0.097 | 0.029 | 0.025 |
| Non-overlapped lists | 4 | 0.091 | 0.094 | 0.089 | 0.087 | 0.028 | 0.022 |
| VSM cosine | 3 | 0.072 | 0.073 | 0.069 | 0.065 | 0.030 | 0.025 |
| GVSM | 7 | 0.070 | 0.071 | 0.068 | 0.062 | 0.028 | 0.024 |
| Fuzzy (OR) | 6 | 0.069 | 0.068 | 0.066 | 0.056 | 0.017 | 0.012 |
| LSI | 7 | 0.030 | 0.029 | 0.028 | 0.023 | 0.006 | 0.004 |
| TF-IDF sum | 2 | 0.027 | 0.027 | 0.026 | 0.024 | 0.011 | 0.009 |

## Read this before trusting the numbers

- **Accuracy says almost nothing here.** Every model scores about 0.99999. A system that retrieves nothing scores
  0.999993, **higher than all 15 models**, because each wrong result in the top 10 costs accuracy and almost every
  dialogue is correctly left out. The app shows accuracy as requested, beside this baseline and balanced accuracy. Use
  precision, recall and F1 to compare models.
- **The labels are strict.** Only dialogues from the exact same event count, so an on-topic dialogue from a similar event
  scores as wrong. This hurts every model and semantic models most, so LSI and GVSM scores are lower bounds.
- **The narrative inflates one track.** SODA generated each narrative from its event, so it often repeats the query's
  words. Best MAP is 0.220 with it and 0.039 without. Tuning even chose "narrative only" as the best field
  weighting. The Dialogue-only track is the fairer test.
- **Scores fall as the collection grows.** More dialogues means more competition for the top 10:

| MAP | Dialogue + narrative: 10,005 | 200,010 | 1,486,896 | Dialogue only: 10,005 | 200,010 | 1,486,896 |
|---|---|---|---|---|---|---|
| Field BM25 | 0.624 | 0.380 | 0.220 | 0.220 | 0.082 | 0.037 |
| BM25 | 0.541 | 0.283 | 0.145 | 0.225 | 0.086 | 0.039 |
| GVSM | 0.416 | 0.149 | 0.062 | 0.209 | 0.061 | 0.024 |
| LSI | 0.473 | 0.083 | 0.023 | 0.188 | 0.020 | 0.004 |

  The ranking of models barely changes with size. LSI falls fastest.

## What works

1. **BM25 is the best general ranker.** It leads the Dialogue-only track (F1@10 0.045) and is clearly ahead of
   BIM (0.148 vs 0.095 on the other track). Using term frequency and length pays off.
2. **Structure helps when it points at the right text.** Field BM25 and Proximal nodes top the Dialogue + narrative track
   because they can favour the narrative. On Dialogue only, where no field stands out, neither beats plain BM25.
3. **Strict matching gives precision.** Overlapped lists have the best precision@10 on the Dialogue-only track
   (0.063) at the cost of recall, as Week 4's slides predict. On the other track Field BM25 overtakes them at full size.
4. **Fuzzy matching handles typos.** `frend` finds `friend` at similarity 0.91, where the Boolean model finds nothing.

## What doesn't work

1. **Raw TF-IDF sum.** Long, repetitive dialogues dominate because term frequency has no ceiling (F1@10
   0.026). Tuning agreed: the best k1 is a low 0.5, so repeating a word adds little here.
2. **Fuzzy OR.** Any one common word is enough, so it retrieves about 998 dialogues at precision
   0.003.
3. **LSI at this scale.** MAP 0.473 at 10,005 dialogues falls to 0.023 on the full set, all with k = 800
   concepts. On dev queries MAP still rose from k = 300 to k = 800, the largest value tried, so k may be too low for this
   many dialogues.
4. **GVSM's gain is modest.** It sits next to VSM (0.068 vs 0.069). The full `G` cannot be computed at this
   size, so it uses a sampled correlation for each query word's closest terms.

## Do semantic models earn their place?

Share of relevant dialogues found in the top 1,000 that share **no** query word:

| Model | Dialogue + narrative | Dialogue only |
|---|---|---|
| LSI | 0.006 | 0.003 |
| GVSM | 0.006 | 0.003 |
| Fuzzy (AND / OR) | 0.003 / 0.002 | 0.001 / 0.000 |
| All word-matching models | 0 | 0 |

They find documents that nothing else can, which is the promise of Week 7's slides, but very few at full size. The same
measure for LSI was 0.312 at 10,005 dialogues and 0.030 at 200,010.

## Set models

Scored on everything they retrieve, on the Dialogue + narrative track:

| Model | Average retrieved | Precision | Recall | F1 |
|---|---|---|---|---|
| Overlapped lists | 351 | 0.197 | 0.457 | 0.184 |
| Extended Boolean | 491 | 0.122 | 0.454 | 0.128 |
| Boolean | 10,760 | 0.122 | 0.576 | 0.127 |
| Fuzzy (AND) | 668 | 0.056 | 0.434 | 0.068 |
| Fuzzy (OR) | 998 | 0.003 | 0.276 | 0.006 |

Fuzzy and Extended Boolean results are cut at the top 1,000, so Boolean's average is not directly comparable.

## Classification and clustering

SODA has no topic labels. The only predefined category is `relation`, the kind of inference behind a dialogue, and that is
not a topic.

| All 1,486,896 dialogues | Accuracy or purity | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Naive Bayes | 0.370 (guessing the commonest class: 0.254) | 0.341 | 0.340 | 0.331 |
| K-Means | 0.265 | 0.087 | 0.177 | 0.112 |

Naive Bayes was trained on SODA's train split and scored on 295,314 dialogues from unseen events. It beats
guessing, but not by much. K-Means was sampled to 50,000 dialogues and did not recover `relation`, as expected,
because it groups by subject matter.

## Filtering and browsing

**Filtering** with 30 profiles on a stream of about 2,000 dialogues: best F1 is
0.501 at θ = 0.15 (precision 0.482, recall 0.612).

**Browsing against search** on the full set, in median items examined before reaching a relevant dialogue:

| Approach | Items | Hours at 200 words per minute |
|---|---|---|
| Search with BM25 (190 of 200 queries found a match) | 7 | 0.06 |
| Hypertext links (best path, on 10,005 dialogues) | 37 | 0.34 |
| Structured guided browsing | 1,758 | 16.2 |
| Flat browsing | 125,467 | 1,154 |

With 1.5 million dialogues, browsing alone stops being practical: even the guided hierarchy leaves about
1,758 items to look through, because each of its leaves holds many events. Guided browsing assumes the
user always picks the right menu entry, and hypertext is the shortest possible path, so both are best cases. Hypertext
links had to be computed pair by pair, so they were measured on 10,005 dialogues only.

## Weeks 9, 10 and 13: neural, inference, belief and fusion models

Seven models from the Week 9, 10 and 13 notes, scored on the 10,005-dialogue collection with its 696 test queries.
They have not been scored on the 200,010 or full collections yet (see Known limits).

| Model | Week | Notes | What it does |
|---|---|---|---|
| Word embeddings | 9 | §2–3 | A skip-gram network, written in NumPy, learns a 100-dimension vector per word from this collection's own turns; documents and queries are idf-weighted sums of word vectors, ranked by cosine |
| Hybrid BM25+embedding | 9 | §1.2, the Week 9 task | α · BM25 + (1 − α) · cosine, both scaled to [0, 1]; α tuned on dev queries |
| Neural ranker | 9 | §3–4 | H = ReLU(W₁X + b₁), s = W₂H + b₂ over six features (overlap, TF-IDF, BM25, Field BM25, embedding cosine, length), trained pairwise with the RankNet loss on dev queries; re-ranks the hybrid's top 100 |
| Inference network | 10 | §2 | INQUERY-style term beliefs (0.4 when a word is absent) combined by the query's AND, OR and NOT nodes |
| Belief network | 10 | §3–4, the Week 10 task | Six evidence nodes (narrative, opening, body and closing match, semantic similarity, term coverage) combined by noisy-OR, each weighted by its reliability on dev queries |
| Weighted fusion | 13 | §3 | αB + βF + γI + δS over BM25, Field BM25, the inference network and embeddings, weights summing to 1, chosen from all 286 splits on dev queries |
| Reciprocal rank fusion | 13 | §3.2 | Σ 1 / (60 + rank) over the same four lists |

No pretrained model was downloaded: everything learns from SODA itself, the embeddings from its text and everything else
from the 173 dev queries, never from the test queries.

| 10,005 dialogues | Dialogue + narrative: F1@10 | MAP | R@1000 | Gap recall | Dialogue only: F1@10 | MAP | R@1000 | Gap recall | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| **Weighted fusion** | **0.560** | **0.629** | **0.916** | 0.273 | **0.225** | **0.228** | 0.625 | 0.175 | 3.1 |
| Neural ranker | 0.558 | 0.621 | 0.905 | 0.240 | 0.221 | 0.224 | 0.627 | 0.181 | 2.7 |
| Belief network | 0.554 | 0.614 | 0.912 | 0.240 | 0.225 | 0.224 | 0.626 | 0.168 | 3.2 |
| Reciprocal rank fusion | 0.489 | 0.529 | 0.914 | 0.326 | 0.210 | 0.203 | **0.631** | 0.208 | 2.4 |
| Hybrid BM25+embedding | 0.489 | 0.543 | 0.905 | 0.240 | 0.224 | 0.225 | 0.627 | 0.181 | 1.3 |
| Inference network | 0.479 | 0.527 | 0.879 | 0 | 0.223 | 0.223 | 0.554 | 0 | 0.7 |
| Word embeddings | 0.195 | 0.197 | 0.810 | **0.416** | 0.085 | 0.078 | 0.562 | **0.307** | 0.6 |
| *For comparison:* Field BM25 | 0.559 | 0.624 | 0.876 | 0 | 0.221 | 0.219 | 0.553 | 0 | 0.4 |
| BM25 | 0.489 | 0.541 | 0.879 | 0 | 0.225 | 0.225 | 0.553 | 0 | 0.3 |

What this shows:

- **Fusion is the best model on both tracks, but only just at the top of the list.** Weighted fusion beats Field BM25
  by 0.005 MAP with the narrative and BM25 by 0.003 without it. No significance test was run, so on the top 10 treat these
  as ties. The Week 13 notes' claim that the combined system beats its parts holds, but narrowly, because one part
  (the narrative field) already carries most of the signal: fusion gave Field BM25 a weight of 0.8.
- **The real gain is depth.** Every model that uses embeddings finds far more of the relevant dialogues in its top 1,000:
  0.92 against 0.88 with the narrative, and 0.63 against 0.55 on Dialogue only. They also find relevant dialogues that
  share no query word, which no word-matching model can do.
- **Embeddings alone are a poor ranker** (MAP 0.197), but they have the best gap recall of all 22 models. This is the
  Week 9 notes' point that a hybrid is more robust than a purely neural system. Here the hybrid keeps BM25's precision
  and adds the embedding's reach.
- **The neural ranker learned what Field BM25 already knew.** Its features include Field BM25, and the narrative decides
  most queries, so it lands on almost the same scores. On Dialogue only, where no single feature dominates, it ties BM25.
  Its training loss fell from 0.22 to 0.13.
- **Reliable evidence counts more, as Week 10 says.** On dev queries the narrative match's own top 10 was 55% relevant and
  the closing turns' only 7%, so the belief network trusts the narrative almost eight times as much.
- **The inference network behaves like a softer Boolean AND.** It ranks with BM25 (MAP 0.527 against 0.541), and unlike
  Boolean it keeps a document that misses one word, at lower belief.

## Generative AI (Weeks 11 and 12): left out on purpose

The Week 11 notes add a generator that writes an answer from retrieved passages. It does not fit this project, so
there is no generative model here:

- **There is no question to answer.** A query here is an event ("helps children"), and the task is to find the dialogues
  generated from it. A written summary of those dialogues would not change which ones are found, and the relevance labels
  cannot score it. Week 12 §6 lists "IR + Generative AI" for the need "generated answer", which this collection does not
  have.
- **It could not be grounded or evaluated fairly.** No language model runs on this laptop (no GPU, no deep-learning
  libraries), and calling an online model would send the dataset to an outside service, at a cost, for output that no
  metric here can measure.

The parts of Weeks 11 and 13 that are about retrieval are included: query processing, lexical plus semantic
retrieval, result fusion, re-ranking and source display (every result links to its full dialogue).

## Comparing them all: the Map page

The app's **Map** page compares all 22 models on one screen:

- **How the models connect:** each model in its lecture week, with an arrow from every model it is built on. For example,
  BIM leads to BM25, then Field BM25, then the neural ranker and fusion. Circle size shows the chosen metric.
- **Effectiveness against cost:** F1@10, MAP, nDCG@10 or gap recall against milliseconds per query. A dashed line joins
  the models that nothing beats on both. On 10,005 dialogues these are Boolean, Overlapped lists, Field BM25 and
  Weighted fusion.
- **Which model for which need:** the Week 12 notes' model selection table, with the measured winner here for each need.
- **What each model can do:** every model against every need.

## Recommendation

| Need | Use |
|---|---|
| Default ranking | **BM25** |
| Documents with a strong summary field | **Field BM25**, with weights tuned on data |
| Best overall, when 3 ms per query is affordable | **Weighted fusion** of BM25, Field BM25, inference network and embeddings |
| Finding relevant documents that use other words | **Hybrid BM25+embedding**: BM25's precision plus the embedding's reach |
| High-precision results | **Overlapped lists** or **Extended Boolean** |
| Typing mistakes | **Fuzzy (AND)** as a fallback when exact matching finds nothing |
| Avoid | Raw TF-IDF sum, Fuzzy OR, LSI with few concepts at this scale, and embeddings alone as a ranker |

## Known limits

- The 2,000 queries are events with at least 5 dialogues, so they are not typical user searches.
- Settings were tuned on the 200,010 collection, not re-tuned on the full set.
- Some gaps are small. No significance test was run, so treat close scores as ties.
- Fast array models were checked against the original Week 1–4 classes on 60 queries over 10,005 dialogues. VSM was compared
  on its top 10 only.
- The seven Week 9–13 models have scores on the 10,005 collection only. For the others, build the index and run
  `python -m combined.evaluate 200000`, then `python -m combined.evaluate full 200000`. They learn from each
  collection's own dev queries, so nothing tuned on one size is reused on another. The first run trains the embeddings
  (about 2.5 minutes per track on 10,005 dialogues).
- In the app, live Search, Model flow and Browse use the 200,010 collection: on the full set a search through all 15 models
  took 8–12 seconds and 4 GB of memory on this laptop. Compare and Map open on the largest collection that has scores
  for every model, and the Collection menu switches to the others.
