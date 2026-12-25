# Reranker training log

- dense backend: `sbert:BAAI/bge-small-en-v1.5`; pairs: 61 (21 relevant), human-verified: 6/61
- train questions: T01, T02, T03, T04, T05, T06, T07, T08
- validation questions: V01, V02, V03, V04

Validation = rank the labelled candidates of each held-out question (whole case families held out).

| config | val MRR@5 | val Recall@5 |
|---|---|---|
| pointwise | 0.71 | 1.00 |
| pairwise | 0.71 | 1.00 |
| bm25_only | 0.71 | 1.00 |
| dense_only | 0.88 | 1.00 |

**Selected by validation MRR@5: `pointwise`** (tie -> pointwise). Both configurations were then retrained on all pairs and frozen.

Weights learned on the training questions only (standardised features):

- pointwise: bm25_rel=+1.10, dense_cos=+1.00, term_cover=-0.56, bigram_cover=+0.22, best_sentence_cover=+0.22, number_cover=-0.02, log_len=+0.80
- pairwise: bm25_rel=+0.58, dense_cos=+1.30, term_cover=-0.35, bigram_cover=+0.81, best_sentence_cover=+0.14, number_cover=+0.40, log_len=+1.21
