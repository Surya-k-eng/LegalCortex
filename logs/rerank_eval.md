# Reranker vs Hybrid on Q01-Q10 (rerank the Hybrid top 20, dense=`sbert:BAAI/bge-small-en-v1.5`)

| method | Recall@5 | MRR@5 | doc Recall@5 | doc MRR@5 | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | 0.70 | 0.53 | 1.00 | 0.81 | 4 | - | 1 | 1 | 1 | - | 1 | 2 | 2 | - |
| pointwise | 0.60 | 0.60 | 1.00 | 0.81 | - | - | 1 | 1 | 1 | - | 1 | 1 | 1 | - |
| pairwise | 0.60 | 0.48 | 1.00 | 0.87 | - | 3 | 1 | 1 | 1 | - | - | 2 | 1 | - |

(per-question columns = rank of the first matching passage in the top 5; '-' = none)

Median rerank latency per question (feature building + scoring, after the Hybrid search): pointwise 66 ms, pairwise 67 ms
