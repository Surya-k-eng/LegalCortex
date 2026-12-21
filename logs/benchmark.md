# Search benchmark -- dense backend: sbert:BAAI/bge-small-en-v1.5 (dim 384)

Coverage: 244 records / 1,000,000 words -> 7172 passages in every index.
Hardware: Intel64 Family 6 Model 190 Stepping 0, GenuineIntel | 8 logical cores | 7.7 GiB RAM | python 3.14.8 | torch 2.16.0+cpu | GPU used: no
Runs: 50 timed searches per method (10 queries x 5 repeats, 1 warm-up discarded). Dense cache hit: False.

## Setup (one-time)
| step | seconds |
|---|---|
| read_corpus | 0.088 |
| chunk | 1.02 |
| build_bm25 | 3.601 |
| dense_build | 1339.985 |
| dense_save_cache | 0.039 |
| dense_model_first_query_load | 3.658 |

Dense build speed: 5.4 passages/second.

## Query latency (ms) -- per stage
| method | stage | mean | median | p95 | max |
|---|---|---|---|---|---|
| sparse | filter | 3.17 | 3.43 | 4.98 | 5.63 |
| sparse | sparse_score | 48.78 | 48.19 | 72.52 | 97.37 |
| sparse | sparse_rank | 0.35 | 0.35 | 0.51 | 0.78 |
| sparse | total | 52.35 | 52.56 | 74.56 | 101.13 |
| dense | filter | 2.71 | 2.85 | 4.28 | 4.94 |
| dense | dense_encode | 56.29 | 54.71 | 76.37 | 92.27 |
| dense | dense_score_rank | 1.21 | 1.2 | 1.41 | 1.51 |
| dense | total | 60.25 | 58.66 | 81.75 | 97.95 |
| hybrid | filter | 2.81 | 3.05 | 4.22 | 4.23 |
| hybrid | sparse_score | 41.8 | 40.53 | 63.69 | 64.37 |
| hybrid | sparse_rank | 0.29 | 0.3 | 0.4 | 0.57 |
| hybrid | dense_encode | 57.92 | 57.47 | 69.49 | 129.37 |
| hybrid | dense_score_rank | 1.21 | 1.2 | 1.4 | 1.63 |
| hybrid | fuse | 0.19 | 0.2 | 0.24 | 0.29 |
| hybrid | total | 104.24 | 104.3 | 128.16 | 187.35 |

## Memory (RSS, MiB)
| point | MiB |
|---|---|
| start | 112.5 |
| after_read_corpus | 121.8 |
| after_chunk | 131.7 |
| after_bm25 | 141.7 |
| after_dense | 201.1 |
| after_queries | 223.9 |
| peak_rss | 445.7 |

## Quality (Recall@5 / MRR@5, 10 cases)
| method | Recall@5 | MRR@5 | doc Recall@5 | doc MRR@5 | Q01 | Q02 | Q03 | Q04 | Q05 | Q06 | Q07 | Q08 | Q09 | Q10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse | 0.70 | 0.65 | 1.00 | 0.88 | 2 | - | 1 | 1 | 1 | - | 1 | 1 | 1 | - |
| dense | 0.70 | 0.42 | 0.95 | 0.82 | - | 3 | 2 | 1 | 2 | - | 1 | 3 | 2 | - |
| hybrid | 0.70 | 0.53 | 1.00 | 0.81 | 4 | - | 1 | 1 | 1 | - | 1 | 2 | 2 | - |

(per-question columns = rank of first matching passage within the top 5; '-' = none)