# Before / after: one change to the search step

Hardware: Windows-11-10.0.26300-SP0; 8 cores; 7.7 GiB RAM; Python 3.14.8; torch 2.16.0+cpu; GPU: none used (CPU only).
Operation timed: **one Hybrid search request** (BM25 + dense + fusion, top 20, the case's filters) over the full corpus (244 records, 1,000,000 words, 7,172 passages), the ten public cases Q01-Q10; dense model `sbert:BAAI/bge-small-en-v1.5`.
Runs: per case 1 first request (cold, reported apart), 1 warm-up discarded, 5 timed repeats -> 50 timed requests per variant. Each variant ran in its own process. Dense passage embeddings came from the on-disk cache in both; question embeddings are not cached.

**Change:** BM25 scoring moved from `rank_bm25` (loops over every passage in Python for each query term) to a sparse matrix of precomputed term weights (the same formula; only a query's own terms are touched).

| measure | before (rank_bm25) | after (sparse matrix) | saved (positive = better, negative = worse) |
|---|---|---|---|
| Hybrid request, median (ms) | 73.73 | 38.52 | +48% |
| Hybrid request, mean (ms) | 75.99 | 36.82 | +52% |
| Hybrid request, 95th percentile (ms) | 98.24 | 49.58 | +50% |
| first request per case, median (ms) | 84.14 | 38.13 | +55% |
| BM25 scoring stage, median (ms) | 29.68 | 0.38 | +99% |
| dense query-encode stage, median (ms) | 41.34 | 34.74 | (unchanged by design) |
| BM25 index build (s, once at start-up) | 1.89 | 2.1 | -11% |
| process RAM after loading all indexes (MiB) | 195.4 | 190.5 | +3% |
| peak process RAM (MiB) | 700.7 | 686.1 | +2% |
| Recall@5 (Q01-Q10) | 0.7 | 0.7 | |
| MRR@5 (Q01-Q10) | 0.525 | 0.525 | |

Top-20 result lists identical for all ten cases: **True**.

Reading the table: quality cannot change because the scores are the same numbers (to 1e-9, tested). Only the BM25 part of a request gets faster; the dense query encoding, fusion and passage loading are untouched, so the whole request improves by less than the BM25 stage does. RAM is not expected to fall: both variants still keep every tokenised passage in memory (and the dense matrix dominates); any difference is the BM25 structure itself, and a rise would be the cost of the stored weight matrix.
