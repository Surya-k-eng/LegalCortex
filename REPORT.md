# Technical report (2 pages max) - LegalCortex

**Goal.** A local, CPU-only legal assistant: search 244 judgments/statutes (1M words), compare client documents, check claims against citations, and
produce meeting minutes, without leaking one client's data to another.

**Search (Task 2).** 7,172 sentence-aware passages with exact character offsets. Sparse (BM25), Dense (bge-small) and Hybrid (RRF) on ten cases:
Recall@5/MRR@5 0.70/0.65, 0.70/0.42, 0.70/0.53. Document-level recall: Sparse 1.00, Hybrid 1.00. Q06 and Q10 are missed by all three. The Hybrid is
not better than Sparse here; keyword overlap is strong on legal text and RRF can pull a good BM25 hit down. Graph (11 records): helped none of three
cases and hurt Q01 (1.00 -> 0.00) because two reserved slots displaced the right passage; the merge rule was not changed after seeing this.

**Reranker (Task 3).** 61 labelled pairs, 12 questions, 8 training case families, validation on 3 held-out families; two configurations differing only in
loss (pointwise vs pairwise) selected on validation MRR@5 and then frozen. *Fill in from `logs/rerank_training.md` / `rerank_eval.md`: both runs'
Recall@5 and MRR@5 and the number of labels human-verified.* Validation is tiny (4 questions), so the choice between configurations is weak evidence.

**Client evidence (Task 4a).** Values and their sentences are read from page text. Petition: partial payment, INR 80,000, date missing. Reply v1: full
payment, INR 480,000, 28 March 2026; corrected v2: 30 March 2026. Claim checker (rules over attribution, amounts, dates, source document, wording):
9/9 on C01-C09, 0/6 false acceptances; rules were written while looking at those cases, so this overstates general accuracy (6 later claims also passed).

**Meetings (Task 4b).** bge-small encoder fine-tuned on train spans with 2+1 span context, epoch chosen on dev. *Fill in macro-F1 initial -> fine-tuned
from `logs/meeting_roles.md`.* Minutes quote the transcript; owners/deadlines are never inferred.

**Efficiency (Task 5).** Search request over the full corpus; BM25 stage 15 ms -> under 1 ms after replacing rank_bm25 with a sparse matrix
(identical scores and top-20; see `logs/perf_before_after.md` for laptop numbers). Dense build (1,340 s once) is the first thing to break at scale.

**Limits.** Small labelled sets; rule-based checkers; no OCR evaluation beyond the supplied foundation; client selection is not authentication.
