# Where to find the facts for the ten handwritten answers
(You must write the answers yourself, 2-4 lines each, citing a function/file and an artifact. This sheet only says where each fact lives.)
1. A processed PDF page and your extracted text: `logs/ingest*` / `ingest_log` + `pages` table (`src/ingest/ingest.py`, `src/ingest/native_reader.py`); check function that kept meaning: the normalisation / OCR check you chose.
2. Duplicate decision and compared values: `logs/scenario_checks.md` row `duplicate` (`src/ingest/register.py`, table `document_aliases`); old citation after selecting v2: row `revision` (`src/review/workspace.py: open_evidence`).
3. First document ids for one query: `logs/benchmark.json` (per-query results); coverage: 244 records / 1,000,000 words / 7,172 passages (`Corpus.coverage`, `src/search/index.py`).
4. Graph path and sources: `logs/graph_experiment.md`; scores off/on: same file; code `src/graph/retrieve.py`.
5. A hard-negative row: `data/training/pairs.jsonl` (line number = row), `negative_source` and `reason`; exclusion check: `tests/test_rerank.py::test_no_public_case_or_reference_in_training` and the train-split filter in `src/rerank/train.py`.
6. Two ablation runs: `logs/rerank_training.md` (pointwise vs pairwise; one change = loss in `src/rerank/model.py: fit`); ranks: `logs/rerank_eval.json` (`first_hit_rank`).
7. Decisions for the 28 March statement: C03 vs C04 in `logs/claim_checks.md`; stored missing date: `payment_date` value `None` with `status: "missing"` (`src/review/payments.py: extract_payment`).
8. Fine-tuning change and context example: `logs/meeting_roles.md` and `logs/meeting_predictions_*.jsonl` (compare the same `span_id`); handling of cancelled/unassigned/no deadline: `src/meetings/minutes.py: build`.
9. A's current reply date and old citation: `logs/scenario_checks.md` rows `revision`, `scope-b`; enforcement: `src/common/access.py: Vault`.
10. Optimisation: `logs/perf_before_after.md` (run counts, RAM, identical top-20, Recall/MRR); code `src/search/index.py: SparseIndex` (`impl="csr"` vs `"rank_bm25"`); test `tests/test_search.py::test_csr_bm25_matches_rank_bm25_scores_and_top_results`.
