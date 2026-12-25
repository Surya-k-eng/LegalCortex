# LegalCortex

Local, CPU-only legal research and client-evidence assistant (Applied AI assignment). No paid API, no account, no internet at run time
(the first run downloads two small public models from Hugging Face, see "Downloads").

## AI assistance, reused libraries, unfinished work
- **AI help:** The author designed and directed the project: decided the architecture and the approach for each task after weighing alternative methods,
  models and embeddings, orchestrated the build, chose what to keep or drop, and ran every training run and measurement on their own laptop.
  These decisions came from the author's own research, with Claude (Anthropic) used for brainstorming and reasoning through the options.
  Claude wrote most of the boilerplate code, the tests and the whole Streamlit UI, suggested the 61 reranker labels and drafted this README.
  The author ran and reviewed the results. **Label checking:** every label starts `ai_suggested: true, human_verified: false`;
  `python -m src.rerank.verify` records the author's own check, and `logs/rerank_training.md` prints how many of the 61 were human-verified
  (only labels it lists as human-verified count as checked; the rest are AI suggestions).
- **Libraries / models reused:** PyMuPDF, rank_bm25 (kept only as the 'before' in the speed test), sentence-transformers + `BAAI/bge-small-en-v1.5`
  (dense search and the meeting-role encoder), Hugging Face transformers/torch, networkx, scipy, NLTK (Porter stemmer), Streamlit.
- **Unfinished / limits:** claim checker and payment extractor are rule-based and were tuned while looking at the nine supplied claims (see
  `logs/claim_checks.md` for the score and the limitation); the reranker has only 61 labelled pairs and a 4-question validation set, so
  model selection is weak; the graph covers 11 public records and made one supplied case worse (Q01); the petition-derived question uses a
  rule (unpaid money + disputed no-dues certificate), not a model; OCR/Hindi extraction follows the supplied foundation code.

## Requirements
Python 3.11+ (tested 3.13/3.14), 8 GB RAM is enough (peak about 450-700 MiB for search, 686-700 MiB in the speed test; the dense model and meeting training need several GB, so close other apps on an 8 GB machine), CPU only.
Tesseract is needed only for the OCR step of ingestion.  `python -m venv .venv`, activate, `pip install -r requirements.txt`.

## Data layout
Put the supplied files exactly as delivered under `data/` (`data/clean_corpus/documents.jsonl`, `splits.jsonl`, `data/matters/`, `data/meetings/`,
`data/references/`, `data/queries/...`). `data/training/pairs.jsonl` (61 labelled pairs) and `data/training/review.md` are ours.

## Run the app
`streamlit run app.py`  — tabs: Law search (Sparse/Dense/Hybrid, filters, graph, rerankers, short answer with source links), Client evidence
(payment comparison, claim checks, corrected-reply switch), Meeting minutes (Client A), Reliability & reports (client separation test,
simulated failures, all logs).  Reset the demo: `Remove-Item -Recurse -Force storage` (PowerShell) / `rm -rf storage`; the app re-registers
the client files on start-up.

## Prepare indexes (one-time) and measure
| step | command | time on the 8-core laptop |
|---|---|---|
| chunk + BM25 + dense (cached) + score Q01-Q10 | `python -m src.search.benchmark` | dense build 1,340 s once (5.4 passages/s), then cache load |
| graph on/off, three questions | `python -m src.graph.experiment` | seconds |
| reranker labels check | `python -m src.rerank.verify` | author's time |
| train + freeze both rerankers (ablation) | `python -m src.rerank.train` | seconds |
| rerank Hybrid top 20, Q01-Q10 | `python -m src.rerank.evaluate` | seconds |
| fine-tune meeting-role model + initial vs fine-tuned scores | `python -m src.meetings.train` | about 45-50 min (3 epochs, about 15 min each) |
| Client A minutes from the trained model | `python -m src.meetings.store` | seconds |
| payment comparison and nine claim checks | `python -m src.review.claims` | seconds |
| five scenario checks (duplicate, revision, scope A/B, failure) | `python -m src.perf.scenarios` | seconds |
| before/after speed test | `python -m src.perf.measure` | about 1 min |
| all tests | `python -m pytest -q tests` | about 1.5 min |

Outputs land in `logs/` (`benchmark.md`, `graph_experiment.md`, `rerank_training.md`, `rerank_eval.md`, `meeting_roles.md`, `claim_checks.md`,
`scenario_checks.md`, `perf_before_after.md`) and `models/` (`reranker_pointwise.json`, `reranker_pairwise.json`, `meeting_roles/`).
Checkpoints are small (rerankers: a few hundred bytes; meeting model about 130 MB) -- if too big to ZIP, host it and re-create it with
`python -m src.meetings.train` (no other download than `BAAI/bge-small-en-v1.5`).  `logs/` is git-ignored: use `git add -f logs`.

## Downloads
`BAAI/bge-small-en-v1.5` (about 130 MB) on first use of the Dense index / meeting model. Nothing else.

## How it is built (and why)
- **Chunks:** sentence-aware, 1,200-character target, 1,600 maximum, one-sentence overlap; each passage keeps record id + character offsets, so a result
  can be highlighted in the source (`src/corpus/chunker.py`).  7,172 passages from 244 records / 1,000,000 words.
- **Search:** BM25 (stemmed) / bge-small dense / Reciprocal Rank Fusion; filters (court, document type, date) are applied before ranking.  Measured
  on Q01-Q10 with bge-small: Sparse Recall@5 0.70 MRR@5 0.65; Dense 0.70 / 0.42; Hybrid 0.70 / 0.53 (`logs/benchmark.md`).
- **Graph:** 11 public records; mentions / defined_in / cites links, each with its supporting sentence; reserves 2 of the top 5 slots.  On Q09, Q01 and Q02
  it did not help: Recall@5 0.67 -> 0.33 and MRR@5 0.25 -> 0.17 on average; Q01 fell 1.00 -> 0.00 Recall@5 because reserved graph slots displaced a correct passage.
- **Reranker:** a small linear model over 7 features (BM25, dense score, term/bigram/sentence/number coverage, length), trained pointwise vs pairwise
  (the one changed variable is the loss), chosen on held-out case families (pointwise won), then retrained and frozen.
  On Q01-Q10 (Hybrid top 20), Recall@5 / MRR@5: Hybrid 0.70 / 0.53, pointwise 0.60 / 0.60, pairwise 0.60 / 0.48.
- **Client evidence:** text is read from the document's own page text; every extracted value keeps sentence, page and offsets and is labelled as that
  party's assertion, never a court finding; a missing date stays `missing` and is never borrowed from an invoice or due date.
- **Meetings:** one fine-tuned encoder labels each supplied span from the span plus 2 previous and 1 next span; minutes quote the transcript and
  say `not stated` for any owner or deadline the transcript does not give; a recommendation never becomes an action by itself.
  Macro-F1 on `public_eval`: 0.060 before fine-tuning, 0.836 after 3 epochs (3,893 training spans; epoch chosen on dev).
- **Client separation:** `src/common/access.py` (`Vault`) is the only door to client data; every document, page, cached result and minutes artifact has
  a scope and a Vault opened for one client (or none) cannot read another's.  Checked by `tests/test_review.py`, `tests/test_meetings.py`,
  `tests/test_app_core.py` and `logs/scenario_checks.md`.
- **Failures:** an unreadable file or missing model produces a named failed step, a message in the UI and a row in the `ingest_log` table, not a crash.

## Speed, memory and growth
One change was tested: BM25 scoring moved from rank_bm25 (a Python loop over every passage for each query term) to a precomputed sparse matrix with the
same formula (scores equal to 1e-9; top-20 lists identical).  `logs/perf_before_after.md` reports the before/after of one Hybrid request over all
ten cases with run counts, RAM and quality.  Measured: median Hybrid request 73.7 -> 38.5 ms, BM25 stage 29.7 -> 0.38 ms, 50 timed requests per variant,
identical top-20, Recall@5 0.70 and MRR@5 0.525 unchanged.  Reused results are faster than first requests: the comparison cache and minutes cache are keyed by file
hash, so a different copy (v1 vs v2) is never answered from the other's cache.
If the library grew 10x: the dense index build (linear, about 3.7 hours at the measured 5.4 passages/s) would hurt first; BM25 and the dense
matrix product grow linearly but stay in milliseconds; RAM growth is mostly the tokenised passages kept in Python.  A GPU would help the dense
build and meeting-model training, not BM25; beyond about 1M passages an approximate-nearest-neighbour index would be needed.

## Assumptions
Client A/B selection stands in for access control (no login). A party's statement is always reported as an assertion. Public evaluation cases,
reference passages and cases are excluded from reranker training (tested in `tests/test_rerank.py`); the meeting model trains on `train.jsonl` only,
tunes on `dev.jsonl` and is scored once on `public_eval.jsonl`.