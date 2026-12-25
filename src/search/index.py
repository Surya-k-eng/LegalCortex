"""index.py -- Sparse (BM25), Dense (embeddings) and Hybrid (RRF) search over the passages.

All three search the SAME passages (src/corpus/chunker.py) built from ALL 244 records.
Hybrid reuses the sparse and dense indexes; nothing is rebuilt for it.

Dense backends (chosen with a string):
    sbert:BAAI/bge-small-en-v1.5      real embedding model (needs sentence-transformers + a one-time download)
    sbert:sentence-transformers/all-MiniLM-L6-v2
    lsa                               no download: TF-IDF + truncated SVD (a classic dense baseline)

Filters (court / date / document type) are applied BEFORE ranking, so excluded passages can never
appear and never use up a top-k slot.  A record with MISSING metadata cannot be shown to satisfy a
filter on that field, so it is excluded and counted (see Corpus.filter_report).
"""
from __future__ import annotations

import hashlib
import pickle
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..corpus.chunker import chunk_record, read_corpus

ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = ROOT / "storage" / "indexes"
DEFAULT_DENSE = "sbert:BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60

_STOP = frozenset("""a an and are as at be by for from has have in is it its of on or that the this to was were
will with which who whom whose what when where how does do did can could may might shall should would not no
than then there these those their they them he she his her we our you your i if but so such any all each
other also into upon under over between""".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

try:                                   # Porter stemmer: 'impossible'/'impossibility' -> 'imposs'
    from functools import lru_cache
    from nltk.stem import PorterStemmer
    _ps = PorterStemmer()
    _stem = lru_cache(maxsize=200_000)(_ps.stem)
except Exception:                      # nltk missing: still works, just without stemming
    _stem = lambda w: w


def tokenize(text: str) -> list[str]:
    """Lowercase words, stop-words removed, Porter-stemmed.  A hyphenated word yields its parts AND the joined
    form ('time-barred' -> time, bar, timebar) because judgments spell it both ways ('timebarred')."""
    out: list[str] = []
    for w in _TOKEN.findall(text.lower()):
        parts = w.split("-")
        words = parts + ["".join(parts)] if len(parts) > 1 else parts
        out += [_stem(x) for x in words if x not in _STOP]
    return out


# ---------------------------------------------------------------------------
# Corpus: passages + per-passage record metadata, in memory
# ---------------------------------------------------------------------------
@dataclass
class Corpus:
    records: list[dict]
    pid: list[str] = field(default_factory=list)
    record_id: list[str] = field(default_factory=list)
    start: np.ndarray = None
    end: np.ndarray = None
    text: list[str] = field(default_factory=list)
    court: list = field(default_factory=list)
    date: list = field(default_factory=list)
    doc_type: list = field(default_factory=list)
    pdf_page: list = field(default_factory=list)

    @classmethod
    def build(cls, records: list[dict]) -> "Corpus":
        c = cls(records)
        s, e = [], []
        for r in records:
            for p in chunk_record(r):
                c.pid.append(p.passage_id); c.record_id.append(p.record_id)
                s.append(p.char_start); e.append(p.char_end); c.text.append(p.text)
                c.court.append(r.get("court")); c.date.append(r.get("decision_date"))
                c.doc_type.append(r["document_type"]); c.pdf_page.append(p.pdf_page)
        c.start, c.end = np.array(s), np.array(e)
        return c

    def __len__(self) -> int:
        return len(self.pid)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256("\n".join(self.pid).encode()).hexdigest()[:12]

    def coverage(self) -> dict:
        return {"records": len(self.records),
                "words": sum(len(r["text"].split()) for r in self.records),
                "passages": len(self)}

    def mask(self, f: dict | None) -> np.ndarray:
        """Boolean mask of passages that satisfy the filter dict (None / missing keys = no filter)."""
        f = f or {}
        m = np.ones(len(self), dtype=bool)
        if f.get("court"):
            m &= np.array([c == f["court"] for c in self.court])
        if f.get("document_type"):
            m &= np.array([t == f["document_type"] for t in self.doc_type])
        if f.get("decision_date_to"):
            m &= np.array([d is not None and d <= f["decision_date_to"] for d in self.date])
        if f.get("decision_date_from"):
            m &= np.array([d is not None and d >= f["decision_date_from"] for d in self.date])
        return m

    def filter_report(self, f: dict | None) -> dict:
        """How a filter changed the searchable set, incl. records excluded only because metadata is missing."""
        f = f or {}
        m = self.mask(f)
        missing = set()
        for r in self.records:
            for key, fld in (("court", "court"), ("decision_date_to", "decision_date"),
                             ("decision_date_from", "decision_date")):
                if f.get(key) and r.get(fld) is None:
                    missing.add(r["document_id"])
        return {"passages_searchable": int(m.sum()), "passages_total": len(self),
                "records_excluded_missing_metadata": sorted(missing)}


# ---------------------------------------------------------------------------
# Sparse: BM25
# ---------------------------------------------------------------------------
class SparseIndex:
    """BM25 (Okapi, k1=1.5, b=0.75, idf floor 0.25*mean idf -- the same formula as rank_bm25.BM25Okapi).

    impl="csr"       (default) term weights are precomputed once into a sparse matrix; a query only touches the columns of
                     its own terms.  Scores are identical to rank_bm25 (tests/test_search.py checks to 1e-9).
    impl="rank_bm25" the original library implementation: for EVERY query term it loops over every passage in Python.
                     Kept as the 'before' in the performance comparison (src/perf/measure.py)."""
    K1, B, EPS = 1.5, 0.75, 0.25

    def __init__(self, corpus: Corpus, impl: str = "csr"):
        self.impl = impl
        self.tokens = [tokenize(t) for t in corpus.text]
        if impl == "rank_bm25":
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi(self.tokens)
        elif impl == "csr":
            self._build_csr()
        else:
            raise ValueError(f"unknown sparse impl {impl!r}")

    def _build_csr(self):
        import math
        import scipy.sparse as sp
        vocab, rows, cols, vals = {}, [], [], []
        dl = np.array([len(t) for t in self.tokens], dtype=np.float64)
        for d, toks in enumerate(self.tokens):
            counts: dict[int, int] = {}
            for w in toks:
                j = vocab.setdefault(w, len(vocab)); counts[j] = counts.get(j, 0) + 1
            rows += [d] * len(counts); cols += counts.keys(); vals += counts.values()
        n, V = len(self.tokens), len(vocab)
        tf = sp.csr_matrix((np.array(vals, dtype=np.float64), (rows, cols)), shape=(n, V))
        df = np.bincount(tf.indices, minlength=V).astype(np.float64)
        idf = np.log(n - df + 0.5) - np.log(df + 0.5)
        idf = np.where(idf < 0, self.EPS * idf.mean(), idf)               # rank_bm25: floor negatives at eps * average idf
        avgdl = dl.sum() / n
        norm = self.K1 * (1 - self.B + self.B * dl / avgdl)               # per passage
        tf = tf.tocoo()
        w = idf[tf.col] * tf.data * (self.K1 + 1) / (tf.data + norm[tf.row])
        self.vocab = vocab
        self.W = sp.csc_matrix((w, (tf.row, tf.col)), shape=(n, V))        # column slices = postings of one term
        self.n = n

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        if not q:
            return np.zeros(len(self.tokens))
        if self.impl == "rank_bm25":
            return np.asarray(self.bm25.get_scores(q), dtype=np.float64)
        from collections import Counter
        c = Counter(w for w in q if w in self.vocab)                      # a repeated query term counts repeatedly, as in rank_bm25
        if not c:
            return np.zeros(self.n)
        cols = np.fromiter((self.vocab[w] for w in c), dtype=np.int64)
        return np.asarray(self.W[:, cols] @ np.fromiter(c.values(), dtype=np.float64))


# ---------------------------------------------------------------------------
# Dense: sentence-transformers or LSA
# ---------------------------------------------------------------------------
class DenseIndex:
    def __init__(self, corpus: Corpus, backend: str = DEFAULT_DENSE, *, use_cache: bool = True,
                 batch_size: int = 32, max_seq_length: int = 320):
        self.backend, self.n = backend, len(corpus)
        self.cache_hit, self.timings = False, {}
        slug = re.sub(r"[^A-Za-z0-9]+", "_", backend).strip("_")
        self.path = INDEX_DIR / f"dense_{slug}_{corpus.fingerprint}.pkl"
        if use_cache and self.path.exists():
            t = time.perf_counter()
            with open(self.path, "rb") as f:
                saved = pickle.load(f)
            self.emb, self.model_state = saved["emb"], saved.get("state")
            self.timings["load_cache_s"] = time.perf_counter() - t
            self.cache_hit = True
        else:
            t = time.perf_counter()
            self.emb, self.model_state = self._build(corpus.text, batch_size, max_seq_length)
            self.timings["build_s"] = time.perf_counter() - t
            if use_cache:
                INDEX_DIR.mkdir(parents=True, exist_ok=True)
                t = time.perf_counter()
                with open(self.path, "wb") as f:
                    pickle.dump({"emb": self.emb, "state": self.model_state if backend == "lsa" else None}, f)
                self.timings["save_cache_s"] = time.perf_counter() - t
        self._model = None
        self.dim = self.emb.shape[1]

    # -- building ----------------------------------------------------------
    def _build(self, texts, batch_size, max_seq_length):
        if self.backend == "lsa":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.5,
                                  ngram_range=(1, 2), max_features=150_000, dtype=np.float32)
            X = vec.fit_transform(texts)
            svd = TruncatedSVD(n_components=256, random_state=0)
            Z = svd.fit_transform(X).astype(np.float32)
            return _l2(Z), (vec, svd)
        if not self.backend.startswith("sbert:"):
            raise ValueError(f"unknown dense backend {self.backend!r}; use 'sbert:<model>' or 'lsa'")
        model = self._load_sbert(max_seq_length)
        emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
        return emb.astype(np.float32), None

    def _load_sbert(self, max_seq_length=320):
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(self.backend.split(":", 1)[1], device="cpu")
        m.max_seq_length = max_seq_length
        return m

    # -- querying ----------------------------------------------------------
    def encode_query(self, query: str) -> np.ndarray:
        if self.backend == "lsa":
            vec, svd = self.model_state
            return _l2(svd.transform(vec.transform([query])).astype(np.float32))[0]
        if self._model is None:
            self._model = self._load_sbert()
        name = self.backend.lower()
        q = (BGE_QUERY_PREFIX + query) if "bge" in name and "en" in name else query
        return self._model.encode([q], normalize_embeddings=True, show_progress_bar=False,
                                  convert_to_numpy=True)[0].astype(np.float32)

    def scores_from_vec(self, qv: np.ndarray) -> np.ndarray:
        return self.emb @ qv


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


# ---------------------------------------------------------------------------
# Hybrid: Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
def rrf(rank_lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(p) = sum over lists of 1 / (k + rank).  Ranks start at 1."""
    score: dict[int, float] = {}
    for lst in rank_lists:
        for r, idx in enumerate(lst, start=1):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + r)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


def _top(scores: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
    s = np.where(mask, scores, -np.inf)
    n = min(n, int(mask.sum()))
    if n <= 0:
        return []
    idx = np.argpartition(-s, n - 1)[:n]
    return [int(i) for i in idx[np.argsort(-s[idx], kind="stable")]]


class Searcher:
    """Holds the corpus and both indexes; search(method, query, filters) -> (results, stage timings)."""

    def __init__(self, corpus: Corpus, sparse: SparseIndex, dense: DenseIndex):
        self.corpus, self.sparse, self.dense = corpus, sparse, dense

    def search(self, method: str, query: str, filters: dict | None = None, k: int = 20, pool: int = 100):
        c, T = self.corpus, {}
        t0 = time.perf_counter()
        mask = c.mask(filters); T["filter_s"] = time.perf_counter() - t0
        lists, final = {}, None
        if method in ("sparse", "hybrid"):
            t = time.perf_counter(); sc = self.sparse.scores(query); T["sparse_score_s"] = time.perf_counter() - t
            t = time.perf_counter(); lists["sparse"] = _top(sc, mask, pool); T["sparse_rank_s"] = time.perf_counter() - t
        if method in ("dense", "hybrid"):
            t = time.perf_counter(); qv = self.dense.encode_query(query); T["dense_encode_s"] = time.perf_counter() - t
            t = time.perf_counter(); ds = self.dense.scores_from_vec(qv); lists["dense"] = _top(ds, mask, pool)
            T["dense_score_rank_s"] = time.perf_counter() - t
        if method == "sparse":
            final = [(i, float(sc[i])) for i in lists["sparse"]]
        elif method == "dense":
            final = [(i, float(ds[i])) for i in lists["dense"]]
        elif method == "hybrid":
            t = time.perf_counter(); final = rrf([lists["sparse"], lists["dense"]]); T["fuse_s"] = time.perf_counter() - t
        else:
            raise ValueError(f"unknown method {method!r}")
        T["total_s"] = time.perf_counter() - t0
        out = []
        for rank, (i, s) in enumerate(final[:k], start=1):
            out.append({"rank": rank, "score": s, "passage_id": c.pid[i], "document_id": c.record_id[i],
                        "char_start": int(c.start[i]), "char_end": int(c.end[i]), "text": c.text[i],
                        "pdf_page": c.pdf_page[i]})
        return out, T


def load_corpus(path=None) -> Corpus:
    from ..corpus.chunker import DEFAULT_CORPUS
    return Corpus.build(read_corpus(path or DEFAULT_CORPUS))
