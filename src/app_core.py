"""app_core.py -- everything the UI does that is not drawing: opening the database, public search (usual / graph /
reranker), the client-scoped invoice question, failure simulation and small timing helpers.  Testable without Streamlit."""
from __future__ import annotations

import html
import os
import re
import tempfile
import time
from pathlib import Path

from .common.access import AccessDenied, NotFound, Vault
from .common.db import connect
from .review.payments import extract_payment

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "storage" / "legalcortex.db"
CLIENT_MEETING = {"client_A": "data/meetings/client_a_meeting.txt"}      # transcripts owned by a client
INVOICE_ID = re.compile(r"\b[A-Z]{2,5}-\d{4}-\d{2,}\b")


def rss_mib() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except Exception:
        return float("nan")


def timed(fn, *a, **k):
    t = time.perf_counter(); out = fn(*a, **k)
    return out, time.perf_counter() - t


def open_db(path=DB_PATH):
    """Open the database and make sure the required client files and client transcripts are registered (idempotent)."""
    from .ingest.register import load_required
    from .meetings.store import register_transcript
    conn = connect(path)
    if conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0:
        load_required(conn, ROOT)
    for scope, rel in CLIENT_MEETING.items():
        if (ROOT / rel).exists():
            register_transcript(conn, rel, scope, ROOT)
    return conn


# ------------------------------------------------------------------ public law search
class Public:
    """The shared law library: corpus, indexes, graph and (if frozen) the rerankers.  Never holds client text."""

    def __init__(self, dense: str):
        from .corpus.chunker import read_corpus
        from .graph.build import build
        from .graph.retrieve import GraphRetriever
        from .search.index import Corpus, DenseIndex, Searcher, SparseIndex
        recs = read_corpus()
        self.corpus = Corpus.build(recs)
        self.titles = {r["document_id"]: r["title"] for r in recs}
        self.searcher = Searcher(self.corpus, SparseIndex(self.corpus), DenseIndex(self.corpus, dense))
        G, links, _ = build(recs)
        self.graph = GraphRetriever(self.corpus, G, links)
        self.dense = dense
        self.rerankers = {}
        from .rerank import model as M
        for cfg in M.CONFIGS:
            f = ROOT / "models" / f"reranker_{cfg}.json"
            if f.exists():
                self.rerankers[cfg] = M.load(f)
        self.courts = sorted({r.get("court") for r in recs if r.get("court")})
        self.types = sorted({r.get("document_type") for r in recs if r.get("document_type")})


def search_public(pub: Public, query: str, *, method="hybrid", mode="standard", filters=None, k=5) -> dict:
    """mode: standard | graph | rerank:<config>.  Returns results plus timing/memory of THIS request."""
    t0 = time.perf_counter(); out = {"mode": mode, "method": method, "notes": []}
    if mode == "graph":
        from .graph.retrieve import search_with_graph
        r = search_with_graph(pub.searcher, pub.graph, method, query, filters, use_graph=True, k=k)
        res = r["results"]
        if r["graph"] and r["graph"].get("dropped"):
            out["notes"].append(f"{len(r['graph']['dropped'])} graph candidates were dropped by the filters")
    elif mode.startswith("rerank:"):
        from .rerank.evaluate import rerank
        cfg = mode.split(":", 1)[1]
        if cfg not in pub.rerankers:
            out["error"] = {"step": "reranker_load", "message": f"no frozen reranker '{cfg}' (run: python -m src.rerank.train)"}
            out["results"] = []; return out
        res = rerank(pub.searcher, pub.rerankers[cfg], query, filters)[:k]
        out["notes"].append("reranked the Hybrid top 20 with the frozen model; shown rank is the reranked rank")
    else:
        res, T = pub.searcher.search(method, query, filters, k=k); out["stage_timings"] = T
    out["results"] = [dict(r, title=pub.titles.get(r["document_id"], r["document_id"])) for r in res[:k]]
    out["seconds"] = time.perf_counter() - t0; out["rss_mib"] = rss_mib()
    return out


# ------------------------------------------------------------------ client documents
def client_documents(vault: Vault) -> list[dict]:
    """The selected client's own PDFs (all versions) -- never shared law, never another client."""
    if vault.client is None:
        return []
    return [d for d in vault.list_documents(include_superseded=True) if d["scope"] == vault.client and d["source_format"] == "pdf"]


def answer_invoice(vault: Vault, question: str, reply_doc_id: str | None = None) -> dict:
    """'What amount and payment date do its documents state for INV-...?'  Reads only this client's documents.
    For client A the reply chosen by the lawyer is used; older copies are not mixed in."""
    docs = client_documents(vault)
    wanted = INVOICE_ID.findall(question)
    rows = []
    for d in docs:
        if d["doc_type"] == "reply" and reply_doc_id and d["doc_id"] != reply_doc_id and d["family_id"] == next(
                (x["family_id"] for x in docs if x["doc_id"] == reply_doc_id), None):
            continue                                              # another copy of the chosen reply
        page = vault.get_page(d["doc_id"], 1)
        if wanted and not all(w in page["text"] for w in wanted):
            continue
        rows.append(extract_payment(d, page))
    return {"client": vault.client, "invoice_ids": wanted, "documents": rows,
            "note": "These are assertions in the client's own documents; they are not findings that a payment occurred."}


def highlight(page_text: str, start: int, end: int) -> str:
    return (html.escape(page_text[:start]) + "<mark>" + html.escape(page_text[start:end]) + "</mark>" + html.escape(page_text[end:])
            ).replace("\n", "<br>")


# ------------------------------------------------------------------ failures (simulated on purpose)
def simulate_unreadable_file(conn) -> dict:
    """Register a deliberately broken 'PDF' and report what the app says and what was logged."""
    from .ingest.register import register_pdf
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "unreadable_test.pdf"; bad.write_bytes(b"%PDF-1.7\n this is not a real pdf \x00\x01\x02")
        res = register_pdf(conn, bad, scope="shared", doc_type="statute", pages=(1,))
    log = [dict(r) for r in conn.execute("SELECT ts, level, step, message FROM ingest_log WHERE message LIKE '%unreadable_test%' "
                                         "ORDER BY rowid DESC LIMIT 3")]
    return {"status": res.status, "message": res.message, "failed_step": res.message.split(":")[0] if res.message else None, "log": log}


def simulate_model_unavailable() -> dict:
    from .meetings.store import ModelUnavailable, load_predictor
    try:
        load_predictor(ROOT / "models" / "meeting_roles_MISSING_ON_PURPOSE")
    except ModelUnavailable as e:
        return {"status": "failed", "failed_step": "model_load", "message": str(e),
                "limited_result": "Role labels are unavailable; the transcript and supplied spans are still shown without predicted roles."}
    return {"status": "unexpectedly loaded"}


# ------------------------------------------------------------------ petition-derived question and short answer
_AGAINST = re.compile(r"\b(barred|not maintainable|no longer|voluntar\w+|accord and satisfaction|discharge\w*|estop\w*|dismiss\w+|"
                      r"cannot|not entitled|time-?barred|limitation|waive\w*)\b", re.I)


def derive_question(vault: Vault) -> dict:
    """Read the selected client's petition and phrase its main legal issue as a search question (no typing needed).
    Rule: unpaid money claimed + a no-dues certificate disputed  ->  the contractor's-claim question; otherwise the petition's
    first claim sentence is used verbatim."""
    from .review.textutil import norm, sentences
    pet = next((d for d in client_documents(vault) if d["doc_type"] == "petition"), None)
    if pet is None:
        return {"error": "this client has no petition"}
    page = vault.get_page(pet["doc_id"], 1)["text"]
    sents = sentences(page); n = norm(page)
    claims_unpaid = re.search(r"unpaid|outstanding|balance", n) is not None
    nodues = re.search(r"no[- ]dues certi\w+", n) is not None
    disputes = re.search(r"not voluntary|disput|under (?:pressure|duress)|coerc", n) is not None
    if claims_unpaid and nodues and disputes:
        q = "Can a contractor claim unpaid money if they dispute the no-dues certificate they signed?"
        basis = [s for s in sents if re.search(r"unpaid|no[- ]dues|voluntary", norm(s.text))][:3]
    else:
        basis = sents[:1]; q = basis[0].text if basis else ""
    return {"question": q, "document": pet["filename"], "basis": [{"page": 1, "start": s.start, "end": s.end, "text": s.text} for s in basis]}


def short_answer(results: list[dict], question: str, max_sentences: int = 4) -> dict:
    """Extractive answer: the best-matching sentences of the top results, each linked to its passage.  If nothing matches
    well, say so.  No sentence is written by a model, so every statement is the source's own."""
    from .search.index import tokenize
    from .review.textutil import sentences
    qt = set(tokenize(question)); cand = []
    for r in results[:5]:
        for s in sentences(r["text"]):
            tt = set(tokenize(s.text))
            if len(tt) < 6 or not qt:
                continue
            cov = len(qt & tt) / len(qt)
            cand.append({"sentence": " ".join(s.text.split()), "score": cov * (1.0 - 0.06 * (r["rank"] - 1)), "cov": cov,
                         "passage_id": r["passage_id"], "rank": r["rank"], "title": r.get("title", ""),
                         "against": bool(_AGAINST.search(s.text))})
    cand.sort(key=lambda c: -c["score"])
    if not cand or cand[0]["cov"] < 0.25:
        return {"answerable": False, "message": "The retrieved passages do not contain a sentence that addresses this question; I will not guess.",
                "support": [], "against": []}
    pick, seen = [], set()
    for c in cand:
        if c["sentence"] not in seen and c["cov"] >= 0.2:
            pick.append(c); seen.add(c["sentence"])
        if len(pick) == max_sentences:
            break
    against = [c for c in cand if c["against"] and c["sentence"] not in seen and c["cov"] >= 0.15][:2]
    return {"answerable": True, "support": pick, "against": against,
            "message": "Sentences below are quoted from the retrieved passages; open the linked passage to read it in context."}
