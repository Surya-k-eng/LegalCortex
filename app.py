"""LegalCortex -- local legal research and client-evidence review.   Run:  streamlit run app.py

Tabs: Law search | Client evidence | Meeting minutes | Reliability & reports.
Public law is shared; client files, transcripts, minutes and cached results belong to the selected client only."""
from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from src import app_core as core
from src.common.access import AccessDenied, NotFound, Vault
from src.review import claims as CL
from src.review.payments import compare
from src.review.workspace import compare_documents, open_evidence

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="LegalCortex", layout="wide")


# ---------------------------------------------------------------- sidebar: client + settings
conn = core.open_db()
with st.sidebar:
    st.title("LegalCortex")
    client_label = st.radio("Client folder", ["None (public law only)", "Client A (matter-a)", "Client B (matter-b)"])
    client = {"None (public law only)": None, "Client A (matter-a)": "A", "Client B (matter-b)": "B"}[client_label]
    vault = Vault(conn, client)
    dense = st.selectbox("Dense model", [os.environ.get("LEGALCORTEX_DENSE", "sbert:BAAI/bge-small-en-v1.5"), "lsa"],
                         help="lsa is a small model-free fallback; bge-small needs its cached index")
    st.caption("Selecting a client only changes which private files are visible. Law is shared; no login is needed.")
    st.metric("App memory (RAM)", f"{core.rss_mib():.0f} MiB")


@st.cache_resource(show_spinner="Loading the law library and indexes...")
def get_public(dense_name: str) -> core.Public:
    return core.Public(dense_name)


def fail_box(err: dict):
    st.error(f"Step **{err.get('step')}** failed: {err.get('message')}")
    st.caption("Details are also stored in the app's ingest_log table for diagnosis.")


tab_law, tab_ev, tab_meet, tab_rel = st.tabs(["Law search", "Client evidence", "Meeting minutes", "Reliability & reports"])

# ---------------------------------------------------------------- 1. law search
with tab_law:
    pub = get_public(dense)
    cov = pub.corpus.coverage()
    st.caption(f"Indexed for Sparse and Dense (Hybrid reuses both): {cov['records']} records, {cov['words']:,} words, {cov['passages']:,} passages.")
    st.session_state.setdefault("q", "Can the court extend the time to deposit the balance sale consideration after a decree for specific performance?")
    if client == "A":
        if st.button("Use Client A's petition: derive the question from it"):
            d = core.derive_question(vault)
            if d.get("error"):
                fail_box({"step": "derive_question", "message": d["error"]})
            else:
                st.session_state["q"] = d["question"]; st.session_state["q_basis"] = d
        if b := st.session_state.get("q_basis"):
            st.caption(f"Derived from {b['document']}: " + " / ".join(f"“{' '.join(x['text'].split())}”" for x in b["basis"]))
    q = st.text_input("Legal question", key="q")
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Search method", ["hybrid", "sparse", "dense"])
    options = ["standard", "graph (adds linked passages)"] + [f"reranker: {c}" for c in pub.rerankers]
    mode_label = c2.selectbox("Improvement", options, help="Graph and reranker are separate options, so each can be compared with the standard search")
    mode = "graph" if mode_label.startswith("graph") else ("rerank:" + mode_label.split(": ")[1]) if mode_label.startswith("reranker") else "standard"
    k = c3.slider("Results", 3, 10, 5)
    with st.expander("Filters (applied before ranking)"):
        f1, f2 = st.columns(2)
        court = f1.selectbox("Court", [""] + pub.courts); dtype = f2.selectbox("Document type", [""] + pub.types)
        d1, d2 = st.columns(2)
        dfrom = d1.text_input("Decided from (YYYY-MM-DD)"); dto = d2.text_input("Decided to (YYYY-MM-DD)")
    filters = {k_: v for k_, v in {"court": court, "document_type": dtype, "decision_date_from": dfrom, "decision_date_to": dto}.items() if v}
    if st.button("Search", type="primary") and q.strip():
        out = core.search_public(pub, q, method=method, mode=mode, filters=filters, k=k)
        if out.get("error"):
            fail_box(out["error"])
        else:
            st.caption(f"{len(out['results'])} results in {out['seconds'] * 1000:.0f} ms; process RAM {out['rss_mib']:.0f} MiB"
                       + ("; stages: " + ", ".join(f"{a.replace('_s', '')} {b * 1000:.0f} ms" for a, b in out.get("stage_timings", {}).items()) if out.get("stage_timings") else ""))
            for n in out["notes"]:
                st.info(n)
            ans = core.short_answer(out["results"], q)
            st.markdown("#### Short answer")
            if not ans["answerable"]:
                st.warning(ans["message"])
            else:
                for c in ans["support"]:
                    st.write(f"{c['sentence']}  — *source: #{c['rank']} {c['title'][:50]}, `{c['passage_id'][-20:]}`*")
                if ans["against"]:
                    st.markdown("**Points that may cut against the client's position:**")
                    for c in ans["against"]:
                        st.write(f"{c['sentence']}  — *source: #{c['rank']} {c['title'][:50]}, `{c['passage_id'][-20:]}`*")
                st.caption(ans["message"])
            st.markdown("#### Ranked passages")
            for r in out["results"]:
                tag = f" · from graph ({r.get('hop')})" if r.get("source") == "graph" else ""
                with st.expander(f"#{r['rank']} {r['title'][:90]}  ·  {r['passage_id'][-24:]}{tag}", expanded=r["rank"] <= 2):
                    st.write(r["text"])
                    st.caption(f"record {r['document_id']} · characters {r['char_start']}-{r['char_end']}"
                               + (f" · page {r['pdf_page']}" if r.get("pdf_page") else ""))
                    if r.get("path"):
                        st.caption("graph path: " + " → ".join(map(str, r["path"])))

# ---------------------------------------------------------------- 2. client evidence
with tab_ev:
    if client is None:
        st.info("Choose Client A or Client B in the sidebar to open that client's files.")
    else:
        docs = core.client_documents(vault)
        st.subheader(f"Files of client {client}")
        st.dataframe([{"file": d["filename"], "type": d["doc_type"], "version": d["version"],
                       "newer copy exists": bool(d["superseded_by"])} for d in docs], hide_index=True)

        st.markdown("#### Ask this client's documents")
        iq = st.text_input("Question", "What amount and payment date do the documents state for INV-2026-017?", key="iq")
        replies = [d for d in docs if d["doc_type"] == "reply"]
        reply_id = None
        if len(replies) > 1:
            replies.sort(key=lambda d: d["version"])
            labels = {d["doc_id"]: f"{d['filename']} (version {d['version']}{', corrected' if not d['superseded_by'] else ', original'})" for d in replies}
            reply_id = st.selectbox("Reply to use now", list(labels), format_func=labels.get, key="replychoice")
        elif replies:
            reply_id = replies[0]["doc_id"]
        ans = core.answer_invoice(vault, iq, reply_id)
        for r in ans["documents"]:
            f = r["fields"]
            amt = f"INR {f['amount_paid']['value']:,}" if f["amount_paid"]["value"] else "missing"
            st.write(f"**{r['document']['filename']}** — {r['party']}: status {f['payment_status']['value'] or 'missing'}; amount {amt}; "
                     f"date {f['payment_date']['value'] or 'missing'}")
            ev = f["amount_paid"]["evidence"] or f["payment_date"]["evidence"]
            if ev:
                st.caption(f"“{' '.join(ev['text'].split())}” (page {ev['page']})")
        st.caption(ans["note"])

        petitions = [d for d in docs if d["doc_type"] == "petition"]
        if petitions and reply_id:
            st.markdown("#### Compare the two accounts")
            res = compare_documents(vault, petitions[0]["doc_id"], reply_id)
            if res["notice"]:
                st.warning(res["notice"])
            st.caption("from cache" if res["from_cache"] else "computed now")
            head = st.columns([1.2, 2, 2, 1.6])
            head[0].markdown("**Field**"); head[1].markdown(f"**Petition ({res['left']['party']})**")
            head[2].markdown(f"**Reply ({res['right']['party']})**"); head[3].markdown("**Comparison**")
            for row in res["rows"]:
                cols = st.columns([1.2, 2, 2, 1.6])
                cols[0].write(row["field"].replace("_", " "))
                for col, side, key in ((cols[1], "left", "L"), (cols[2], "right", "R")):
                    cell = row[side]
                    shown = "missing" if cell["value"] is None else (f"INR {cell['value']:,}" if row["field"] == "amount_paid" else str(cell["value"]).replace("_", " "))
                    if col.button(shown, key=f"{row['field']}{key}", disabled=cell["evidence"] is None, help="open the exact sentence"):
                        st.session_state["open_ev"] = cell["evidence"]
                cols[3].write(row["comparison"].replace("_", " "))
            if ev := st.session_state.get("open_ev"):
                try:
                    o = open_evidence(vault, ev)
                    st.markdown(f"**Evidence:** {o['filename']} (version {o['version']}), page {o['page']}, characters {o['start']}-{o['end']}")
                    st.markdown(core.highlight(o["page_text"], o["start"], o["end"]), unsafe_allow_html=True)
                    st.caption("A party's statement is shown as that party's assertion; it is not a court finding.")
                    if o["notice"]:
                        st.warning(o["notice"])
                except (AccessDenied, NotFound) as e:
                    fail_box({"step": "open_evidence", "message": str(e)})

        if client == "A":
            st.markdown("#### Check what a citation supports")
            cl_path = ROOT / "data/references/claim_checks.jsonl"
            if cl_path.exists():
                claims = CL.load_claims(cl_path)
                if st.button("Run the nine supplied test cases"):
                    results = CL.run_all(conn, claims); sc = CL.score(results, claims)
                    st.session_state["claim_run"] = (results, sc)
                if "claim_run" in st.session_state:
                    results, sc = st.session_state["claim_run"]
                    st.dataframe([{"case": r["claim_id"], "expected (scoring only)": x["expected"], "decision": r["decision"],
                                   "correct": x["correct"], "reason": r["reason"]} for r, x in zip(results, sc["rows"])], hide_index=True)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Accuracy", f"{sc['accuracy']:.0%}"); m2.metric("False acceptance", f"{sc['false_acceptance_rate']:.0%}")
                    m3.metric("Supported accepted", f"{sc['supported_accepted']}/{sc['supported_total']}")
                    d = sc["decision_counts"]
                    st.caption(f"Decisions: supported {d['supported']}, unsupported {d['unsupported']}, needs review {d['needs_review']}. "
                               "Limitation: rule-based, built while looking at these nine cases.")
            st.caption("Same statement, only the cited evidence changed (C03 → C04):")
            if claims_ok := (cl_path.exists()):
                byid = {c["claim_id"]: c for c in claims}
                cc = st.columns(2)
                for col, cid in zip(cc, ("C03", "C04")):
                    r = CL.check_claim(byid[cid], Vault(conn, "A"))
                    col.markdown(f"**{cid}** cites {byid[cid]['cited_evidence']['source_file'].split('/')[-1]}")
                    col.write(f"“{byid[cid]['claim']}”"); col.write(f"→ **{r['decision']}**: {r['reason']}")

# ---------------------------------------------------------------- 3. meeting minutes
with tab_meet:
    from src.meetings import store as ST
    if client != "A":
        st.info("Client A's meeting transcript, minutes and cached results are visible only when Client A is selected."
                if client is None else "Client B has no meeting transcript, and Client A's is not accessible from here.")
    else:
        mdl_dir = ROOT / "models" / "meeting_roles"

        @st.cache_resource(show_spinner="Loading the fine-tuned meeting model...")
        def get_predictor(path: str):
            return ST.load_predictor(path)
        doc_id = next(d["doc_id"] for d in vault.list_documents() if d["doc_type"] == "transcript")
        try:
            predictor = get_predictor(str(mdl_dir))
            out = ST.minutes_for(vault, doc_id, predictor)
        except ST.ModelUnavailable as e:
            out = {"ok": False, "error": {"step": "model_load", "message": str(e)}}
        if not out["ok"]:
            fail_box(out.get("error") or {"step": "minutes", "message": "; ".join(out.get("problems", []))})
        else:
            left, right = st.columns([1, 1])
            with left:
                st.subheader("Transcript with predicted roles")
                for r in out["roles"]:
                    sp = next(s for s in ST.supplied_spans("data/meetings/client_a_meeting.txt")["spans"] if s["span_id"] == r["span_id"])
                    st.markdown(f"`{r['role']}` {'⚠️' if r['confidence'] < 0.6 else ''} **{sp['speaker']}**: {sp['text']}")
            with right:
                st.subheader("Minutes")
                st.markdown(out["markdown"])
                st.caption("Each quote is the transcript text at its stored offsets. Owner/deadline show 'not stated' unless the transcript states them. "
                           "⚠️ = model confidence below 0.6." + (" (cached)" if out.get("from_cache") else ""))
        rep = ROOT / "logs" / "meeting_roles.md"
        if rep.exists():
            with st.expander("Initial vs fine-tuned model (public_eval, macro-F1)"):
                st.markdown(rep.read_text(encoding="utf8"))

# ---------------------------------------------------------------- 4. reliability + reports
with tab_rel:
    st.subheader("Client separation check")
    st.write(f"Selected: **{client or 'nobody'}**. Visible scopes: `{', '.join(vault.allowed_scopes)}`.")
    leak = "A-CEDAR-741" in vault.visible_text()
    st.write("Client A's unique test string is visible to this selection: " + ("**YES**" if leak else "no"))
    a_ids = [r[0] for r in conn.execute("SELECT doc_id FROM documents WHERE scope='client_A'")]
    if st.button("Try to open Client A's petition and transcript with the current selection"):
        for d in a_ids:
            try:
                vault.get_document(d); st.success(f"{d}: opened (allowed for this selection)")
            except AccessDenied as e:
                st.error(f"{d}: refused — {e}")

    st.subheader("Simulate a failure")
    fc1, fc2 = st.columns(2)
    if fc1.button("Register an unreadable PDF"):
        r = core.simulate_unreadable_file(conn)
        st.error(f"{r['status']}: {r['message']}"); st.json(r)
    if fc2.button("Make the meeting model unavailable"):
        st.error(core.simulate_model_unavailable()["message"]); st.json(core.simulate_model_unavailable())

    st.subheader("Measured reports")
    for name in ("benchmark.md", "rerank_training.md", "rerank_eval.md", "graph_experiment.md", "claim_checks.md", "meeting_roles.md"):
        f = ROOT / "logs" / name
        if f.exists():
            with st.expander(name):
                st.markdown(f.read_text(encoding="utf8"))
