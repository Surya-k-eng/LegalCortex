"""retrieve.py -- graph retrieval: follow links from the usual search results and add useful passages beside them.

How a graph search works (fixed before any result was looked at):
  1. Take the usual search results (same method, same filters) and the SEEDS = its top 5 passages.
  2. A link is followed only if its supporting sentence lies inside a seed passage (or, for 'cited by' and
     'statute -> judgments', the seed passage holds the other end of the link):
        judgment passage --mentions--> section --defined_in--> statute passage      (statute text)
        judgment passage --mentions--> section <--mentions-- other judgment passage (same section elsewhere)
        judgment passage --cites-----> cited judgment                               (document-level)
        judgment passage <--cites----- citing judgment passage                      (document-level, reverse)
        statute passage  --defined_in--> section <--mentions-- judgment passage
  3. At the far end the passage is the best-ranked (by the SAME retriever, no filters, so ranks are comparable)
     passage overlapping the supporting sentence.  The graph chooses documents/places; the retriever picks passage.
  4. Every candidate must pass the SAME court / date / type filters as the usual search; a link can never be a way
     around a filter.  Candidates that fail are dropped and counted with the reason (see `dropped`).
  5. Merge: top 5 = usual ranks 1-3 + up to 2 graph passages (best seed first); empty graph slots go back to the
     usual ranks 4-5.  Ranks beyond 5 are the usual order.  (2 reserved slots is a fixed design choice.)
Private client files are never in the graph, so a link cannot reach another client's file.
"""
from __future__ import annotations

from collections import defaultdict

from .build import case_key

HOP_PRIORITY = {"section->statute": 0, "statute<-section->judgment": 1, "cites": 2, "cited_by": 3, "co-mention": 4}
RESERVED_SLOTS = 2


def _overlap(a0, a1, b0, b1) -> bool:
    return min(a1, b1) > max(a0, b0)


class GraphRetriever:
    def __init__(self, corpus, G, links):
        self.c, self.G, self.links = corpus, G, links
        self.idx = {pid: i for i, pid in enumerate(corpus.pid)}
        self.by_rec = defaultdict(list)
        for i, r in enumerate(corpus.record_id):
            self.by_rec[r].append(i)
        self.by_id = {l["link_id"]: l for l in links}
        self.case_recs = {n: d["records"] for n, d in G.nodes(data=True) if d.get("kind") == "case"}
        self.rec_case = {r: n for n, rs in self.case_recs.items() for r in rs}
        self.mention_links = defaultdict(list)     # section node -> mentions links
        self.defined_links = defaultdict(list)     # section node -> defined_in links
        self.cites_out = defaultdict(list)         # case node -> cites links (src)
        self.cites_in = defaultdict(list)          # case node -> cites links (dst)
        for l in links:
            if l["type"] == "mentions":
                self.mention_links[l["dst"]].append(l)
            elif l["type"] == "defined_in":
                self.defined_links[l["src"]].append(l)
            elif l["type"] == "cites":
                self.cites_out[l["src"]].append(l); self.cites_in[l["dst"]].append(l)

    # -- helpers -------------------------------------------------------------
    def _best_in_span(self, rank, rec, s, e):
        cand = [i for i in self.by_rec[rec] if _overlap(self.c.start[i], self.c.end[i], s, e)]
        return min(cand, key=lambda i: rank.get(i, 10**9)) if cand else None

    def _best_in_records(self, rank, recs):
        cand = [i for r in recs for i in self.by_rec[r]]
        return min(cand, key=lambda i: rank.get(i, 10**9)) if cand else None

    def _filter_reason(self, i, f):
        f = f or {}
        if f.get("court") and self.c.court[i] != f["court"]:
            return "court filter: " + ("court metadata missing" if self.c.court[i] is None else f"court is {self.c.court[i]}")
        if f.get("document_type") and self.c.doc_type[i] != f["document_type"]:
            return f"type filter: record is {self.c.doc_type[i]}"
        d = self.c.date[i]
        if f.get("decision_date_to") and (d is None or d > f["decision_date_to"]):
            return "date filter: " + ("date metadata missing" if d is None else f"decided {d}")
        if f.get("decision_date_from") and (d is None or d < f["decision_date_from"]):
            return "date filter: " + ("date metadata missing" if d is None else f"decided {d}")
        return None

    def _desc(self, i) -> str:
        return f"{self.c.record_id[i]}[{self.c.start[i]}-{self.c.end[i]}]"

    # -- expansion -----------------------------------------------------------
    def expand(self, usual: list[dict], rank: dict[int, int], filters: dict | None, seed_k: int = 5) -> dict:
        cands: dict[int, dict] = {}
        dropped: list[dict] = []
        notes: list[str] = []

        def offer(i, hop, seed, via, path):
            if i is None:
                return
            why = self._filter_reason(i, filters)
            if why:
                dropped.append({"passage_id": self.c.pid[i], "hop": hop, "reason": why})
                return
            key = (seed["rank"], HOP_PRIORITY[hop], rank.get(i, 10**9))
            if i not in cands or key < cands[i]["key"]:
                cands[i] = {"idx": i, "hop": hop, "seed_rank": seed["rank"], "seed_passage": seed["passage_id"],
                            "via": via, "path": path, "key": key}

        for seed in usual[:seed_k]:
            rec, s0, s1 = seed["document_id"], seed["char_start"], seed["char_end"]
            case = self.rec_case.get(rec)
            if case is not None:                                       # seed is a judgment passage in the graph
                for l in self.links:
                    if l["record_id"] != rec or not _overlap(l["char_start"], l["char_end"], s0, s1):
                        continue
                    if l["type"] == "mentions":
                        sec = l["dst"]
                        for d in self.defined_links.get(sec, []):
                            i = self._best_in_span(rank, d["record_id"], d["char_start"], d["char_end"])
                            offer(i, "section->statute", seed, [l["link_id"], d["link_id"]],
                                  f"{self.G.nodes[case]['label']} --mentions--> {sec} --defined_in--> {d['record_id']}")
                        for m in self.mention_links.get(sec, []):
                            other = self.rec_case.get(m["record_id"])
                            if other == case:
                                continue
                            i = self._best_in_span(rank, m["record_id"], m["char_start"], m["char_end"])
                            offer(i, "co-mention", seed, [l["link_id"], m["link_id"]],
                                  f"{self.G.nodes[case]['label']} --mentions--> {sec} <--mentions-- {self.G.nodes[other]['label']}")
                    elif l["type"] == "cites":
                        recs = self.case_recs[l["dst"]]
                        i = self._best_in_records(rank, recs)
                        offer(i, "cites", seed, [l["link_id"]],
                              f"{self.G.nodes[case]['label']} --cites--> {self.G.nodes[l['dst']]['label']}")
                for l in self.cites_in.get(case, []):                  # who cites this case (the seed passage is the cited case)
                    i = self._best_in_span(rank, l["record_id"], l["char_start"], l["char_end"])
                    offer(i, "cited_by", seed, [l["link_id"]],
                          f"{self.G.nodes[self.rec_case[l['record_id']]]['label']} --cites--> {self.G.nodes[case]['label']}")
            else:                                                      # seed is a statute passage
                for sec, ds in self.defined_links.items():
                    for d in ds:
                        if d["record_id"] != rec or not _overlap(d["char_start"], d["char_end"], s0, s1):
                            continue
                        for m in self.mention_links.get(sec, []):
                            i = self._best_in_span(rank, m["record_id"], m["char_start"], m["char_end"])
                            offer(i, "statute<-section->judgment", seed, [d["link_id"], m["link_id"]],
                                  f"{rec} <--defined_in-- {sec} <--mentions-- {self.G.nodes[self.rec_case[m['record_id']]]['label']}")
        ordered = sorted(cands.values(), key=lambda c: c["key"])
        return {"candidates": ordered, "dropped": dropped, "notes": notes}

    # -- merge ---------------------------------------------------------------
    def merge(self, usual: list[dict], graph: dict, k: int = 5, reserve: int = RESERVED_SLOTS) -> list[dict]:
        head = [dict(u, source="usual") for u in usual[:k - reserve]]
        used = {u["passage_id"] for u in head}
        picked = []
        for c in graph["candidates"]:
            pid = self.c.pid[c["idx"]]
            if pid in used:
                continue
            picked.append(self._as_result(c)); used.add(pid)
            if len(picked) == reserve:
                break
        tail = [dict(u, source="usual") for u in usual[k - reserve:] if u["passage_id"] not in used]
        out = head + picked + tail
        for r, x in enumerate(out, start=1):
            x["rank"] = r
        return out

    def _as_result(self, c) -> dict:
        i = c["idx"]
        return {"rank": 0, "score": None, "passage_id": self.c.pid[i], "document_id": self.c.record_id[i],
                "char_start": int(self.c.start[i]), "char_end": int(self.c.end[i]), "text": self.c.text[i],
                "pdf_page": self.c.pdf_page[i], "source": "graph", "hop": c["hop"], "path": c["path"],
                "via_links": c["via"], "seed_passage": c["seed_passage"]}


def search_with_graph(searcher, gr: GraphRetriever, method: str, query: str, filters: dict | None, *, use_graph: bool,
                      k: int = 5, pool: int = 100) -> dict:
    """The one entry point the app's answer feature should call; use_graph=False is the usual search."""
    usual, _ = searcher.search(method, query, filters, k=20, pool=pool)
    if not use_graph:
        return {"results": [dict(u, source="usual") for u in usual], "graph": None}
    allr, _ = searcher.search(method, query, None, k=len(searcher.corpus), pool=len(searcher.corpus))
    rank = {gr.idx[r["passage_id"]]: r["rank"] for r in allr}
    graph = gr.expand(usual, rank, filters)
    return {"results": gr.merge(usual, graph, k=k), "graph": graph}
