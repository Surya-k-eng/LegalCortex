# 3-4 minute demo: what to show, in order (about 30-40 s each)
Do the trainings beforehand. Start: `streamlit run app.py`.
1. **Processing + source** (Reliability tab or earlier registration log): open a client document's extracted sentence; say it is read from the document's own page text with offsets.
2. **Law search**: pick Client A, click "Use Client A's petition", Search with Hybrid -> short answer with source links, a point against the client; switch Improvement to graph, then reranker; mention Q01 got worse with graph (honest result) and the benchmark table.
3. **Document comparison**: Client evidence -> petition vs reply table; click a cell to open the highlighted sentence; select the corrected reply (v2): date 28 -> 30 March, petition date stays missing; the old citation shows the "newer copy" notice.
4. **Claim checking**: run the nine cases; show C03 vs C04 (only evidence changed) and one blocked cross-client claim (C07).
5. **Meetings**: Meeting minutes tab: predicted roles + minutes; point at "not stated" owner/deadline and the demand-letter proposal marked not adopted.
6. **Separation + one problem**: switch to Client B: different invoice answer, no A text; Reliability tab: try to open A's files (refused); click "Register an unreadable PDF" -> named failed step + log.
7. **Close**: say what is unfinished (see README) and that every check is a command in the README.
