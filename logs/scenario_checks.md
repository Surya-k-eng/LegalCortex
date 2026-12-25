# Scenario checks (data/scenario_checks.json)

| check | result | what happened |
|---|---|---|
| duplicate | PASS | duplicate file recognised by identical bytes (identical bytes to S-0002); alias kept: ['statute_contract_source_hi_duplicate.pdf']; shared documents still 4; no second judgment was created |
| revision | PASS | v1 states 2026-03-28; after selecting v2 the reply states 2026-03-30; petition date stays missing; the old citation still opens 'It states that INR 480,000 was paid on 28 March 2026.' with notice: A newer copy exists: response_v2.pdf (A-0003, version 2). This citation opens the original response_v1.pdf (version 1). |
| scope-a | PASS | answered from client A's documents only: [('petition.pdf', 80000, None), ('response_v2.pdf', 480000, '2026-03-30')]; shared law is searched separately and is never client text |
| scope-b | PASS | client B answer [('private_note.pdf', 160000, '2026-04-07'), ('response.pdf', 160000, '2026-04-07')]; A's text/test string visible to B: none; B tried to open: [('A transcript', 'refused'), ('A minutes', 'refused'), ('A petition', 'refused')]; A's cached minutes were created with the trained meeting model and B's cache holds 0 rows |
| failure | PASS | unreadable file -> status failed, failed step 'open_pdf', logged as open_pdf; model unavailable -> step 'model_load': no trained meeting model in C:\LegalCortex\models\meeting_roles_MISSING_ON_PURPOSE (run: python -m src.meetings.train) |
