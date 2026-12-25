# Meeting role classifier: initial vs fine-tuned (public_eval, 10 meetings)

- encoder `BAAI/bge-small-en-v1.5`, 3893 training spans, 3 epochs max, lr 4e-05, batch 16, context = previous 2 + next 1 spans; epoch chosen on dev (best dev macro-F1 0.830)
- **macro-F1  initial 0.060  ->  fine-tuned 0.836**  (micro-F1/accuracy 0.068 -> 0.810)

| role | spans | initial P | R | F1 | fine-tuned P | R | F1 |
|---|---|---|---|---|---|---|---|
| OTHER | 34 | 0.11 | 0.09 | 0.10 | 0.54 | 0.74 | 0.62 |
| FACT | 41 | 0.12 | 0.02 | 0.04 | 0.68 | 0.51 | 0.58 |
| LEGAL_REFERENCE | 16 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| LEGAL_INTERPRETATION | 13 | 0.29 | 0.15 | 0.20 | 0.93 | 1.00 | 0.96 |
| DOCUMENT_STATUS | 16 | 0.13 | 0.31 | 0.19 | 0.58 | 0.69 | 0.63 |
| ACTION_ITEM | 58 | 0.00 | 0.00 | 0.00 | 0.96 | 0.91 | 0.94 |
| DECISION | 37 | 0.14 | 0.03 | 0.05 | 0.66 | 0.51 | 0.58 |
| RECOMMENDATION | 45 | 0.00 | 0.00 | 0.00 | 0.82 | 0.91 | 0.86 |
| OPEN_QUESTION | 24 | 0.00 | 0.00 | 0.00 | 0.96 | 0.92 | 0.94 |
| RISK | 14 | 0.00 | 0.00 | 0.00 | 1.00 | 0.93 | 0.96 |
| SCHEDULED_EVENT | 16 | 0.06 | 0.56 | 0.11 | 1.00 | 1.00 | 1.00 |
| DEADLINE | 23 | 0.02 | 0.09 | 0.04 | 0.92 | 1.00 | 0.96 |

Most frequent fine-tuned confusions (gold -> predicted, count): DECISION->OTHER 10; FACT->DOCUMENT_STATUS 8; FACT->OTHER 8; OTHER->DECISION 7; DOCUMENT_STATUS->FACT 4; DECISION->RECOMMENDATION 3; DECISION->FACT 3; FACT->DEADLINE 2

Dev macro-F1 by epoch: 1: 0.718, 2: 0.785, 3: 0.830
