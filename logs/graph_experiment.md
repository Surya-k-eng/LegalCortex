# Graph experiment -- method: hybrid, dense: sbert:BAAI/bge-small-en-v1.5

Graph: 50 nodes, 281 links {'defined_in': 14, 'mentions': 258, 'cites': 9} from 11 public records (see src/graph/records.json).

| case | graph | Recall@5 | MRR@5 | first hit rank | doc Recall@5 | doc MRR@5 |
|---|---|---|---|---|---|---|
| Q09 | OFF | 1.00 | 0.50 | 2 | 1.00 | 1.00 |
| Q09 | ON | 1.00 | 0.50 | 2 | 1.00 | 1.00 |
| Q01 | OFF | 1.00 | 0.25 | 4 | 1.00 | 0.33 |
| Q01 | ON | 0.00 | 0.00 | - | 1.00 | 0.25 |
| Q02 | OFF | 0.00 | 0.00 | - | 1.00 | 0.25 |
| Q02 | ON | 0.00 | 0.00 | - | 1.00 | 0.25 |

## Q09: In the supplied Indian Contract Act extract, what compensation does Section 74 describe when a contract names a penalty or a sum payable on breach?
filters: {'document_type': 'statutory_extract'}
graph OFF top-5: statute-contract-extract:1798-2944 (Indian Contract Act, 1872 - supplied pag); statute-contract-extract:11661-12628 (Indian Contract Act, 1872 - supplied pag); statute-contract-extract:5354-6524 (Indian Contract Act, 1872 - supplied pag); statute-contract-extract:7667-8715 (Indian Contract Act, 1872 - supplied pag); statute-contract-extract:8538-9483 (Indian Contract Act, 1872 - supplied pag)
graph ON  top-5: statute-contract-extract:1798-2944 (Indian Contract Act, 1872 - supplied pag); statute-contract-extract:11661-12628 (Indian Contract Act, 1872 - supplied pag); statute-contract-extract:5354-6524 (Indian Contract Act, 1872 - supplied pag); statute-contract-extract:7667-8715 (Indian Contract Act, 1872 - supplied pag); statute-contract-extract:8538-9483 (Indian Contract Act, 1872 - supplied pag)
graph passages offered (first 8): 0; used in top-5: 0
dropped by filters: {'type filter: record is judgment': 68}

## Q01: What limit does Section 74 place on compensation for a contractual penalty?
filters: {'court': 'Supreme Court of India', 'decision_date_to': '2005-12-31'}
graph OFF top-5: sc-2438a5933b0f5db1:59688-60770 (Oil & Natural Gas Corporation Ltd vs Saw); sc-2438a5933b0f5db1:80371-81559 (Oil & Natural Gas Corporation Ltd vs Saw); sc-26aa2adfaf277f30:7779-8799 (Maula Bux vs Union Of India (Uoi)); sc-796c056cd27c4167:23483-24318 (Fateh Chand vs Balkishan Das); sc-26aa2adfaf277f30:8669-9578 (Maula Bux vs Union Of India (Uoi))
graph ON  top-5: sc-2438a5933b0f5db1:59688-60770 (Oil & Natural Gas Corporation Ltd vs Saw); sc-2438a5933b0f5db1:80371-81559 (Oil & Natural Gas Corporation Ltd vs Saw); sc-26aa2adfaf277f30:7779-8799 (Maula Bux vs Union Of India (Uoi)); sc-7e4e483983b04ca5:11213-12306 (Maula Bux vs Union Of India) <graph:co-mention>; sc-26aa2adfaf277f30:7096-8026 (Maula Bux vs Union Of India (Uoi)) <graph:co-mention>
graph passages offered (first 8): 8; used in top-5: 2
dropped by filters: {'court filter: court metadata missing': 7, 'date filter: decided 2015-01-09': 163}

## Q02: When loss from a broken supply contract can be calculated, what evidence must the party claiming compensation provide?
filters: {'court': 'Supreme Court of India', 'decision_date_to': '2005-12-31'}
graph OFF top-5: sc-2438a5933b0f5db1:80371-81559 (Oil & Natural Gas Corporation Ltd vs Saw); sc-2438a5933b0f5db1:56812-57904 (Oil & Natural Gas Corporation Ltd vs Saw); sc-26aa2adfaf277f30:11671-12770 (Maula Bux vs Union Of India (Uoi)); sc-796c056cd27c4167:24103-25182 (Fateh Chand vs Balkishan Das); sc-26aa2adfaf277f30:10818-11875 (Maula Bux vs Union Of India (Uoi))
graph ON  top-5: sc-2438a5933b0f5db1:80371-81559 (Oil & Natural Gas Corporation Ltd vs Saw); sc-2438a5933b0f5db1:56812-57904 (Oil & Natural Gas Corporation Ltd vs Saw); sc-26aa2adfaf277f30:11671-12770 (Maula Bux vs Union Of India (Uoi)); sc-26aa2adfaf277f30:10818-11875 (Maula Bux vs Union Of India (Uoi)) <graph:co-mention>; sc-796c056cd27c4167:28626-29514 (Fateh Chand vs Balkishan Das) <graph:co-mention>
graph passages offered (first 8): 8; used in top-5: 2
dropped by filters: {'court filter: court metadata missing': 4, 'date filter: decided 2015-01-09': 88}

## Example path examined (Q01)
Oil & Natural Gas Corporation Ltd vs Saw Pipes Ltd --mentions--> section:Indian Contract Act, 1872 s.74 <--mentions-- Maula Bux vs Union Of India (Uoi)
retrieved passage: sc-26aa2adfaf277f30:7779-8799
- L091 mentions in sc-2438a5933b0f5db1 [59786-60124]: "With regard to claim of remaining sum of Rs.24000/-, the Court referred to Section 74 of Indian Contract Act and observed that Section 74 deals with the measure of damages in two classes of cases (i) "
- L027 mentions in sc-26aa2adfaf277f30 [8027-8346]: "There is however no warrant for the assumption made by some of the High Courts in India, that Section 74 applies only to cases where the aggrieved party is seeking to receive some amount on breach of "