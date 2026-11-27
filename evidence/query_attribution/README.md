# Wording of the second search

The [component design](design.json) and [protocol](protocol.md) fix six query formulations and three controls on the original 48 synthetic turns. The earlier five-turn difference motivated this analysis. The component comparison therefore reuses cases with known baseline outcomes.

| Procedure name in a rebuilt query | No added words | Four filing words | Four exception words |
|---|---:|---:|---:|
| Once | 45 | 42 | 35 |
| Twice | 45 | 45 | 45 |

Entries count correct decisions out of 48. Every cell used one initial hit and four second-search hits (96 index queries). With one name occurrence, the row with exception words answered 20 turns and made zero wrong assertions. With the name doubled, it answered 33 turns and made three wrong assertions. The 13 changed decisions comprised ten recovered correct answers and three newly wrong answers. None of the three doubled-name variants differed in action or value on any turn.

Repeating the full question gave 40 correct decisions. Requesting its top five in a single query also gave 40, with identical actions and values. Rebuilding the second query from the procedure and group alone recovered the same five previously missed answers as adding a repeated name and the four exception terms. All five questions asked about filing with wording different from the applicable source's clause. The repeated question retrieved no passage on the procedure in p02-1 and p08-1. In p05-1 and p11-1 it found readable guest-only rules when the ordinary group was requested. In p20-1 it found an unrecognized guest exception. The corresponding general provision was absent in all five repeated-query evidence sets and present for all five rebuilt queries.

The unrestricted comparison supplied all 42 passages directly to the unchanged reader on every turn. It agreed on 45 decisions and gave the same three wrong answers as the original two-pass exception query. On this index, increasing evidence beyond that query did not resolve these reading failures. The comparison makes no claim about other corpora or reader designs.

[Aggregate counts](results/aggregate.csv) · [Paired decision changes](results/paired.csv) · [Case-level scores](results/per_case.csv) · [Queries, ranked documents, candidate claims and citations](results/traces.jsonl)
