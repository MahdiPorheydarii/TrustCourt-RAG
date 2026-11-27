# Hosted Qwen3.8-Flash on Persian filing deadlines

## Initial run and calibration

GapGPT served `qwen3.8-flash` on November 27, 2026. We used the paper’s fictional Nasrin example because its ordinary and guest deadlines are known and the deterministic reader misses the guest exception. This is one deliberately selected conversation. All four requests in these first two runs established TLS to the documented GapGPT API over the Mac’s physical Wi-Fi interface. Each response identified the requested model. The provider did not identify a weight revision. [GapGPT API documentation](https://aigap.app/platform-v2/docs/use-cases/openwebui)

| Execution | Applicant | Method | Result | Reported input / output tokens |
|---|---|---|---|---:|
| Initial, 384 output tokens | Ordinary | Retrieval only (B2) | Reached output limit | 491 / 384 |
| Initial, 384 output tokens | Ordinary | Retrieval + countersearch and verification (P_open) | Reached output limit on the draft | 491 / 384 |
| Calibration, 1,024 output tokens | Ordinary | B2 | Reached output limit | 491 / 1,024 |
| Calibration, 1,024 output tokens | Guest | B2 | 14 days, citing the controlling guest rule | 517 / 512 |

The first execution stopped after two consecutive incomplete responses, leaving both guest predictions unattempted. The separately authorized calibration allowed two requests and raised the output ceiling. The guest follow-up included the ordinary applicant’s original question and its error status. GapGPT reported that the ordinary response used 1,024 reasoning tokens and the guest response used 381 reasoning tokens. Both requests specified `enable_thinking=false`. The completed guest claim cites the retrieved chunk from document `p19-b`, which explicitly supersedes the 30-day general rule for guests. The hosted system received passage text and its own conversation history. Reference labels were used only after inference. The four requests establish feasibility and reveal an output-budget constraint. Performance on LegalE2E and the frequency of this failure on natural questions remain unmeasured.

## Matched comparison

We froze three conversations before running the revised setting. Nasrin was a retest. We also took the first numbered conversation with an explicit guest exception and the first with mutually unresolved guest rules. Each method received all six questions in conversation order with its own history. Both started with four retrieved passages. The revised transport requested JSON, replaced digest-length citation labels with reversible short identifiers, and allowed up to 8,192 output tokens per request. The study retained the actual document text and restored identifiers before validating citations. It requested disabled thinking, but the service recorded 19,220 reasoning tokens across the 18 successful calls. The longest response used 4,357 output tokens. [Frozen settings](comparison/freeze.json) · [Provider usage](comparison/provider_usage.csv) · [Response metadata](comparison/chat_responses.jsonl)

| On the same six turns | Direct retrieval | Countersearch and verification |
|---|---:|---:|
| Requests | 6 | 12 |
| Decisions agreeing with the reference | 5 | 3 |
| Answered / abstained | 6 / 0 | 4 / 2 |
| Correct deadline and controlling source cited | 5 | 3 |
| Correct deadline and only the controlling source cited | 4 | 2 |
| Reported input / output tokens | 1,716 / 7,286 | 4,252 / 13,135 |

The verifier rejected correct 6-day and 23-day ordinary-applicant drafts. On the unresolved guest turn both methods named 20 and 25 days and cited both competing provisions. They returned an answer where the reference action was to abstain. On the Nasrin ordinary turn both additionally cited the guest exception. The manuscript gives all six decisions for each method. The exact citation-set endpoint in the scorer is stricter than checking for the presence of the controlling provision. The selected conversations share the controlled study's authorship and do not constitute an independent evaluation of legal accuracy. [Predictions and search traces](comparison/predictions.jsonl) · [Offline scores](comparison/scores.json) · [Run summary](comparison/run_summary.json)

## Check the results offline

Run the following commands from the TrustCourt root using Python 3.12. The scorer verifies the published fictional source and reference hashes, joins the cited chunk to the retrieved evidence, and compares the day count and source with the stipulated rule. Each run produces its own score file. The source PDFs and manuscript can be rebuilt without a hosted request.

```sh
python3.12 pilots/gapgpt-qwen/score_p19.py pilots/gapgpt-qwen/predictions.jsonl
python3.12 pilots/gapgpt-qwen/score_p19.py pilots/gapgpt-qwen/calibration/predictions.jsonl --methods B2
python3.12 pilots/gapgpt-qwen/score_comparison.py pilots/gapgpt-qwen/comparison/predictions.jsonl
```

The [initial plan](freeze.json), [usage](provider_usage.csv), [outcomes](scores.json) and [run summary](run_summary.json) record the stopped execution. The calibration has its own [plan](calibration/freeze.json), [usage](calibration/provider_usage.csv), [response metadata](calibration/chat_responses.jsonl), [predictions](calibration/predictions.jsonl) and [scores](calibration/scores.json). The request limiter estimated input size conservatively using UTF-8 bytes and framing overhead. All token counts in the table come from the service. The artifacts contain the resulting decisions and response metadata only. They carry no hosted credentials.
