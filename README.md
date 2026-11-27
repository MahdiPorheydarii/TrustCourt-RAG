# TrustCourt-RAG

Research code for **TrustCourt-RAG: Tracing Retrieval and Citation Errors in a Controlled Study of Persian Filing Deadlines**, by Sayin Ala, Mahdi Pourheydari and Heshaam Faili.

The reader retrieves fictional Persian provisions, extracts deadline spans, and resolves scope, dates and explicit overrides. The primary comparison covers 48 turns in 24 conversations. Countersearch changed three wrong answers to warranted abstentions. Both configurations returned 30 correct deadlines.

## Run the controlled study

From this repository's root with Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.run_fixture
python -m pytest -q tests
```

Inspect [per-turn outcomes](evidence/experiment/results/per_case.csv), [ranked evidence and citation spans](evidence/experiment/results/predictions.jsonl), and the [aggregate results](evidence/experiment/results/aggregate.csv). To replay the controlled studies and score the archived hosted outputs in a fresh temporary environment, install uv, cache dependencies with `uv pip sync --python .venv/bin/python requirements.txt`, then run `.venv/bin/python scripts/reproduce.py --offline`. The replay uses no hosted inference.

## Other experiments

* [Source code](trustcourt/) and [experiment entry points](experiments/)
* [Query controls](evidence/query_attribution/) and [name sensitivity](evidence/name_sensitivity/)
* [Override panel](evidence/override-panel/), [citation audit](evidence/citation_audit/) and [matched coverage](evidence/retention_control/)
* [Archived hosted comparison on fictional questions](pilots/gapgpt-qwen/comparison/)
* [Natural-question corpus protocol and article retrieval](evidence/persets/README.md)

The natural-question task measures recovery of an article named in a forum reply. Its release contains anonymized rank records and aggregate counts. Obtain the pinned PerSets data separately to repeat the local corpus screening. Independent legal adjudication of the natural questions remains open.
