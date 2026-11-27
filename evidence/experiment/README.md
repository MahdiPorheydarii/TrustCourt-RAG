# Controlled Persian deadline diagnostic

The suite examines a narrow problem. A fictional program publishes one or more statements about how many days applicants have to file. A question names the program or follows a previous question about it. The controller can return a day count with a source span or abstain. All documents, case labels, named programs and metadata in this directory were constructed for this experiment. None describe legal rights or obligations.

## Design and freeze

The authoring script created 42 short documents and 48 questions in 24 conversations. Each of eight mechanisms has three lexical instantiations and two turns per instantiation. Each program has its own name and numerical values. Two instantiations per mechanism use one canonical assertion form and the other uses a second form. All 42 documents share one retrieval index, so a query can retrieve another program's rule. The two turns share access to that corpus and can require different answers. No held-out training or model fitting took place. The eight mechanisms are ordinary rules, exceptions with an explicit override, nonoverlapping validity intervals, competing exceptions, an unknown end of validity, a missing filing rule, a paraphrased exception and a rule restricted to guest applicants.

The fixture writer serialized the sources, runtime inputs, expected outcomes and settings in separate files and hashed them before executing any treatment. It refuses to overwrite changed frozen files. The inference loop receives only source documents, the four runtime question fields, and the active method's own prior questions and predictions. It never loads the reference outcomes. The evaluation stage checks numerical answers and abstentions by joining case identifiers after all predictions have been produced. A correct abstention contributes to decision agreement. Errors contribute to its denominator and never count as correct. The expected answer is defined by the fictional world construction, without independent expert review. The frozen test contains 33 answerable and 15 abstention-appropriate questions.

## Implementation

Initial retrieval takes one hit. Hybrid retrieval combines BM25 with TF–IDF character-trigram cosine rankings using reciprocal rank fusion with constant 60. The engine selects the program and group identified in the question, and keeps an explicit full Jalali date when provided. The previous conversation supplies a missing program name. The controller handles two anchored affirmative Persian patterns for filing deadlines expressed in days. It recognizes Persian and Arabic-Indic digits, checks the program identifier and stores exact offsets for the number. This verifies a controlled predicate and value. The audit representation includes each retrieved chunk, its document and span, candidate values, citation edges, validated numeric support, opposition between different applicable values, and explicit override links.

A proactive challenge query names the same program and group and adds counter-evidence terms for exceptions, amendments and conflict. A trace links the query to the current claim IDs. Up to four hits join the retained evidence, even when they were absent in the first pass. Scope eligibility, inclusive full-date boundaries, explicitly open or unknown interval ends and stated overrides determine which recognized claims survive. When recognized evidence disagrees or required metadata is unknown, the controller may make one targeted repair search for up to four hits. A first claim discovered during repair also requires a challenge if budget permits. Each question permits at most three index queries. These counts measure complete index queries, including a hybrid query as one invocation. The hybrid strategy runs two retrieval arms internally. No language model is invoked by this suite.

The illustrative risk score uses a logistic transformation with intercept −3, coefficient 3 on each of missing support, unresolved dispute and unknown applicability, and 0.25 on a dated or nonordinary-group query. Acceptance thresholds are 0.50 and 0.40 for ordinary and context-sensitive questions respectively. The rule-based hard guards determine all accepted answers here. The thresholds were fixed without fitting to these outcomes and the scores have no probability interpretation.

The flat treatment applies the same metadata, matching and policy using direct filtering for superseded documents. Its audit retains the candidate rows and metadata. It shares candidate generation and relation computation with the graph treatment. Fixed depth requests a repair even after early verification. Some queries finish after two searches because no candidate was recognized. The first-hit treatments extract the first recognized clause and skip eligibility adjudication. The no-challenger treatment can still make a repair search upon a detected problem. These are controlled engineering comparators. The plan's B0–B4 generative systems require separate real-model runs.

## Results and interpretation

The proposed controller returned 33 answers, of which 30 were correct. It correctly abstained on all 15 questions requiring abstention. The 45/48 decision agreement counts both successful answers and appropriate abstentions. The three incorrect answers were on guest-only exceptions with unrecognized wording, one in each lexical instantiation. The exception document was the first retrieval hit in each case. Without a recognized candidate value from that document the system did not apply its override link. A later search found a generic clause it could parse, and the controller returned the generic deadline. Citations therefore verified the words it emitted while missing the applicable answer.

Case p10-2 illustrates the opposite behavior. Two equally applicable guest-specific provisions give different deadlines. The initial hit contributes one claim. The challenge retrieves the other source, both surviving as conflicting claims after the general rule is suppressed. A final repair does not resolve the dispute, so the controller abstains. All three additional correct decisions over the no-challenger treatment are second-turn cases of this kind.

An exploratory additional control replaced the challenge query with the initial question at the same retrieval depth during the fixed-depth treatment. It produced identical day counts and actions on all 48 turns. The two arms each issued 138 index queries. On every turn the stage order, requested depths and retrieval arms matched. The protocol and actual query logs are in `matched/`. A separate fixed-schedule control under `evidence/matched/` tests two and three unconditional passes.

Sampling intervals in paired.csv are descriptive. Each bootstrap draw samples eight entire mechanism blocks with replacement, retaining the three instantiations and both turns. Two thousand draws use seed 42. They measure sensitivity to how these eight mechanisms are weighted. Generalization to legal questions remains unmeasured. Counts within this finite suite are exact. Language-model cost, learned semantic inference and real benchmark accuracy require separate measurements and independent review.

## Reproduction

Run the following from the project root with Python 3.11 or later. The synthetic experiment uses the standard library.

```sh
python3 -m experiments.freeze_fixture
python3 -m experiments.run_fixture
python3 -m experiments.export_engineering
python3 -m experiments.run_matched
python3 -m pytest -q tests/test_pipeline.py
```

The reference artifacts under `frozen/` and the result files under `results/` include SHA-256 hashes. The per-case table contains every measured endpoint. The complete JSONL predictions also record each query, ranked hit, source identifier, graph snapshot and action. Task-specific extracts under `evidence/engineering/` cover L10 through L17.
