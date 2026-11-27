# Natural questions from PerSets

The natural-language part of this study uses [PerSets/iran-legal-persian-qa](https://huggingface.co/datasets/PerSets/iran-legal-persian-qa), revision `1ad57d1ed7d10a45f83d5ce09f9c64bd4f86dcd7`. The dataset card attributes the questions and replies to Dadrah. Its prose declares CC0 and its machine-readable license field says `cc`. The release includes counts, code, question-scope labels and case-level article rankings. Raw forum posts, reply texts and the question packet remain local.

To acquire the exact source files and reproduce the counts from the project root, run

```sh
python3.12 -m experiments.persets_access
python3.12 -m experiments.persets_screen --private-packet .private/persets/question-review.jsonl
```

The downloader checks the byte length and SHA-256 of every shard. The [source manifest](source.json) lists those values. The [protocol](protocol.md) and [screening code](../../experiments/persets_screen.py) define normalization, deduplication, the question-only filter, the reply-text measurements, and selection of the 32 private questions. The [summary](summary.json) contains the resulting counts. The [editorial scope labels](scope_labels.csv) describe the linguistic intent of that selected sample. They are not independent expert labels or authoritative references. No replies were supplied to the reader who assigned the scope labels.

The public files contain no separate statute collection, adjudicated deadline field, structured source-span labels or conversation threading field. Replies may contain article references. A post timestamp does not determine the relevant filing date. We therefore obtained the Persian Civil Procedure Code independently. Legally adequate answers on particular facts still require independent judgments. The dataset's question and answer fields must remain outside any index of statutory sources.

## Retrieving the statute

The original [WIPO Lex IR024](https://www.wipo.int/wipolex/en/legislation/details/14336) supplies 529 Persian articles. The [national record](https://qavanin.ir/Law/TreeText/?IDS=502404499976366661) identifies the law. The [current public transcription](https://amagestate.com/legal/courts-civil-procedure-law-2/) accessed 27 November 2026 contains all 529 numbered entries, including the four it marks as repealed. We checked these exclusions against the amending statutes. The [source record](consolidated_source.json) links the 2024 national print copy and the amending instruments. The live government directory listed the code, but its full-text view could not be independently downloaded. The transcription supplies no last-revision date. No exhaustiveness or case-date certification is implied by the snapshot date.

One article per passage. The same 33 natural queries target 21 distinct reply-mentioned articles, selected by the [original retrieval protocol](retrieval_protocol.md). Their document dates run from 19 September 2024 to 11 May 2025. The [post hoc comparison protocol](consolidated_protocol.md) holds queries and retrieval settings fixed, removes the four expressly repealed articles from the WIPO text as a control, then ranks the consolidated transcription with 525 entries. The [per-article fingerprints](consolidated_articles.json) describe the exact extracted bodies. The [original](article_ranks.csv) and [follow-up](consolidated_ranks.csv) rank files contain numbered results and hash keys. The [Article 477 note](article477_note.json) documents one possible wrong-code citation. All 33 literal targets were retained. Holdings, judicial opinions, agency guidance and other statutes are outside the search index.

After installing the pinned dependencies and Poppler, download the statutory inputs alongside the local PerSets copy and replay the natural experiments.

```sh
.venv/bin/python -m experiments.persets_retrieval --fetch-code
.venv/bin/python -m experiments.persets_consolidated --fetch-code
.venv/bin/python -m experiments.persets_retrieval
.venv/bin/python -m experiments.persets_consolidated
```

If a publisher changes an article, the acquisition command reports a fingerprint mismatch. To replay the original study, use a matching local snapshot. The clean offline reproduction with both statutory files present uses the following command. Omitting the raw-corpus option rebuilds the paper using the published natural aggregates.

```sh
.venv/bin/python scripts/reproduce.py --offline --persets-raw .private/persets/1ad57d1ed7d10a45f83d5ce09f9c64bd4f86dcd7
```
