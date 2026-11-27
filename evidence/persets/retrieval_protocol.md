# Retrieval of article numbers explicitly named in forum replies

The reference for this task is a mention in a posted reply. Legal authority, statutory version in force and quality of legal advice are separate outcomes. Use the 2000 Persian-language civil procedure code at WIPO Lex IR024, verify its PDF digest, and require Article 1 through Article 529 in sequence. Use the content between successive article headings as an index unit. The heading number is removed, and incidental references inside an article are retained.

Start with the prespecified PerSets title–body timing/action candidates, deduplicated as in the corpus screen. Drop queries that already mention a digit-numbered article. Require exactly one distinct in-range article number explicitly followed by the Persian name of the civil procedure law in at least one reply. The filter ignores other text and cannot establish that the reply is correct. It deliberately misses abbreviated, implicit or cross-sentence references. All eligible questions form the evaluation set without tuning or train/test fitting.

Run the project's existing word BM25, character-trigram TF–IDF and reciprocal-rank fusion on the same title plus body. The retrievers index only articles. They receive no replies, tags, posting dates, authority labels or expected article numbers. Rank ten articles per query. Report how often the reply-named article ranks first or in the first five, reciprocal rank truncated at ten, and hit@5 giving each observed target article equal weight. The public per-case file contains only hashes, targets and ranked article numbers. Report raw counts. Interpret small selected subsets descriptively.

Freeze this procedure and the retrieval implementation before scoring the named-article subset.
