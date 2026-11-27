"""Replay the same natural questions against two civil-procedure index variants."""
import argparse
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen
from bs4 import BeautifulSoup

from experiments.persets_access import MANIFEST, RAW, ROOT, sha
from experiments.persets_retrieval import METHODS, PDF, article_index
from experiments.persets_screen import PREFIX, PROCEDURE, TIMING, normalize
from trustcourt.data import Chunk, normalize as index_normalize
from trustcourt.retrieval import Index

PUBLIC = ROOT / "evidence/persets"
HTML = ROOT / ".private/persets-authority/civil-procedure.html"
PUBLICATION = "https://amagestate.com/legal/courts-civil-procedure-law-2/"
RECORD = "https://qavanin.ir/Law/TreeText/?IDS=502404499976366661"
REPEALED = {326, 411, 412, 524}
HEAD = re.compile(r"ماده\s+(\d+)\s*(?:\(([^)]*)\)\s*)?[-–]")
DIVISION = re.compile(r"\s+(?:(?:باب|فصل|مبحث|کتاب) (?:اول|دوم|سوم|چهارم|پنجم|ششم|هفتم|هشتم) -|سایر مقررات:)")

# In this transcription judicial decisions and commentary appear in separate paragraphs.
# The numbered fragment continues an editorial entry on government property, before Art. 8.
COMMENTARY = ("رأی ", "رای ", "نظر مشورتی", "نظریه مشورتی", "آرای صادره", "بخشنامه در خصوص",
              "دستورالعمل ارزیابی", "16867/ 51", "قانون فوق مشتمل")


def read_law(content):
    page = BeautifulSoup(content, "html.parser")
    paragraphs = [normalize(p.get_text()) for p in page.select("#content-body p")]
    law = " ".join(p for p in paragraphs if p and not p.startswith(COMMENTARY))
    heads = list(HEAD.finditer(law))
    if [int(h[1]) for h in heads] != list(range(1, 530)):
        raise ValueError("Expected exactly 529 consecutive civil-procedure articles")
    repealed = {int(h[1]) for h in heads if (h[2] or "").startswith("منسوخه")}
    if repealed != REPEALED or any(h[2] and int(h[1]) not in REPEALED for h in heads):
        raise ValueError("Article status differs from the independently checked amending acts")
    chunks, fingerprints = [], []
    for i, h in enumerate(heads):
        n = int(h[1])
        end = heads[i+1].start() if i+1 < len(heads) else len(law)
        body = DIVISION.split(law[h.end():end], maxsplit=1)[0].strip()
        if not body:
            raise ValueError(f"Empty statutory body for article {n}")
        fingerprints.append({"article": n, "explicitly_repealed": n in repealed,
                             "text_sha256": hashlib.sha256(body.encode()).hexdigest()})
        if n not in repealed:
            chunks.append(Chunk(chunk_id=f"IR024-{n:03}", doc_id=str(n), text=body, raw_start=0,
                                raw_end=len(body), normalized_text=index_normalize(body), article_id=str(n)))
    return Index(chunks), fingerprints


def evaluate(index, questions, references, edition, writer):
    metrics = {}
    for method in METHODS:
        positions = []
        for case, target in references.items():
            query, _ = questions[case]
            ranked = [int(hit.chunk.doc_id) for hit in index.search(query, k=10, method=method)]
            position = ranked.index(target) + 1 if target in ranked else 0
            positions.append(position)
            writer.writerow([edition, case, target, method, position or "", " ".join(map(str, ranked))])
        metrics[method] = {"questions": len(positions), "hit_at_1": positions.count(1),
                           "hit_at_5": sum(0 < p <= 5 for p in positions),
                           "mrr_at_10": sum(1/p for p in positions if p) / len(positions)}
    return metrics


def run(raw, pdf, html, baseline, out):
    current, articles = read_law(html.read_bytes())
    pinned = json.loads((PUBLIC / "consolidated_source.json").read_text())
    fingerprint = hashlib.sha256(json.dumps(articles, sort_keys=True).encode()).hexdigest()
    if pinned["article_manifest_sha256"] != fingerprint:
        raise ValueError("Normalized statutory articles differ from the November 2026 snapshot")
    old = article_index(pdf)
    subset = Index(c for c in old.chunks if int(c.doc_id) not in REPEALED)
    with baseline.open() as stream:
        refs = {r["case_key"]: int(r["article_mentioned"]) for r in csv.DictReader(stream) if r["method"] == "bm25"}
    questions = {}
    for shard in json.loads(MANIFEST.read_text())["shards"]:
        path = raw / shard["name"]
        if sha(path) != shard["sha256"]:
            raise ValueError("PerSets source differs from the frozen revision")
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                title, body = (normalize(row[k]) for k in ("questionTitle", "questionBody"))
                query = title + " " + body
                if not (TIMING.search(query) and PROCEDURE.search(query)):
                    continue
                key = hashlib.sha256(PREFIX + (title + "\0" + body).encode()).hexdigest()
                if key in refs and key not in questions:
                    questions[key] = (query, date.fromisoformat(row["doc_date"][:10]))
    if questions.keys() != refs.keys():
        raise ValueError("One or more fixed baseline questions could not be recovered")
    dates = [item[1] for item in questions.values()]
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    with (out / "consolidated_ranks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["edition", "case_key", "article_mentioned", "method", "rank_in_top10", "top10_article_ids"])
        for edition, index in (("wipo_repeals_only", subset), ("consolidated", current)):
            results[edition] = evaluate(index, questions, refs, edition, writer)
    summary = {"snapshot_access_date": pinned["accessed"], "article_manifest_sha256": fingerprint,
               "questions": len(refs), "unique_cited_articles": len(set(refs.values())), "slots": len(articles),
               "repealed_excluded": sorted(REPEALED), "indexed": len(current.chunks),
               "repealed_targets": sum(target in REPEALED for target in refs.values()),
               "doc_date_min": min(dates).isoformat(), "doc_date_max": max(dates).isoformat(), "results": results}
    (out / "consolidated_retrieval.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--code-pdf", type=Path, default=PDF)
    parser.add_argument("--html", type=Path, default=HTML)
    parser.add_argument("--baseline", type=Path, default=PUBLIC / "article_ranks.csv")
    parser.add_argument("--out", type=Path, default=PUBLIC)
    parser.add_argument("--fetch-code", action="store_true")
    args = parser.parse_args()
    if args.fetch_code:
        content = urlopen(PUBLICATION, timeout=60).read()
        _, articles = read_law(content)
        if hashlib.sha256(json.dumps(articles, sort_keys=True).encode()).hexdigest() != json.loads(
                (PUBLIC / "consolidated_source.json").read_text())["article_manifest_sha256"]:
            raise ValueError("Live transcription differs from the pinned study corpus")
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_bytes(content)
    else:
        print(json.dumps(run(args.raw, args.code_pdf, args.html, args.baseline, args.out), indent=2))
