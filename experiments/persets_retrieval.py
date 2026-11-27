"""Recover a reply-mentioned article using question text alone in WIPO Lex IR024."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.request import urlopen

from experiments.persets_access import MANIFEST, RAW, REV, ROOT, sha
from experiments.persets_screen import ARTICLE_NUMBER, PREFIX, PROCEDURE, TIMING, normalize
from trustcourt.data import Chunk, normalize as index_normalize
from trustcourt.retrieval import Index

PDF = ROOT / ".private/persets-authority/ir024fa.pdf"
WIPO = "https://www.wipo.int/wipolex/en/legislation/details/14336"
DIGEST = "bcfad865cdce801c1f75097ad8cdcbfeff071f72a63f866abc92c6ed6bfb775a"
# Require a numeric article followed immediately by the name of the civil procedure law.
LAW = r"(?:قانون\s*)?(?:آیین|آئین|ایین)\s*دادرسی\s*(?:دادگاه\s*های\s*عمومی\s*و\s*انقلاب\s*)?(?:در\s*امور\s*)?مدنی"
CITATION = re.compile(r"(?<!\w)ماده(?:\s*ی)?\s*([0-9]+)\s*(?:از\s+)?" + LAW + r"(?!\w)")
HEADING = re.compile(r"^\s*ماده\s*-\s*(\d+)", re.MULTILINE)
METHODS = ("bm25", "char", "hybrid")


def acquire_code(path):
    from bs4 import BeautifulSoup
    page = BeautifulSoup(urlopen(WIPO, timeout=30).read(), "html.parser")
    url = next(a["href"] for a in page.select("a[href]") if "ir024fa.pdf" in a["href"])
    content = urlopen(url, timeout=60).read()
    if hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError("PDF differs from the 2000 WIPO Lex snapshot")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(content)


def article_index(pdf):
    if sha(pdf) != DIGEST:
        raise ValueError("Civil procedure PDF fingerprint mismatch")
    raw = subprocess.check_output(["pdftotext", str(pdf), "-"]).decode()
    text = re.sub("[\u202a-\u202e\u200e\u200f]", "", unicodedata.normalize("NFKC", raw))
    headings = list(HEADING.finditer(text))
    if [int(m.group(1)) for m in headings] != list(range(1, 530)):
        raise ValueError("Expected all 529 article headings in order")
    chunks = []
    for i, heading in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        body = " ".join(text[heading.end():end].split())
        article = str(i + 1)
        chunks.append(Chunk(chunk_id=f"IR024-{i+1:03}", doc_id=article, text=body, raw_start=0,
                            raw_end=len(body), normalized_text=index_normalize(body), article_id=article))
    return Index(chunks)


def weak_target(question, replies):
    if ARTICLE_NUMBER.search(normalize(question)):
        return None
    named = {int(match) for text in replies for match in CITATION.findall(normalize(text))}
    if len(named) != 1:
        return None
    number = named.pop()
    return number if 1 <= number <= 529 else None


def run(raw, pdf, out):
    index = article_index(pdf)
    source = json.loads(MANIFEST.read_text())
    if source["revision"] != REV:
        raise ValueError("PerSets revision mismatch")
    seen, per_case = set(), []
    for shard in source["shards"]:
        path = raw / shard["name"]
        if sha(path) != shard["sha256"]:
            raise ValueError("PerSets shard fingerprint mismatch")
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            title, body = (normalize(row.get(k)) for k in ("questionTitle", "questionBody"))
            question = title + " " + body
            if not TIMING.search(question) or not PROCEDURE.search(question):
                continue
            identity = (title + "\0" + body).encode()
            key = hashlib.sha256(PREFIX + identity).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            target = weak_target(question, row["answers"])
            if target is None:
                continue
            for method in METHODS:
                ranking = [int(hit.chunk.doc_id) for hit in index.search(question, k=10, method=method)]
                rank = ranking.index(target) + 1 if target in ranking else None
                per_case.append({"case_key": key, "article_mentioned": target, "method": method,
                                 "rank_in_top10": rank, "top10_article_ids": " ".join(map(str, ranking))})
    if not per_case:
        raise ValueError("No eligible reply citations")
    metrics = {}
    for method in METHODS:
        rows = [r for r in per_case if r["method"] == method]
        by_article = defaultdict(list)
        ranks = [r["rank_in_top10"] or 0 for r in rows]
        for r in rows:
            by_article[r["article_mentioned"]].append(0 < (r["rank_in_top10"] or 0) <= 5)
        metrics[method] = {
            "questions": len(rows), "articles_mentioned": len(by_article),
            "hit_at_1": ranks.count(1), "hit_at_5": sum(0 < r <= 5 for r in ranks),
            "mean_reciprocal_rank_at_10": sum(1/r for r in ranks if r) / len(ranks),
            "macro_article_hit_at_5": sum(sum(h)/len(h) for h in by_article.values()) / len(by_article),
        }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "article_ranks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=per_case[0]); writer.writeheader(); writer.writerows(per_case)
    counts = Counter(r["article_mentioned"] for r in per_case if r["method"] == METHODS[0])
    result = {"wipo_record": WIPO, "pdf_sha256": DIGEST, "edition": 2000, "indexed_articles": len(index.chunks),
              "persets_revision": REV, "selection": "question-only timing and action, named reply article",
              "lexical_candidates": len(seen), "methods": metrics,
              "article_frequency": dict(sorted(counts.items()))}
    (out / "article_retrieval.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--code-pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=ROOT / "evidence/persets")
    parser.add_argument("--fetch-code", action="store_true")
    args = parser.parse_args()
    if args.fetch_code:
        acquire_code(args.code_pdf)
    else:
        print(json.dumps(run(args.raw, args.code_pdf, args.out)["methods"], indent=2))
