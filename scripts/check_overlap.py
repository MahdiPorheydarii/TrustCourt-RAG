"""Screen manuscript body text extracted from the PDF against the declared local corpus."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import re
import subprocess
import unicodedata
import xml.etree.ElementTree as ET

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits/similarity"
CACHE = ROOT / ".private/references"
N = 8
MODES = {"layout": ["-layout"], "reading_order": []}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"(?<=\w)[-\u00ad][^\S\n]*\n\s*(?=\w)", "", text)
    text = text.replace("\u00ad", "")
    # Avoid treating an inserted numeric bibliography pointer as author wording.
    text = re.sub(r"\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]", " ", text)
    return re.findall(r"[^\W_]+", text)


def manuscript_body(extracted):
    pages = []
    for page_number, page in enumerate(extracted.split("\f"), start=1):
        lines = page.strip("\n").splitlines()
        # Only a standalone footer is removed, preserving numeric cells in tables.
        if lines and lines[-1].strip() == str(page_number):
            lines.pop()
        pages.append("\n".join(lines))
    return between_headings("\n".join(pages).splitlines())


def between_headings(lines):
    abstract = [i for i, line in enumerate(lines) if line.strip() == "Abstract"]
    bibliography = [i for i, line in enumerate(lines) if line.strip() == "References"]
    if len(abstract) != 1 or len(bibliography) != 1 or abstract[0] >= bibliography[0]:
        raise ValueError("Cannot identify distinct abstract and bibliography headings")
    body = lines[abstract[0] + 1:bibliography[0]]
    # Poppler can place the appendix letter on the same line as the heading or above it.
    appendix_heading = re.compile(r"(?:A\s+)?TrustCourt-RAG reference architecture")
    for position in range(bibliography[0] + 1, len(lines)):
        if appendix_heading.fullmatch(lines[position].strip()):
            body.extend(["", *lines[position:]])
            break
    return "\n".join(body)



def page_regions(page, number):
    """Top-spanning material, then the left and right text columns in this proceedings layout."""
    width = float(page.attrib["width"])
    height = float(page.attrib["height"])
    middle = width / 2
    blocks = []
    for block in page.findall(".//{*}block"):
        label = " ".join(word.text or "" for word in block.findall(".//{*}word"))
        box = tuple(float(block.attrib[key]) for key in ("xMin", "yMin", "xMax", "yMax"))
        if label.strip():
            blocks.append((label, *box))

    # The sole centered, single-number block at the foot of the page is the folio.
    # Table numbers elsewhere on the page remain part of the audit.
    footers = [b for b in blocks if b[0] == str(number) and b[2] > .90 * height
               and abs((b[1] + b[3]) / 2 - middle) < 8]
    if len(footers) != 1:
        raise ValueError(f"Cannot identify a unique page footer on page {number}")
    footer_top = math.floor(footers[0][2])
    content = [b for b in blocks if b[2] < footer_top]
    # Double-column figures/tables have a caption below them. The full-width
    # abstract is also above both columns. The last wide block closes that band.
    wide = [b for b in content if b[1] < middle < b[3] and b[3] - b[1] >= .5 * width]
    top_end = max((b[4] for b in wide), default=0)
    if top_end:
        for b in content:
            if b[2] < top_end - 1 and b[4] > top_end + 1:
                raise ValueError(f"Top band cuts through a text block on page {number}")
    below = [b for b in content if b[2] >= top_end - .01]
    if any(b[1] < middle - 1 and b[3] > middle + 1 for b in below):
        raise ValueError(f"Text crosses the inferred column gutter on page {number}")
    top = math.ceil(top_end)
    right = math.ceil(width)
    cut = round(middle)
    regions = []
    if top:
        regions.append((0, 0, right, top))
    if below:
        regions.extend([(0, top, cut, footer_top - top),
                        (cut, top, right - cut, footer_top - top)])
    return regions


def extract_manuscript(pdf, *, single_column=False):
    """Run both text algorithms on the same ordered physical regions."""
    if single_column:
        return {mode: words(manuscript_body(subprocess.check_output(
            ["pdftotext", *options, str(pdf), "-"]).decode())) for mode, options in MODES.items()}
    geometry = subprocess.check_output(["pdftotext", "-bbox-layout", str(pdf), "-"])
    pages = ET.fromstring(geometry).findall(".//{*}page")
    streams = {mode: [] for mode in MODES}
    for number, page in enumerate(pages, start=1):
        for x, y, w, h in page_regions(page, number):
            crop = ["-f", str(number), "-l", str(number), "-r", "72",
                    "-x", str(x), "-y", str(y), "-W", str(w), "-H", str(h), "-nopgbrk"]
            for mode, options in MODES.items():
                raw = subprocess.check_output(["pdftotext", *options, *crop, str(pdf), "-"])
                streams[mode].append(raw.decode())
    # The page footers were already clipped; do not reapply the plain-text
    # footer rule, which could remove a valid trailing numeric table cell.
    return {mode: words(between_headings("\n".join(parts).splitlines()))
            for mode, parts in streams.items()}


def windows(tokens, size, stride):
    if len(tokens) < size:
        return [(0, " ".join(tokens))]
    starts = list(range(0, len(tokens) - size + 1, stride))
    if starts[-1] + size < len(tokens):
        starts.append(len(tokens) - size)
    return [(i, " ".join(tokens[i:i + size])) for i in starts]


def shingles(tokens):
    return {tuple(tokens[i:i + N]) for i in range(len(tokens) - N + 1)}


def exact_matches(tokens, phrases):
    return [i for i in range(len(tokens) - N + 1) if tuple(tokens[i:i + N]) in phrases]


def load_sources():
    entries = json.loads((OUT / "sources_manifest.json").read_text())
    declared = json.loads((OUT / "sources.json").read_text())
    if len(entries) != len(declared) or {e["id"]: e["url"] for e in entries} != declared:
        raise ValueError("Source URLs differ from their fingerprinted manifest")
    sources = {}
    for entry in entries:
        name = entry["id"]
        pdf = entry["kind"] == "pdf_full_text"
        original = CACHE / (name + (".pdf" if pdf else ".html"))
        extracted = CACHE / (name + ".txt")
        if sha(original) != entry["raw_sha256"] or sha(extracted) != entry["text_sha256"]:
            raise ValueError("Changed source file for " + name)
        primary = words(extracted.read_text())
        variants = {"reading_order" if pdf else "text": primary}
        if pdf:
            physical = subprocess.check_output(["pdftotext", "-layout", "-nopgbrk", str(original), "-"])
            variants["layout"] = words(physical.decode())
        sources[name] = {"kind": entry["kind"], "primary": primary, "variants": variants,
                         "sha256": entry["raw_sha256"]}
    for path in sorted((ROOT / "docs/legal-e2e-plan").glob("*.md")):
        tokens = words(path.read_text())
        sources["plan/" + path.name] = {"kind": "provided_plan", "primary": tokens,
                                       "variants": {"text": tokens}, "sha256": sha(path)}
    return sources


def similarities(targets, sources):
    target_windows = [(mode, index, value) for mode, tokens in targets.items()
                      for index, value in windows(tokens, 55, 24)]
    passages = [(name, offset, value) for name, source in sources.items()
                for offset, value in windows(source["primary"], 80, 26)]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), sublinear_tf=True)
    source_matrix = vectorizer.fit_transform([value for _, _, value in passages])
    matrix = vectorizer.transform([value for _, _, value in target_windows]) @ source_matrix.T
    peaks = {}
    for name in sources:
        cols = [i for i, (source_name, _, _) in enumerate(passages) if source_name == name]
        subset = matrix[:, cols].toarray()
        i, j = divmod(int(subset.argmax()), len(cols))
        mode, offset, text = target_windows[i]
        _, source_offset, source_text = passages[cols[j]]
        peaks[name] = {"char_tfidf_manuscript_view": mode,
                       "max_char_tfidf_cosine": round(float(subset[i, j]), 4),
                       "body_window_offset": offset, "source_window_offset": source_offset,
                       "manuscript_passage": text, "source_passage": source_text}
    return peaks


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(summary, notes):
    counts = summary["source_kinds"]
    exact = summary["unique_matched_phrases_across_views"]
    top = summary["highest_scoring_source"]
    peak = summary["max_char_tfidf_cosine"]
    return f"""# Manuscript overlap check

The exact scan found **{exact} distinct shared eight-word sequences** across {summary['sources']} comparison sources. The primary extraction contained {summary['body_tokens']:,} normalized tokens. A second extraction using Poppler’s reading-order algorithm on the same single-column pages contained {summary['tokens_by_pdf_extraction']['reading_order']:,}. The audit covered the manuscript body, including extractable figure captions, labels and tables. Author and bibliography entries were excluded.

## Corpus and extraction

The corpus contained {counts['pdf_full_text']} full papers, {counts['publisher_deposited_abstract']} publisher-deposited abstract, {counts['public_card']} public dataset cards, and {counts['provided_plan']} supplied planning documents. The [source manifest](sources_manifest.json) records the downloaded source identities. The [score table](source_scores.csv) also fingerprints the plans. All matching took place locally.

The manuscript uses one text column. Poppler extracts each page in physical layout and in default reading order. The scanner removes the standalone page number at the foot of each page and retains the text between the Abstract and References headings. For each full reference PDF we searched its default extraction and a separately extracted physical layout. The exact scan uses all four manuscript/reference combinations for PDFs and both manuscript views for plain-text sources. These are different orderings of the same document and can still share extraction errors. A float inserted into a paragraph across a page break can interrupt a contiguous match. The scan covers extractable text; raster-only labels are outside its scope.

Each stream undergoes Unicode normalization and case folding. The scanner joins words broken by end-of-line hyphenation, removes numeric citation pointers, and tests every consecutive sequence of eight alphanumeric tokens. A known copied sequence and a disjoint negative control were checked. Matched phrases and their token offsets by extraction appear in the [exact-match file](exact_matches.csv).

## Closest passages

A second screen compared 55-word manuscript windows with 80-word source windows using within-word four- and five-character TF–IDF and cosine similarity. It checks windows from both manuscript views against the primary reference text (default reading order for PDFs) and reports the strongest pair for each source. The score table identifies the manuscript view for its offsets. Window starts advance by 24 manuscript words and 26 source words, with a final end-aligned window. The highest score was **{peak:.4f}**, against `{top}`. This is a lexical resemblance score. It does not estimate a percentage of copied prose.

{notes}

The scan covers the declared corpus. It cannot assess uncited ideas, translations, or text available only in proprietary submission databases. The [summary](summary.json) records the exact manuscript PDF fingerprint and extraction tool version. The [audit script](../../scripts/check_overlap.py) reproduces the numerical checks.
"""


def main(output=OUT, show_nearest=False):
    pdf = ROOT / "paper/TrustCourt.pdf"
    pdf_digest = sha(pdf)
    targets = extract_manuscript(pdf, single_column=True)
    fixture = "one two three four five six seven eight nine ten".split()
    if exact_matches(fixture, shingles(fixture)) != [0, 1, 2] or exact_matches(fixture, shingles(list("abcdefghijk"))):
        raise ValueError("Exact-scan controls failed")
    sources = load_sources()
    peaks = similarities(targets, sources)
    matched_phrases, matches, records = set(), [], []
    covered_all = {name: set() for name in targets}
    for name, source in sources.items():
        source_phrases = {stream: shingles(tokens) for stream, tokens in source["variants"].items()}
        covered = {mode: set() for mode in targets}
        starts = {mode: set() for mode in targets}
        for mode, tokens in targets.items():
            for ref_mode, phrases in source_phrases.items():
                for start in exact_matches(tokens, phrases):
                    starts[mode].add(start)
                    phrase = " ".join(tokens[start:start + N])
                    matched_phrases.add(phrase)
                    covered[mode].update(range(start, start + N))
                    matches.append(dict(source=name, manuscript_view=mode, source_view=ref_mode,
                                        body_token_offset=start, matched_manuscript_words=phrase))
            covered_all[mode].update(covered[mode])
        peak = peaks[name]
        records.append(dict(source=name, kind=source["kind"], source_sha256=source["sha256"],
                            source_tokens=len(source["primary"]), matching_8_word_windows=len(starts["layout"]),
                            reading_order_matching_8_word_windows=len(starts["reading_order"]),
                            body_tokens_covered=len(covered["layout"]), max_char_tfidf_cosine=peak["max_char_tfidf_cosine"],
                            char_tfidf_manuscript_view=peak["char_tfidf_manuscript_view"],
                            body_window_offset=peak["body_window_offset"], source_window_offset=peak["source_window_offset"]))

    if sha(pdf) != pdf_digest:
        raise ValueError("Manuscript PDF changed during extraction or scoring")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "source_scores.csv", records[0], records)
    write_csv(output / "exact_matches.csv", ("source", "manuscript_view", "source_view", "body_token_offset",
                                              "matched_manuscript_words"), matches)
    top = max(records, key=lambda row: row["max_char_tfidf_cosine"])
    version = subprocess.run(["pdftotext", "-v"], capture_output=True, text=True, check=True).stderr.splitlines()[0]
    summary = dict(pdf_sha256=pdf_digest, poppler=version, manuscript_extraction="single-column pages, physical-layout and reading-order extraction",
                   body_tokens=len(targets["layout"]),
                   tokens_by_pdf_extraction={k: len(v) for k, v in targets.items()},
                   sources=len(sources), source_kinds=dict(Counter(v["kind"] for v in sources.values())),
                   body_tokens_in_any_shared_8_word_span=len(covered_all["layout"]),
                   unique_matched_phrases_across_views=len(matched_phrases),
                   covered_tokens_by_pdf_extraction={k: len(v) for k, v in covered_all.items()},
                   max_char_tfidf_cosine=top["max_char_tfidf_cosine"], highest_scoring_source=top["source"],
                   exact_scan_positive_and_negative_controls="passed")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    review_file = OUT / "passage_review.json"
    notes = "The score table identifies the closest manuscript and source passages by token offset."
    if review_file.is_file():
        review = json.loads(review_file.read_text())
        if review["pdf_sha256"] == summary["pdf_sha256"] and review["scores_sha256"] == sha(output / "source_scores.csv"):
            notes = review["review"]
    (output / "report.md").write_text(report(summary, notes))
    print(json.dumps(summary, indent=2))
    if show_nearest:
        for item in sorted(records, key=lambda row: -row["max_char_tfidf_cosine"])[:5]:
            name = item["source"]
            print(f"\n{name}  {item['max_char_tfidf_cosine']:.4f}")
            print("Manuscript:", peaks[name]["manuscript_passage"])
            print("Source:", peaks[name]["source_passage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--show-nearest", action="store_true", help="display top local text pairs for review")
    args = parser.parse_args()
    main(args.output, args.show_nearest)
