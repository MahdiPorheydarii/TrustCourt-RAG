"""Compare saved p19 predictions with the constructed references after inference.

The automatic value check covers a single explicit numeric day count. Other
wording requires reading the claim. Citation checks identify a retrieved source;
the scorer does not evaluate the entailment of arbitrary Persian prose.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trustcourt.data import Document, chunk_document, normalize

FROZEN = ROOT / "evidence/experiment/frozen"
CONTROLLING_DOC = {"p19-1": "p19-a", "p19-2": "p19-b"}
METHODS = ("B2", "P_open")
# Another written number or a negation can change what a lone numeral denotes.
REVIEW_WORD = re.compile(
    r"\b(?:یک|دو|سه|چهار|پنج|شش|هفت|هشت|نه|ده|یازده|دوازده|سیزده|چهارده|پانزده|"
    r"شانزده|هفده|هجده|نوزده|بیست|سی|چهل|پنجاه|شصت|هفتاد|هشتاد|نود|صد|هزار|"
    r"نیست|نبود|ندارد|نیستند|حداقل|کمتر|بیشتر|شاید|یا)\b"
)


def reference():
    frozen_hashes = json.loads((FROZEN / "freeze.json").read_text())
    records = {}
    for name in ("labels.json", "documents.json"):
        data = (FROZEN / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != frozen_hashes[name]:
            raise ValueError(f"Changed frozen input {name}")
        records[name] = json.loads(data)
    days = {r["case_id"]: r["expected_days"] for r in records["labels.json"]
            if r["case_id"] in CONTROLLING_DOC and r["expected_status"] == "ANSWER"}
    if set(days) != set(CONTROLLING_DOC):
        raise ValueError("Missing expected answer")
    docs = {c.chunk_id: c.doc_id for r in records["documents.json"]
            for c in chunk_document(Document(**r))}
    return days, docs


def explicit_days(claims):
    if len(claims) != 1:
        return None
    text = normalize(claims[0]["text"])
    durations = re.findall(r"(?<!\w)([0-9]+)\s*روز(?:ه)?\b", text)
    if len(durations) == 1 and len(re.findall(r"\d+", text)) == 1 and not REVIEW_WORD.search(text):
        return int(durations[0])
    return None


def score(path, methods=METHODS):
    days, chunks = reference()
    pairs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pair = row["case_id"], row["method"]
        if pair[0] not in days or pair[1] not in methods or pair in pairs:
            raise ValueError(f"Unexpected or repeated prediction {pair}")
        pairs[pair] = row

    results = []
    for method in methods:
        for case_id, authority in CONTROLLING_DOC.items():
            row = pairs.get((case_id, method))
            status = row["status"] if row is not None else "MISSING"
            result = dict(case_id=case_id, method=method, expected_days=days[case_id],
                          expected_document=authority, status=status,
                          reason=row["reason"] if row is not None else None,
                          answer_days=None, day_count_matches=None, cited_documents=[],
                          controlling_citation=None)
            if status == "ANSWER":
                claims = row["claims"]
                if not claims or row["answer"] != " ".join(c["text"] for c in claims):
                    raise ValueError("Malformed answer or inconsistent claims")
                cited = {key for claim in claims for key in claim["citations"]}
                supplied = set(row["trace"]["initial"])
                for search in row["trace"]["countersearch"]:
                    supplied.update(set(search["hits"]) - set(search["withheld"]))
                if not cited or not cited <= supplied or not cited <= chunks.keys():
                    raise ValueError("Missing, unknown or unretrieved citation")
                sources = sorted({chunks[key] for key in cited})
                value = explicit_days(claims)
                result.update(answer=row["answer"], answer_days=value,
                              day_count_matches=value == days[case_id] if value is not None else None,
                              cited_documents=sources, controlling_citation=authority in sources)
                result["review_required"] = value is None or len(sources) > 1
            elif status not in {"ERROR", "ABSTAIN", "MISSING"}:
                raise ValueError(f"Unexpected status {status}")
            results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="predictions.jsonl written by run_pilot")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    print(json.dumps(score(args.predictions, args.methods), ensure_ascii=False, indent=2))
