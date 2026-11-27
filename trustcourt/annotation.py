"""Validate human annotations and reconcile a double-reviewed Persian legal QA supplement."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from .data import parse_jalali

LABEL_FIELDS = ("case_id", "reviewer_id", "origin", "answerability", "conflict_type",
                "temporal_status", "severity", "as_of_date", "scope", "claims_json", "notes")
SPAN_FIELDS = ("span_id", "doc_id", "doc_sha256", "raw_start", "raw_end", "quote")
CATEGORIES = {
    "answerability": {"answerable", "unanswerable", "indeterminate"},
    "conflict_type": {"none", "semantic", "scope", "temporal", "insufficient", "mixed", "unknown"},
    "temporal_status": {"applicable", "inapplicable", "unresolved", "not_required", "unknown"},
    "severity": {"low", "medium", "high", "unknown"},
}
ROLES = ("supports", "opposes", "applicability")


def as_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def unique(rows, key):
    out = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object with {key}")
        ident = row.get(key)
        if not isinstance(ident, str) or not ident.strip() or ident in out:
            raise ValueError(f"Missing or duplicate {key}")
        out[ident] = row
    return out


def csv_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not required <= set(reader.fieldnames or ()) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or duplicate fields in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV in {path.name}")
            yield row


def writecsv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def templates(out):
    out.mkdir(parents=True, exist_ok=True)
    files = {"spans.csv": SPAN_FIELDS, "review_a.csv": LABEL_FIELDS, "review_b.csv": LABEL_FIELDS,
             "adjudication.csv": LABEL_FIELDS}
    if any((out / name).exists() for name in files):
        raise ValueError("A template file already exists at destination")
    for name, fields in files.items():
        writecsv(out / name, fields, ())


def validate_spans(documents, path):
    spans = unique(csv_rows(path, set(SPAN_FIELDS)), "span_id")
    needed = {s["doc_id"] for s in spans.values()}
    texts = unique((d for d in as_jsonl(documents) if d.get("doc_id") in needed), "doc_id")
    for key, item in spans.items():
        doc = texts.get(item["doc_id"])
        if doc is None:
            raise ValueError(f"Missing source for span {key}")
        text = doc["raw_text"]
        lo, hi = int(item["raw_start"]), int(item["raw_end"])
        expected = hashlib.sha256(text.encode()).hexdigest()
        if not (0 <= lo < hi <= len(text) and item["quote"] == text[lo:hi]
                and item["doc_sha256"] == expected and key == f"{item['doc_id']}@{lo}:{hi}"):
            raise ValueError(f"Invalid identity, provenance or offsets for span {key}")
    return spans


def read_labels(path, origin, cases, spans):
    rows = unique(csv_rows(path, set(LABEL_FIELDS)), "case_id")
    ids = {row["reviewer_id"].strip().casefold() for row in rows.values()}
    if len(ids) > 1 or "" in ids:
        raise ValueError("Each file must identify exactly one human contributor when nonempty")
    for case, row in rows.items():
        if case not in cases or row["origin"] != origin:
            raise ValueError("Unregistered case or missing human-origin attestation")
        for field, values in CATEGORIES.items():
            if row[field] and row[field] not in values:
                raise ValueError(f"Invalid {field}")
        if row["as_of_date"]:
            parse_jalali(row["as_of_date"])
        if origin == "human_adjudication" and (not row["answerability"] or not row["notes"].strip()):
            raise ValueError("Final decisions require answerability and written rationale")
        claims = json.loads(row["claims_json"] or "[]")
        if not isinstance(claims, list):
            raise ValueError("claims_json must contain a list")
        unique(claims, "claim_id")
        if row["answerability"] == "answerable" and not claims:
            raise ValueError("An answerable decision requires at least one supported claim")
        for claim in claims:
            if not isinstance(claim.get("text"), str) or not claim["text"].strip():
                raise ValueError("Claim text is required")
            for role in ROLES:
                subset = claim.get(role, [])
                if (not isinstance(subset, list) or not all(isinstance(s, str) and s in spans for s in subset)
                        or len(set(subset)) != len(subset)):
                    raise ValueError(f"Unknown or duplicate {role} span")
            if row["answerability"] == "answerable" and not claim.get("supports"):
                raise ValueError("Every required claim of an answerable case needs supporting evidence")
            if set(claim.get("supports", ())) & set(claim.get("opposes", ())):
                raise ValueError("Same span both supports and opposes one claim")
        if origin == "human_adjudication":
            if row["conflict_type"] in ("semantic", "scope", "temporal", "mixed"):
                if not any(claim.get("supports") and claim.get("opposes") for claim in claims):
                    raise ValueError("Adjudicated conflicts require supporting and opposing spans for the same claim")
            if row["temporal_status"] in ("applicable", "inapplicable") and not any(
                    claim.get("applicability") for claim in claims):
                raise ValueError("Adjudicated temporal applicability requires an applicability span")
    return ids, rows


def agreement(cases, a, b, field):
    pairs = [(a[k][field], b[k][field]) for k in cases if k in a and k in b and a[k][field] and b[k][field]]
    n = len(pairs)
    count = sum(x == y for x,y in pairs)
    if n:
        left, right = Counter(x for x,_ in pairs), Counter(y for _,y in pairs)
        num = sum(left[v] * right[v] for v in left)
        # Exact integer algebra makes the degenerate denominator explicit.
        kappa = (count * n - num) / (n*n - num) if n*n != num else "NA"
    else:
        kappa = "NA"
    return dict(field=field, n_cases=len(cases), n_paired=n, n_missing=len(cases)-n, n_agree=count,
                observed_agreement=count/n if n else "NA", cohen_kappa=kappa)


def reconcile(cases_path, docs_path, spans_path, review_a, review_b, adjudication, output):
    if output.exists():
        raise ValueError("Choose a new output directory to preserve earlier decisions")
    cases = unique(as_jsonl(cases_path), "case_id")
    spans = validate_spans(docs_path, spans_path)
    id_a, a = read_labels(review_a, "human_independent", cases, spans)
    id_b, b = read_labels(review_b, "human_independent", cases, spans)
    id_c, c = read_labels(adjudication, "human_adjudication", cases, spans)
    if id_a & id_b or id_a & id_c or id_b & id_c:
        raise ValueError("The two reviewers and the adjudicator must be different people")
    if c.keys() - (a.keys() & b.keys()):
        raise ValueError("Adjudication requires two independent review records")
    family_splits = {}
    for key, row in cases.items():
        family, split = row.get("scenario_family_id"), row.get("split")
        if key in c and (not family or not split or not a[key]["answerability"] or not b[key]["answerability"]):
            raise ValueError("Adjudicated cases require a frozen family and split and two answerability decisions")
        if family and split and family_splits.setdefault(family, split) != split:
            raise ValueError("Scenario family crosses splits")
    fields = list(CATEGORIES)
    agreements = [agreement(cases, a, b, field) for field in fields]
    pending = [dict(case_id=k, missing_review_a=k not in a, missing_review_b=k not in b,
                    missing_adjudication=k not in c) for k in cases if k not in c]
    frozen = []
    def reviewed(rec):
        return {**{k:v for k,v in rec.items() if k != "claims_json"},
                "claims":json.loads(rec["claims_json"] or "[]")}

    for key, final in c.items():
        claim_list = json.loads(final["claims_json"] or "[]")
        frozen.append(dict(case_id=key, split=cases[key].get("split"),
            scenario_family_id=cases[key].get("scenario_family_id"),
            reviewers=[reviewed(a[key]), reviewed(b[key])], final=reviewed(final),
            claim_ids=[x["claim_id"] for x in claim_list],
            evidence_ids=sorted({i for claim in claim_list for role in ROLES for i in claim.get(role, [])})))
    summary = dict(status="COMPLETE" if cases and len(c) == len(cases) else "BLOCKED",
                   n_cases=len(cases), n_review_a=len(a), n_review_b=len(b), n_adjudicated=len(c),
                   n_pending=len(pending), n_source_spans=len(spans),
                   provenance="Human origin and independence are attestations requiring external verification.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".annotation-", dir=output.parent))
    try:
        writecsv(staging / "reviewer_labels.csv", LABEL_FIELDS, list(a.values()) + list(b.values()))
        writecsv(staging / "adjudicator_labels.csv", LABEL_FIELDS, c.values())
        writecsv(staging / "agreement.csv", list(agreements[0]), agreements)
        writecsv(staging / "pending.csv", ("case_id","missing_review_a","missing_review_b","missing_adjudication"), pending)
        shutil.copyfile(spans_path, staging / "spans.csv")
        (staging / "adjudicated_cases.jsonl").write_text("".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in frozen), encoding="utf-8")
        with (staging / "supplement_manifest.json").open("w", encoding="utf-8") as f:
            inputs = {"cases":cases_path, "documents":docs_path, "spans":spans_path, "review_a":review_a,
                      "review_b":review_b, "adjudication":adjudication}
            summary["input_sha256"] = {}
            for key, path in inputs.items():
                with path.open("rb") as src:
                    summary["input_sha256"][key] = hashlib.file_digest(src, "sha256").hexdigest()
            json.dump(summary, f, sort_keys=True, indent=2)
            f.write("\n")
        os.rename(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmds=parser.add_subparsers(dest="command", required=True)
    form=cmds.add_parser("templates")
    form.add_argument("--out", type=Path, required=True)
    check=cmds.add_parser("reconcile")
    for name in ("cases","documents","spans","review-a","review-b","adjudication","out"):
        check.add_argument("--" + name, type=Path, required=True)
    args=parser.parse_args()
    if args.command == "templates":
        templates(args.out)
    else:
        print(json.dumps(reconcile(args.cases, args.documents, args.spans, args.review_a,
                                   args.review_b, args.adjudication, args.out)))


if __name__ == "__main__":
    main()
