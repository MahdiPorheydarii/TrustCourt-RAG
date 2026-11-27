"""Authorized LegalE2E ingestion. The index consumes only canonical document records."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO = "QomSSLab/RAG-Bench-LegalE2E"
SOURCE = f"https://huggingface.co/datasets/{REPO}"
REVISION = "bffc5c9ff66b2b990693756997c914e546cf152b"
SOURCE_FILES = {
    "QA.json": (264117, "git-sha1", "11f7a7217f7f3fa6320ed93587e0711b50c522c9"),
    "Documents.json": (427099322, "sha256", "21e541d89c65f9fa0f663d35f26eadc27a7ca358166dbde52d5ae9d742f993d7"),
}
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")
MARKS = re.compile(r"[\u064b-\u0652\u0670\u0640]")
ARTICLE = re.compile(r"(?m)^[^\S\n]*(ماد[هۀ]\s*[-ـ:]?\s*[(（]?[0-9۰-۹٠-٩]+)")
NULL_FIELDS = ("as_of_date", "risk_tier", "answerability", "gold_evidence_ids", "conflict_type")
DOC_FIELDS = ("document_type", "jurisdiction", "issued_date", "effective_from", "effective_to",
              "validity_status", "version_family_id", "metadata_provenance")


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFC", value).translate(DIGITS).replace("\u200c", " ")
    return " ".join(MARKS.sub("", value).lower().split())


def parse_jalali(value: str) -> tuple[int, ...]:
    """Validated year, month or day in Borkowski's documented 1178–1634 SH cycle."""
    text = value.strip().translate(DIGITS)
    if not re.fullmatch(r"[0-9]{4}(?:([/-])[0-9]{1,2}(?:\1[0-9]{1,2})?)?", text):
        raise ValueError("invalid Jalali date format")
    parts = tuple(map(int, re.split("[/-]", text)))
    year = parts[0]
    if not 1178 <= year <= 1634 or len(parts) >= 2 and not 1 <= parts[1] <= 12:
        raise ValueError("unsupported Jalali year or month")
    if len(parts) == 3:
        month, day = parts[1:]
        leap = year % 33 in (1, 5, 9, 13, 17, 22, 26, 30)
        limit = 31 if month <= 6 else 30 if month < 12 or leap else 29
        if not 1 <= day <= limit:
            raise ValueError("invalid Jalali day")
    return parts


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def rows_csv(path: Path, columns, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rows_json(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


@dataclass(frozen=True)
class Document:
    doc_id: str
    raw_text: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    raw_start: int
    raw_end: int
    normalized_text: str
    article_id: str | None = None
    metadata: dict = field(default_factory=dict)


def chunk_document(document: Document, max_tokens: int = 400, overlap: int = 50) -> list[Chunk]:
    """Split at article headings, then overlapping windows of whitespace tokens."""
    if max_tokens <= 0 or not 0 <= overlap < max_tokens:
        raise ValueError("overlap must be nonnegative and smaller than window")
    if not document.doc_id.strip():
        raise ValueError("empty document ID")
    text = document.raw_text
    boundaries = [(m.start(), m.group(1)) for m in ARTICLE.finditer(text)]
    if not boundaries or boundaries[0][0] > 0:
        boundaries.insert(0, (0, None))
    chunks = []
    for i, (offset, article_id) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        matches = list(re.finditer(r"\S+", text[offset:end]))
        for start in range(0, len(matches), max_tokens - overlap):
            window = matches[start:start + max_tokens]
            lo, hi = offset + window[0].start(), offset + window[-1].end()
            key = digest(json.dumps([document.doc_id, lo, hi, digest(text[lo:hi])]))
            chunks.append(Chunk(key, document.doc_id, text[lo:hi], lo, hi,
                                normalize(text[lo:hi]), article_id, dict(document.metadata)))
            if start + max_tokens >= len(matches):
                break
    return chunks


def auth_token() -> str | None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    root = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
    path = Path(os.getenv("HF_TOKEN_PATH", root / "token"))
    if path.is_file():
        return path.read_text().strip() or None
    return None


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("insecure Hub redirect")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected and redirected.host != req.host:
            redirected.remove_header("Authorization")
        return redirected


def open_hub(url: str, method: str = "GET", token: str | None = None):
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    return build_opener(SafeRedirect).open(Request(url, method=method, headers=headers), timeout=40)


def probe() -> dict:
    """Use public revision metadata and an authorized HEAD. Never accept gated terms."""
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}?blobs=true"
    with open_hub(url) as response:
        meta = json.load(response)
    if meta.get("sha") != REVISION:
        raise ValueError("metadata revision differs from frozen revision")
    token = auth_token()
    error = None
    try:
        with open_hub(f"{SOURCE}/resolve/{REVISION}/QA.json", "HEAD", token) as response:
            status = response.status
    except HTTPError as exc:
        status, error = exc.code, exc.headers.get("X-Error-Code")
    return {
        "checked_utc": datetime.now(timezone.utc).isoformat(), "repo_id": REPO, "card_url": SOURCE,
        "metadata_url": url, "revision": REVISION, "gated": meta.get("gated"),
        "license_in_card_metadata": meta.get("cardData", {}).get("license"),
        "access_conditions": "The public card requires account information sharing. Approval is manual.",
        "token_available": bool(token), "qa_file_head_http_status": status, "hub_error_code": error,
        "file_access": "AVAILABLE" if status == 200 else "BLOCKED",
        "config_metadata": meta.get("cardData", {}).get("configs"),
        "file_metadata": [f for f in meta.get("siblings", []) if f["rfilename"] in SOURCE_FILES],
        "downloaded_files": 0, "inspected_rows": 0, "data_files_read_by_probe": False,
    }


def verify_file(path: Path):
    size, alg, expected = SOURCE_FILES[path.name]
    if path.stat().st_size != size:
        raise ValueError(f"{path.name}: size differs from frozen Hub metadata")
    sha = hashlib.sha256()
    repo_hash = hashlib.sha1(f"blob {size}\0".encode()) if alg == "git-sha1" else sha
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
            if repo_hash is not sha:
                repo_hash.update(block)
    if repo_hash.hexdigest() != expected:
        raise ValueError(f"{path.name}: hash differs from frozen Hub metadata")
    return {"relative_path": path.name, "bytes": size, "sha256": sha.hexdigest(),
            "revision": REVISION, "source_uri": f"{SOURCE}/resolve/{REVISION}/{path.name}"}


def acquire(out: Path) -> None:
    token = auth_token()
    if not token:
        raise ValueError("approved Hugging Face credentials required for this manual gate")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        file = out / name
        if file.exists():
            verify_file(file)
            continue
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            temp = Path(tmp) / name
            with open_hub(f"{SOURCE}/resolve/{REVISION}/{name}", token=token) as response, temp.open("wb") as f:
                shutil.copyfileobj(response, f)
            verify_file(temp)
            temp.chmod(0o600)
            temp.replace(file)


def array_rows(stream, block_size: int = 65536):
    """Stream one JSON array. The opening bracket has already been consumed."""
    decoder = json.JSONDecoder()
    buffer = ""
    eof = False
    first = True
    while True:
        buffer = buffer.lstrip()
        if not buffer and not eof:
            buffer = stream.read(block_size)
            eof = not buffer
            continue
        if buffer.startswith("]"):
            if buffer[1:].strip() or any(part.strip() for part in iter(lambda: stream.read(block_size), "")):
                raise ValueError("unexpected content after JSON array")
            return
        if not first:
            if not buffer.startswith(","):
                raise ValueError("expected comma or closing bracket in JSON array")
            buffer = buffer[1:]
        while True:
            buffer = buffer.lstrip()
            try:
                row, end = decoder.raw_decode(buffer)
                # A scalar at the end of a block can continue in the next block.
                if end < len(buffer) and (buffer[end].isspace() or buffer[end] in ",]"):
                    break
                if eof:
                    if end == len(buffer):
                        break
                    raise ValueError("malformed token in JSON array")
            except json.JSONDecodeError:
                if eof:
                    raise ValueError("malformed or incomplete JSON array") from None
            block = stream.read(block_size)
            eof = not block
            buffer += block
        yield row
        buffer = buffer[end:]
        first = False


def file_rows(path: Path):
    """Read JSON list or JSONL. Malformed JSONL rows remain rejectable records."""
    with path.open(encoding="utf-8-sig") as f:
        first = next((c for c in iter(lambda: f.read(1), "") if not c.isspace()), "")
        if first == "[":
            yield from array_rows(f)
        else:
            f.seek(0)
            for line in f:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        yield line.rstrip("\n")


def text_field(row, key: str) -> str:
    value = row.get(key) if isinstance(row, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid {key}")
    return value


def split_cases(cases: list[dict], seed: int = 42) -> tuple[list[dict], dict]:
    """Group conversations, explicit scenario families, identical and near-identical questions."""
    def root(k):
        while roots[k] != k:
            roots[k] = roots[roots[k]]
            k = roots[k]
        return k

    def connect(a, b):
        ra, rb = sorted([root(a), root(b)])
        roots[rb] = ra

    roots = {c["conversation_id"]: c["conversation_id"] for c in cases}
    families, exact = {}, {}
    grams_seen = []
    prefixes = defaultdict(list)
    for row in sorted(cases, key=lambda c: (c["conversation_id"], c["turn_id"])):
        cid = row["conversation_id"]
        fam = row.get("scenario_family_id")
        if fam:
            connect(cid, families.setdefault(fam, cid))
        prefixes[cid].append(" ".join(re.findall(r"\w+", normalize(row["question"]))))
        question = " / ".join(prefixes[cid])
        if question in exact:
            connect(cid, exact[question])
            continue
        exact[question] = cid
        if len(question) < 12:
            continue
        grams = {question[i:i+3] for i in range(len(question) - 2)}
        for other, other_cid in grams_seen:
            if min(len(other), len(grams)) >= .9 * max(len(other), len(grams)):
                if len(grams & other) >= .9 * len(grams | other):
                    connect(cid, other_cid)
        grams_seen.append((grams, cid))
    groups = sorted({root(k) for k in roots})
    official = {root(c["conversation_id"]): set() for c in cases}
    for row in cases:
        official[root(row["conversation_id"])].add(row.get("split"))
    if any(s != {None} for s in official.values()):
        if any(len(s) != 1 or None in s for s in official.values()):
            raise ValueError("missing official split or grouped family crosses official splits")
        split = {k: next(iter(s)) for k, s in official.items()}
        mode = "official"
    else:
        random.Random(seed).shuffle(groups)
        # Preserve all three splits when the number of independent families permits it.
        n = len(groups)
        n_dev = n_test = max(1, round(n * .2)) if n >= 3 else 0
        split = {key: "train" if i < n - n_dev - n_test else "dev" if i < n - n_test else "test"
                 for i, key in enumerate(groups)}
        mode = "generated"
    result = [dict(c, split=split[root(c["conversation_id"])], split_group=root(c["conversation_id"]))
              for c in cases]
    observed_groups = defaultdict(set)
    for row in result:
        observed_groups[row["split_group"]].add(row["split"])
    return sorted(result, key=lambda c: (c["conversation_id"], c["turn_id"])), {
        "mode": mode, "seed": seed, "group_count": len(groups), "case_counts": dict(Counter(c["split"] for c in result)),
        "grouping": "conversation, source family if supplied, normalized exact or trigram Jaccard >= 0.90 for user-question prefixes >=12 characters",
        "cross_group_leakage_count": sum(len(splits) > 1 for splits in observed_groups.values()), "retrieval_corpus": "Shared document-only corpus across splits",
        "limitation": "Unlabeled paraphrases below the similarity threshold may cross groups.",
    }


def canonicalize(qa_rows, doc_rows, dest: Path, revision: str, source_uri: str, manifest=None) -> None:
    """Publish a complete conversion atomically into a new output directory."""
    if dest.exists():
        raise FileExistsError(f"output directory already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        stage = Path(directory) / "result"
        stage.mkdir(mode=0o700)
        counts, seen_ids, doc_hashes = Counter(), set(), Counter()
        reject_counts, missing_counts = Counter(), Counter()
        reject_path = stage / "rejected_records.jsonl"
        reject_path.touch()

        def reject(subset, idx, reason, row):
            reject_counts[subset] += 1
            missing_counts[subset] += reason.startswith("missing")
            entry = {"subset": subset, "source_row": idx, "reason": reason, "source_record": row}
            with reject_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")

        with (stage / "documents.jsonl").open("w", encoding="utf-8") as out:
            for idx, row in enumerate(doc_rows, 1):
                counts["Documents"] += 1
                try:
                    doc_id, raw = text_field(row, "id"), text_field(row, "content")
                    if doc_id in seen_ids:
                        raise ValueError("duplicate document id")
                    if any(key in row for key in ("question", "ground_truth", "conversation_id")):
                        raise ValueError("QA fields in document input")
                except ValueError as e:
                    reject("Documents", idx, str(e), row)
                    continue
                seen_ids.add(doc_id)
                normalized = normalize(raw)
                doc_hashes[digest(normalized)] += 1
                record = {"doc_id": doc_id, "raw_id": doc_id, "raw_text": raw, "normalized_text": normalized,
                          "source_uri": source_uri, "revision": revision, "content_sha256": digest(raw),
                          **dict.fromkeys(DOC_FIELDS)}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        sessions = defaultdict(list)
        invalid = set()
        for idx, row in enumerate(qa_rows, 1):
            counts["QA"] += 1
            try:
                cid = text_field(row, "conversation_id")
                question, truth = text_field(row, "question"), text_field(row, "ground_truth")
                turn = row.get("turn_id")
                if type(turn) is not int or turn < 0:
                    raise ValueError("invalid turn_id")
                if row.get("split") not in (None, "train", "dev", "validation", "test"):
                    raise ValueError("unknown split name")
                family = row.get("scenario_family_id")
                if family is not None and (not isinstance(family, str) or not family.strip()):
                    raise ValueError("invalid scenario_family_id")
            except ValueError as e:
                reject("QA", idx, str(e), row)
                if isinstance(row, dict) and isinstance(row.get("conversation_id"), str):
                    invalid.add(row["conversation_id"])
                continue
            case = {"case_id": digest(json.dumps([cid, turn])), "conversation_id": cid,
                    "turn_id": turn, "question": question, "ground_truth": truth, "split": row.get("split"),
                    "scenario_family_id": family, "label_status": "unreviewed", **dict.fromkeys(NULL_FIELDS)}
            sessions[cid].append((idx, row, case))
        valid = []
        for cid, records in sessions.items():
            turns = sorted(c["turn_id"] for _, _, c in records)
            if cid in invalid or turns != list(range(len(turns))):
                for idx, row, _ in records:
                    reject("QA", idx, "incomplete or duplicate turns within conversation", row)
            else:
                valid.extend(c for _, _, c in records)
        cases, report = split_cases(valid)
        rows_json(stage / "cases.jsonl", cases)
        public_fields = ("case_id", "conversation_id", "turn_id", "question", "split")
        rows_json(stage / "runtime_questions.jsonl", ({k: c[k] for k in public_fields} for c in cases))
        columns = ("case_id", "conversation_id", "scenario_family_id", "split_group", "split", "content_hash")
        rows_csv(stage / "split_manifest.csv", columns, (dict(c, content_hash=digest(json.dumps(c, sort_keys=True))) for c in cases))
        report["normalized_duplicate_document_texts_beyond_first"] = sum(v - 1 for v in doc_hashes.values())
        dump(stage / "leakage_report.json", report)
        dump(stage / "split_hashes.json", {"sha256": hashlib.sha256((stage / "split_manifest.csv").read_bytes()).hexdigest()})
        quality = []
        for subset, passed in (("Documents", len(seen_ids)), ("QA", len(cases))):
            rejected = reject_counts[subset]
            assert passed + rejected == counts[subset]
            quality.append(dict(subset=subset, check_id="row_validation", total=counts[subset], passed=passed,
                                failed=rejected, missing=missing_counts[subset],
                                status="REJECTS" if rejected else "PASS"))
        rows_csv(stage / "data_quality.csv", quality[0], quality)
        dump(stage / "schema_report.json", {"revision": revision, "QA": {"accepted": len(cases)},
             "Documents": {"accepted": len(seen_ids)}, "source_rows": dict(counts), "rejected": sum(reject_counts.values())})
        if manifest:
            rows_csv(stage / "file_manifest.csv", manifest[0], manifest)
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("acquire")
    p.add_argument("--out", type=Path, required=True, help="private directory for authorized raw files")
    p = sub.add_parser("import")
    p.add_argument("--raw", type=Path, required=True, help="authorized pinned QA.json and Documents.json")
    p.add_argument("--out", type=Path, required=True, help="new private canonical directory")
    a = parser.parse_args()
    if a.action == "probe":
        result = probe()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        dump(a.out, result)
    elif a.action == "acquire":
        acquire(a.out)
    else:
        manifest = [verify_file(a.raw / name) for name in SOURCE_FILES]
        canonicalize(file_rows(a.raw / "QA.json"), file_rows(a.raw / "Documents.json"),
                     a.out, REVISION, SOURCE, manifest)


if __name__ == "__main__":
    main()
