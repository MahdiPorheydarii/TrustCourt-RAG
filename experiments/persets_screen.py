"""Screen a hash-verified PerSets snapshot. Only aggregate diagnostics are public."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from experiments.persets_access import MANIFEST, RAW, REV, ROOT, sha

TRANSLATE = str.maketrans("يكى٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹\u200c\u200dـ", "یکی01234567890123456789   ")
MARKS = re.compile(r"[\u064b-\u065f\u0670]")
SPACE = re.compile(r"\s+")
TIMING = re.compile(r"مهلت|فرصت|موعد|(?:تا|ظرف) چند روز|چند روز (?:وقت|زمان)|چقدر (?:وقت|زمان)|تا کی\b|تا چه زمانی")
PROCEDURE = re.compile(r"دادخواست|تجدید\s*نظر|اعاده دادرسی|فرجام|واخواهی|اعتراض|شکایت|شکواییه|ثبت درخواست")
DAY = re.compile(r"(?<![\w./])([0-9]+)\s*روز(?:ه|ی)?(?![\w])")
ARTICLE_NUMBER = re.compile(r"(?<!\w)ماده(?:\s*ی)?\s*([0-9]+)(?!\d)")
PREFIX = b"TrustCourt-PerSets-screen-v1\0"


def normalize(value):
    if not isinstance(value, str):
        return ""
    return SPACE.sub(" ", MARKS.sub("", value.translate(TRANSLATE))).strip()


def screen(raw, out, packet=None):
    source = json.loads(MANIFEST.read_text())
    if source["revision"] != REV:
        raise ValueError("Unexpected source revision")
    counts = Counter()
    fields = Counter()
    ids, texts = set(), set()
    selected = []
    for shard in source["shards"]:
        path = raw / shard["name"]
        if path.stat().st_size != shard["bytes"] or sha(path) != shard["sha256"]:
            raise ValueError(f"Shard does not match the published file: {path.name}")
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                row = json.loads(line)
                fields.update(row.keys())
                counts["rows"] += 1
                record_id = row.get("id")
                if record_id is not None and str(record_id).strip():
                    ids.add(str(record_id))
                replies = row.get("answers")
                if not isinstance(replies, list) or any(not isinstance(r, str) for r in replies):
                    raise TypeError(f"Invalid answers field at {path.name}:{line_no}")
                nonempty = [r for r in replies if r.strip()]
                counts["nonempty_text_replies_on_all_rows"] += len(nonempty)
                counts["rows_without_nonempty_reply"] += not nonempty
                title = normalize(row.get("questionTitle"))
                body = normalize(row.get("questionBody"))
                if not (title or body):
                    continue
                counts["nonempty_question_rows"] += 1
                identity = (title + "\0" + body).encode()
                key = hashlib.sha256(identity).digest()
                if key in texts:
                    continue
                texts.add(key)
                question = title + " " + body
                timing = bool(TIMING.search(question))
                procedure = bool(PROCEDURE.search(question))
                counts["timing_cue"] += timing
                counts["procedure_cue"] += procedure
                if not (timing and procedure):
                    continue
                counts["candidates"] += 1
                rank = hashlib.sha256(PREFIX + identity).hexdigest()
                if packet is not None:
                    selected.append((rank, {"sample_key": rank, "shard": path.name, "line": line_no,
                                            "source_id": record_id, "title": row.get("questionTitle"),
                                            "question": row.get("questionBody")}))
                    if len(selected) > 64:
                        selected = sorted(selected)[:32]
                values = []
                distinct_replies = {normalize(r) for r in nonempty}
                counts["with_numbered_article_mention_in_reply"] += any(ARTICLE_NUMBER.search(r) for r in distinct_replies)
                for reply in distinct_replies:
                    numbers = {int(m) for m in DAY.findall(reply)}
                    if len(numbers) == 1:
                        values.append(numbers.pop())
                counts["with_any_single_value_reply"] += bool(values)
                if len(values) >= 2:
                    counts["with_multiple_single_value_replies"] += 1
                    counts["same_mentioned_day" if len(set(values)) == 1 else "different_mentioned_days"] += 1
    counts.update(unique_normalized_questions=len(texts), distinct_nonempty_ids=len(ids))
    out.mkdir(parents=True, exist_ok=True)
    result = {"repo": source["repo"], "revision": REV, "source_manifest_sha256": sha(MANIFEST),
              "screen_script_sha256": sha(Path(__file__)), "shards_verified": len(source["shards"]),
              "fields_row_counts": dict(sorted(fields.items())), "counts": dict(sorted(counts.items()))}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if packet is not None:
        packet.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        packet.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in sorted(selected)[:32]))
        packet.chmod(0o600)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=ROOT / "evidence/persets")
    parser.add_argument("--private-packet", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.raw, args.out, args.private_packet), indent=2))
