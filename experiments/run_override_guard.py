"""Post hoc rerun of the original frozen diagnostics with a final explicit-override guard."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from trustcourt.data import Document, chunk_document
from trustcourt.override_guard import GuardedEngine, REASON
from trustcourt.pipeline import Exchange, Query
from trustcourt.retrieval import Index

from .run_fixture import EXPERIMENT, ROOT, csvout, jdump, sha
from .run_language import PANEL

DESTINATION = ROOT / "evidence/override_guard"
GUARD_DIGEST = "fe2024542ca4c87ac7b5acc1bd3dea0ada614d8cec9101db8a11ddaadcd4bdc1"


def predictions(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def infer_fixture():
    frozen = EXPERIMENT / "frozen"
    def read(stem):
        return json.loads((frozen / (stem + ".json")).read_text())
    for filename, digest in read("freeze").items():
        if sha(frozen / filename) != digest:
            raise ValueError("Fixture freeze mismatch")
    chunks = [c for d in read("documents") for c in chunk_document(Document(**d))]
    engine = GuardedEngine(Index(chunks))
    history = defaultdict(list)
    outputs = []
    for record in read("inputs"):
        q = Query(**record)
        p = engine.run(q, history[q.conversation_id])
        history[q.conversation_id].append(Exchange(q.conversation_id, q.turn_id, q.question, p.answer))
        outputs.append(asdict(p))
    return outputs, read("labels")


def infer_language():
    for entry in (PANEL/"freeze.sha256").read_text().splitlines():
        digest, name = entry.split()
        if sha(ROOT/name) != digest:
            raise ValueError("Language-panel freeze mismatch")
    panel = json.loads((PANEL / "panel.json").read_text())
    outputs = []
    for i, (_, _, passage, _) in enumerate(panel, 1):
        key = f"L{i:02}"
        document = Document(key, "طرح «بلوط». " + passage,
                            metadata={"scope":"*", "temporal":False, "provenance":"fictional:" + key})
        engine = GuardedEngine(Index(chunk_document(document)))
        p = engine.run(Query(key, key, 1, "در طرح «بلوط» مهلت ثبت درخواست چند روز است؟"))
        outputs.append(asdict(p))
    labels = [dict(case_id=f"L{i:02}", expected_status="ABSTAIN" if target is None else "ANSWER",
                   expected_days=target) for i, (_, _, _, target) in enumerate(panel, 1)]
    return outputs, labels


def evaluate(suite, measured, reference, output):
    outputs, labels = measured
    y = {r["case_id"]:r for r in labels}
    prior = {p["case_id"]:p for p in reference if p["method"] == "proposed"}
    if set(prior) != set(y) or {p["case_id"] for p in outputs} != set(y):
        raise ValueError("Inconsistent diagnostic coverage")
    if not all(p["searches"] == prior[p["case_id"]]["searches"] for p in outputs):
        raise ValueError("Guard changed a search trace on the original diagnostics")
    rows = []
    for p in outputs:
        case = p["case_id"]
        gold = y[case]
        for arm, r in (("original",prior[case]),("guarded",p)):
            correct = r["status"] == gold["expected_status"] and r["days"] == gold["expected_days"]
            rows.append(dict(suite=suite, arm=arm, case_id=case, status=r["status"], days=r["days"],
                             target=gold["expected_status"], target_days=gold["expected_days"],
                             correct=int(correct), searches=len(r["searches"]), reason=r["reason"]))
    with (output/f"{suite}_guard_traces.jsonl").open("w") as fp:
        for p in outputs:
            fp.write(json.dumps(p, ensure_ascii=False, sort_keys=True)+"\n")
    csvout(output/f"{suite}_per_case.csv", rows)
    agg = []
    for arm in ("original","guarded"):
        group = [r for r in rows if r["arm"] == arm]
        agg.append(dict(suite=suite, arm=arm, cases=len(group), correct_decisions=sum(r["correct"] for r in group),
            answers=sum(r["status"] == "ANSWER" for r in group),
            correct_answers=sum(r["correct"] and r["status"] == "ANSWER" for r in group),
            wrong_answers=sum(not r["correct"] and r["status"] == "ANSWER" for r in group),
            correct_abstentions=sum(r["correct"] and r["status"] == "ABSTAIN" for r in group),
            abstentions_on_answerable=sum(r["status"] == "ABSTAIN" and r["target"] == "ANSWER" for r in group),
            guard_abstentions=sum(r["reason"] == REASON for r in group),
            index_searches=sum(r["searches"] for r in group), errors=sum(r["status"] == "ERROR" for r in group)))
    return agg


def run(output):
    code = ROOT/"trustcourt/override_guard.py"
    old_manifest = json.loads((EXPERIMENT/"results/run_manifest.json").read_text())
    if sha(code) != GUARD_DIGEST:
        raise ValueError("The locked guard changed")
    for name in ("data.py", "retrieval.py", "pipeline.py"):
        if sha(ROOT/"trustcourt"/name) != old_manifest["source_hashes"][name]:
            raise ValueError("The reference runtime changed")
    output.mkdir(parents=True, exist_ok=True)
    primary = evaluate("fixture", infer_fixture(), predictions(EXPERIMENT/"results/predictions.jsonl"), output)
    language = evaluate("language", infer_language(), predictions(PANEL/"results/predictions.jsonl"), output)
    csvout(output/"summary.csv", primary + language)
    jdump(output/"manifest.json", {"status":"post hoc error-driven intervention",
          "guard_sha256":GUARD_DIGEST, "script_sha256":sha(Path(__file__)), "unmodified_sources":old_manifest["source_hashes"],
          "fixtures_sha256":sha(EXPERIMENT/"frozen/freeze.json"), "language_freeze_sha256":sha(PANEL/"freeze.sha256"),
          "same_per_case_search_traces":True, "provider_calls":0,"evaluated_method":"unreadable_override_guard",
          "outputs":{f.name:sha(f) for f in sorted(output.iterdir()) if f.suffix in (".csv",".jsonl")}})
    for row in primary + language:
        print(row)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DESTINATION)
    run(parser.parse_args().output)
