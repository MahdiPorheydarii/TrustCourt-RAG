"""Score the locked original reader and guarded reader on an independently written synthetic panel."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from experiments.run_fixture import ROOT, csvout, jdump, sha
from experiments.run_override_guard import GUARD_DIGEST
from trustcourt import override_guard
from trustcourt.data import Document, chunk_document
from trustcourt.override_guard import GuardedEngine
from trustcourt.pipeline import Engine, Query
from trustcourt.retrieval import Index

PANEL = ROOT / "evidence/override-panel"

def infer(items):
    rows = []
    for item in items:
        q = Query(**{k:v for k,v in item.items() if k!="documents"})
        index = Index([c for d in item["documents"] for c in chunk_document(Document(**d))])
        base = Engine(index).run(q)
        guarded = GuardedEngine(index).run(q)
        if base.searches != guarded.searches:
            raise ValueError("The terminal check changed the retrieval comparison")
        rows.extend([(q.case_id, "original", asdict(base)),(q.case_id, "guarded", asdict(guarded))])
    return rows

def run(out):
    frozen = json.loads((PANEL/"freeze.json").read_text())
    if sha(Path(override_guard.__file__)) != GUARD_DIGEST:
        raise ValueError("Changed guard implementation")
    for name,expected in frozen["sha256"].items():
        if sha(PANEL/name) != expected:
            raise ValueError(f"Changed locked panel file {name}")
    predictions = infer(json.loads((PANEL/"inputs.json").read_text()))
    labels = {r["case_id"]:r for r in json.loads((PANEL/"labels.json").read_text())}
    rows = []
    for key, arm, p in predictions:
        gold = labels[key]
        correct = p["days"] == gold["expected_days"] and p["status"] == gold["expected_status"]
        rows.append(dict(case_id=key,pair=gold["pair_id"],arm=arm,expected_status=gold["expected_status"],
                         expected_days=gold["expected_days"],status=p["status"],days=p["days"],
                         correct=int(correct),reason=p["reason"],searches=len(p["searches"])))
    if len(rows) != 2*frozen["n_cases"] or len(labels) != frozen["n_cases"]:
        raise ValueError("Incomplete experiment")
    out.mkdir(parents=True,exist_ok=True)
    csvout(out/"per_case.csv",rows)
    (out/"predictions.jsonl").write_text("".join(json.dumps({"arm":arm,**p},ensure_ascii=False,sort_keys=True)+"\n"
                                                 for _,arm,p in predictions))
    agg = []
    for arm in ("original","guarded"):
        group = [r for r in rows if r["arm"]==arm]
        agg.append(dict(arm=arm,cases=len(group),correct_decisions=sum(r["correct"] for r in group),
                        correct_answers=sum(r["correct"] for r in group if r["status"]=="ANSWER"),
                        wrong_answers=sum(not r["correct"] for r in group if r["status"]=="ANSWER"),
                        correct_abstentions=sum(r["correct"] for r in group if r["status"]=="ABSTAIN"),
                        missed_answers=sum(not r["correct"] for r in group if r["status"]=="ABSTAIN"),
                        errors=sum(r["status"]=="ERROR" for r in group), searches=sum(r["searches"] for r in group)))
    csvout(out/"aggregate.csv",agg)
    paired = []
    for case in labels:
        a,b = [r for r in rows if r["case_id"] == case]
        if a["arm"] != "original" or b["arm"] != "guarded":
            raise ValueError("Comparison arms differ from protocol")
        paired.append(dict(case_id=case,pair=a["pair"],determinate=a["expected_status"]=="ANSWER",
                           old_action=a["status"],new_action=b["status"],
                           old_correct=a["correct"],new_correct=b["correct"],
                           old_days=a["days"],new_days=b["days"],veto=b["reason"]=="UNREADABLE_OVERRIDE"))
    csvout(out/"transitions.csv",paired)
    jdump(out/"manifest.json",{"case_files":frozen["sha256"],"guard_sha256":GUARD_DIGEST,
                              "equal_per_case_search_traces":True,"provider_calls":0})
    print(agg)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=PANEL/"results")
    run(parser.parse_args().output)
