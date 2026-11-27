"""Run and score the frozen, single-document Persian reading panel."""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from trustcourt.data import Document, chunk_document
from trustcourt.pipeline import Engine, Query
from trustcourt.retrieval import Index

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "evidence/language"

def infer(inputs):
    predictions = {}
    for key, passage in inputs.items():
        document = Document(key, "طرح «بلوط». " + passage,
                            metadata={"scope":"*", "temporal":False, "provenance":"fictional:" + key})
        engine = Engine(Index(chunk_document(document)))
        result = engine.run(Query(key, key, 1, "در طرح «بلوط» مهلت ثبت درخواست چند روز است؟"))
        predictions[key] = result
    return predictions

def run(out):
    out.mkdir(parents=True, exist_ok=True)
    for line in (PANEL / "freeze.sha256").read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    panel = json.loads((PANEL/"panel.json").read_text())
    inputs = {f"L{i+1:02}": row[2] for i, row in enumerate(panel)}
    predictions = infer(inputs)
    rows = []
    for (key, pred), (pair, variant, _, gold) in zip(predictions.items(), panel, strict=True):
        correct = ((pred.status == "ABSTAIN") if gold is None
                   else (pred.status == "ANSWER" and pred.days == gold))
        rows.append(dict(case_id=key, pair=pair, variant=variant, expected_days=gold,
                         expected_status="ANSWER" if gold is not None else "ABSTAIN",
                         status=pred.status, days=pred.days, correct=int(correct),
                         reason=pred.reason, searches=len(pred.searches)))
    with (out/"per_case.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    (out/"predictions.jsonl").write_text("".join(json.dumps(asdict(p),sort_keys=True,ensure_ascii=False)+"\n"
                                                for p in predictions.values()))
    summary = {"n":len(rows),"correct_decisions":sum(r["correct"] for r in rows),
               "answered":sum(r["status"]=="ANSWER" for r in rows),
               "correct_answers":sum(r["correct"] for r in rows if r["status"]=="ANSWER"),
               "correct_abstentions":sum(r["correct"] for r in rows if r["status"]=="ABSTAIN"),
               "target_answers":sum(r["expected_status"]=="ANSWER" for r in rows),
               "errors":sum(r["status"]=="ERROR" for r in rows),"provider_calls":0}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=PANEL/"results")
    run(parser.parse_args().output)
