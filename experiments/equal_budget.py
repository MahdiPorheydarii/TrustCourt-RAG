"""Secondary paired control for the wording of the second retrieval query."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from experiments.run_fixture import EXPERIMENT, csvout, sha
from trustcourt.data import Document, chunk_document
from trustcourt.pipeline import Engine, Exchange, Prediction, Query, extract_claims, judge, route, verify
from trustcourt.retrieval import Index

def infer(index, items, targeted, repair):
    history = {}
    predictions = []
    for item in items:
        query = Query(**item)
        prior = history.setdefault(query.conversation_id, [])
        frame = route(query, prior)
        if frame is None:
            raise ValueError("Matched-query design requires a routed topic on every turn")
        targeted_query = f"طرح «{frame.topic}» {frame.topic} تبصره استثنا اصلاحیه تعارض گروه {frame.scope}"
        searches = [(frame.contextual_query, 1),
                    (targeted_query if targeted else frame.contextual_query, 4)]
        if repair:
            searches.append((f"{frame.topic} {frame.topic} مهلت ثبت درخواست فرصت تسلیم تقاضا گروه {frame.scope}", 4))
        method = ("target" if targeted else "repeat") + ("_three" if repair else "_two")
        out = Prediction(query.case_id, method)
        evidence = {}
        for text, depth in searches:
            hits = index.search(text, k=depth, method="hybrid")
            out.searches.append({"query":text, "k":depth,"hits":[h.chunk.chunk_id for h in hits]})
            for hit in hits:
                evidence[hit.chunk.chunk_id] = hit.chunk
        winners, snapshot = verify(frame, evidence, extract_claims, True, False)
        reason, info = judge(winners, snapshot, frame)
        if reason == "VERIFIED":
            Engine._answer(out, frame, winners, evidence, reason, info)
        else:
            out.reason = reason
        prior.append(Exchange(query.conversation_id, query.turn_id, query.question, out.answer))
        predictions.append(asdict(out))
    return predictions

def run(output):
    output.mkdir(parents=True, exist_ok=True)
    frozen = EXPERIMENT / "frozen"
    hashes = json.loads((frozen / "freeze.json").read_text())
    if any(sha(frozen / name) != digest for name,digest in hashes.items()):
        raise ValueError("Changed fixture inputs")
    documents = json.loads((frozen/"documents.json").read_text())
    index = Index([c for d in documents for c in chunk_document(Document(**d))])
    items = json.loads((frozen/"inputs.json").read_text())
    predictions = [p for repair in (False,True) for target in (False,True)
                   for p in infer(index, items, target, repair)]
    labels = {r["case_id"]:r for r in json.loads((frozen/"labels.json").read_text())}
    rows = []
    for p in predictions:
        gold = labels[p["case_id"]]
        correct = p["status"] == gold["expected_status"] and p["days"] == gold["expected_days"]
        rows.append(dict(method=p["method"],case_id=p["case_id"],mechanism=gold["mechanism"],
                         status=p["status"],days=p["days"],correct=int(correct),
                         searches=len(p["searches"]),search_slots=sum(s["k"] for s in p["searches"]),
                         distinct_hits=len({h for s in p["searches"] for h in s["hits"]})))
    csvout(output/"per_case.csv",rows)
    agg = []
    for method in dict.fromkeys(r["method"] for r in rows):
        group=[r for r in rows if r["method"]==method]
        agg.append(dict(method=method,n=len(group),correct=sum(r["correct"] for r in group),
                        answered=sum(r["status"]=="ANSWER" for r in group),
                        wrong_answers=sum(r["status"]=="ANSWER" and not r["correct"] for r in group),
                        index_searches=sum(r["searches"] for r in group),
                        requested_hits=sum(r["search_slots"] for r in group),
                        distinct_hits_across_turns=sum(r["distinct_hits"] for r in group)))
    csvout(output/"aggregate.csv",agg)
    print(agg)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=EXPERIMENT.parent/"matched")
    run(p.parse_args().output)
