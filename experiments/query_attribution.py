"""Isolate second-query components on the original, fixed fictional procedures."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from experiments.run_fixture import EXPERIMENT, ROOT, csvout, jdump, sha
from trustcourt.data import Document, chunk_document, normalize
from trustcourt.pipeline import (
    TOPIC, Engine, Exchange, Frame, Prediction, Query, extract_claims, judge, route, verify,
)
from trustcourt.retrieval import Index

STUDY = ROOT / "evidence/query_attribution"
FROZEN = EXPERIMENT / "frozen"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_files(base, hashes):
    for name, expected in hashes.items():
        if sha(base / name) != expected:
            raise ValueError(f"Changed frozen input: {base.name}/{name}")


@dataclass(frozen=True)
class Arm:
    name: str
    occurrences: int = 0
    vocabulary: str = ""


def arms(design):
    controls = [Arm(name) for name in design["controls"]]
    factorial = [Arm(f"topic{n}_{v}", n, v) for n in design["factorial_name_counts"]
                 for v in design["vocabulary"]]
    return controls + factorial


def search_plan(frame: Frame, arm: Arm, design: dict) -> list[tuple[str, int]]:
    if arm.name == "full_corpus":
        return []
    if arm.name == "single_k5":
        return [(frame.contextual_query, design["single_k"])]
    if arm.name == "repeat":
        second = frame.contextual_query
    else:
        second = design["query_template"].format(
            topic=frame.topic, repeat=" ".join([frame.topic] * (arm.occurrences-1)),
            words=design["vocabulary"][arm.vocabulary], scope=frame.scope,
        )
        second = " ".join(second.split())
    return [(frame.contextual_query, design["first_k"]), (second, design["second_k"])]


def infer(index: Index, items: list[dict], arm: Arm, design: dict):
    history = defaultdict(list)
    records = []
    for item in items:
        q = Query(**item)
        prior = history[q.conversation_id]
        frame = route(q, prior)
        if frame is None:
            raise ValueError(f"Missing procedure for frozen turn {q.case_id}")
        queries = []
        evidence = {}
        if arm.name == "full_corpus":
            evidence = {chunk.chunk_id: chunk for chunk in index.chunks}
        for text, k in search_plan(frame, arm, design):
            hits = index.search(text, k=k, method="hybrid")
            queries.append({"text":text, "k":k, "ranked_chunk_ids":[h.chunk.chunk_id for h in hits],
                            "ranked_doc_ids":[h.chunk.doc_id for h in hits]})
            for hit in hits:
                evidence[hit.chunk.chunk_id] = hit.chunk
        winners, snapshot = verify(frame, evidence, extract_claims, temporal=True, flat=False)
        reason, info = judge(winners, snapshot, frame)
        prediction = Prediction(q.case_id, arm.name, reason=reason)
        if reason == "VERIFIED":
            Engine._answer(prediction, frame, winners, evidence, reason, info)
        prior.append(Exchange(q.conversation_id, q.turn_id, q.question, prediction.answer))
        same_topic_docs = {chunk.doc_id for chunk in evidence.values()
                           if {normalize(t) for t in TOPIC.findall(chunk.text)} == {normalize(frame.topic)}}
        claim_docs = {evidence[claim["chunk_id"]].doc_id for claim in snapshot["candidate_claims"]}
        records.append({
            "arm":arm.name, "case_id":q.case_id, "turn_id":q.turn_id, "topic":frame.topic,
            "status":prediction.status, "days":prediction.days, "reason":reason,
            "citations":prediction.citations, "queries":queries,
            "distinct_chunk_ids":list(evidence), "same_topic_docs":sorted(same_topic_docs),
            "candidate_docs":sorted(claim_docs),
            "applicability":snapshot["applicability"],
        })
    return records


def score(predictions, labels):
    reference = {g["case_id"]:g for g in labels}
    if len(labels) != len(reference):
        raise ValueError("Duplicate evaluation case")
    rows = []
    for arm, turns in predictions.items():
        if len(turns) != len(reference) or {p["case_id"] for p in turns} != set(reference):
            raise ValueError(f"Incomplete case set for {arm}")
        for p in turns:
            g = reference[p["case_id"]]
            correct = p["status"] == g["expected_status"] and p["days"] == g["expected_days"]
            rows.append({
                "arm":arm, "case_id":p["case_id"], "turn":p["turn_id"], "mechanism":g["mechanism"],
                "target_status":g["expected_status"], "target_days":g["expected_days"],
                "status":p["status"], "days":p["days"], "reason":p["reason"], "correct":int(correct),
                "index_queries":len(p["queries"]), "requested_slots":sum(q["k"] for q in p["queries"]),
                "distinct_chunks":len(p["distinct_chunk_ids"]), "same_topic_docs":len(p["same_topic_docs"]),
                "candidate_docs":len(p["candidate_docs"]),
            })
    return rows


def aggregate(rows):
    return {
        "arm":rows[0]["arm"], "turns":len(rows), "agreement":sum(r["correct"] for r in rows),
        "correct_answers":sum(r["correct"] for r in rows if r["status"] == "ANSWER"),
        "wrong_answers":sum(1-r["correct"] for r in rows if r["status"] == "ANSWER"),
        "correct_abstentions":sum(r["correct"] for r in rows if r["status"] == "ABSTAIN"),
        "missed_answers":sum(1-r["correct"] for r in rows if r["status"] == "ABSTAIN"),
        "errors":sum(r["status"] == "ERROR" for r in rows),
        "index_queries":sum(r["index_queries"] for r in rows),
        "requested_slots":sum(r["requested_slots"] for r in rows),
        "distinct_chunks_summed_over_turns":sum(r["distinct_chunks"] for r in rows),
        "turns_with_same_topic":sum(r["same_topic_docs"] > 0 for r in rows),
        "turns_with_readable_claim":sum(r["candidate_docs"] > 0 for r in rows),
    }


def contrasts(grouped):
    comparisons = []
    for left, right in [
        ("repeat", "topic2_exception"), ("repeat", "topic1_none"), ("repeat", "single_k5"),
        ("single_k5", "topic2_exception"), ("topic2_exception", "full_corpus"),
        *((f"topic1_{v}", f"topic2_{v}") for v in ("none","filing","exception")),
        *((f"topic{n}_{old}", f"topic{n}_{new}") for n in (1,2)
          for old,new in (("none","filing"),("none","exception"),("filing","exception"))),
    ]:
        a = {r["case_id"]:r for r in grouped[left]}
        changed = [r for r in grouped[right]
                   if (r["status"],r["days"]) != (a[r["case_id"]]["status"],a[r["case_id"]]["days"])]
        gained = sum(r["correct"] > a[r["case_id"]]["correct"] for r in changed)
        lost = sum(r["correct"] < a[r["case_id"]]["correct"] for r in changed)
        comparisons.append({"left":left, "right":right, "different_decisions":len(changed),
                            "gains":gained, "losses":lost, "net_agreement":gained-lost,
                            "different_case_ids":" ".join(r["case_id"] for r in changed)})
    return comparisons


def run(output):
    design_hashes = read_json(STUDY / "freeze.json")["sha256"]
    validate_files(STUDY, design_hashes)
    design = read_json(STUDY / "design.json")
    if sha(FROZEN / "freeze.json") != design["frozen_fixture_manifest_sha256"]:
        raise ValueError("Unexpected fixture revision")
    fixture_hashes = read_json(FROZEN / "freeze.json")
    validate_files(FROZEN, fixture_hashes)
    documents = read_json(FROZEN / "documents.json")
    index = Index(chunk for record in documents for chunk in chunk_document(Document(**record)))
    items = read_json(FROZEN / "inputs.json")
    predictions = {arm.name:infer(index, items, arm, design) for arm in arms(design)}
    rows = score(predictions, read_json(FROZEN / "labels.json"))
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    output.mkdir(parents=True, exist_ok=True)
    csvout(output/"per_case.csv",rows)
    csvout(output/"aggregate.csv", [aggregate(group) for group in grouped.values()])
    csvout(output/"paired.csv", contrasts(grouped))
    with (output/"traces.jsonl").open("w",encoding="utf-8") as f:
        for turns in predictions.values():
            for trace in turns:
                f.write(json.dumps(trace,ensure_ascii=False,sort_keys=True)+"\n")
    jdump(output/"manifest.json", {"experiment":"exploratory query attribution",
          "design_hashes":design_hashes, "fixture_hashes":fixture_hashes,
          "source_hashes":{name:sha(ROOT/name) for name in (
              "experiments/query_attribution.py","experiments/run_fixture.py",
              "trustcourt/pipeline.py","trustcourt/data.py","trustcourt/retrieval.py")},
          "arms":len(predictions), "predictions":len(rows), "external_calls":0,
          "output_hashes":{name:sha(output/name) for name in (
              "per_case.csv","aggregate.csv","paired.csv","traces.jsonl")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=STUDY/"results")
    run(parser.parse_args().output)
