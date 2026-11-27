"""Post hoc query-text control with per-case matching on cost and search stage."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from trustcourt.data import Document, chunk_document
from trustcourt.pipeline import Engine, Exchange, Query
from trustcourt.retrieval import Index

from .run_fixture import EXPERIMENT, csvout, jdump, sha


class QueryTextControl:
    """Save the first query locally and optionally substitute it at the challenge stage."""
    def __init__(self, index: Index, targeted: bool):
        self.index = index
        self.targeted = targeted
        self.first_query = None
        self.actual = []

    def search(self, query, k, method):
        if self.first_query is None:
            self.first_query = query
        if not self.targeted and "تبصره استثنا اصلاحیه تعارض گروه" in query:
            query = self.first_query
        self.actual.append(query)
        return self.index.search(query, k=k, method=method)


def run(output):
    frozen = EXPERIMENT / "frozen"
    def load(name):
        return json.loads((frozen / (name + ".json")).read_text())
    for name, digest in load("freeze").items():
        if sha(frozen / name) != digest:
            raise ValueError("Changed frozen input")
    index = Index(c for d in load("documents") for c in chunk_document(Document(**d)))
    inputs = [Query(**q) for q in load("inputs")]
    results = defaultdict(dict)
    for condition in ("targeted", "repeat"):
        history = defaultdict(list)
        for query in inputs:
            wrapper = QueryTextControl(index, condition == "targeted")
            p = Engine(wrapper).run(query, "fixed_depth", history[query.conversation_id])
            history[query.conversation_id].append(Exchange(query.conversation_id, query.turn_id, query.question, p.answer))
            results[query.case_id][condition] = (p, wrapper.actual)

    rows = []
    query_log = []
    for y in load("labels"):
        case = y["case_id"]
        row = {**y}
        protocol = []
        for condition, (p, actual) in results[case].items():
            schedule = [(s["stage"], s["k"], s["arm"]) for s in p.searches]
            protocol.append(schedule)
            row.update({condition + "_status": p.status, condition + "_days": p.days,
                        condition + "_correct": int(p.status == y["expected_status"] and p.days == y["expected_days"]),
                        condition + "_searches": len(p.searches)})
            query_log.append({"case_id":case, "condition":condition, "queries":[dict(stage=stage, k=k, arm=arm,
                              actual_text=q, chunk_ids=[h["chunk_id"] for h in invocation["hits"]])
                              for (stage,k,arm),q,invocation in zip(schedule, actual, p.searches, strict=True)]})
        assert protocol[0] == protocol[1], "Search schedule changed; comparison cannot be described as matched"
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    csvout(output / "per_case.csv", rows)
    jdump(output / "actual_queries.json", query_log)
    summary = {
        "setting": "exploratory control added after primary treatment inspection",
        "n_cases":len(rows),
        "same_stage_k_arm_every_case":True,
        "same_outcomes":sum((r["targeted_days"],r["targeted_status"]) == (r["repeat_days"],r["repeat_status"]) for r in rows),
        "targeted_correct":sum(r["targeted_correct"] for r in rows),
        "repeat_correct":sum(r["repeat_correct"] for r in rows),
        "targeted_only_correct":sum(r["targeted_correct"] and not r["repeat_correct"] for r in rows),
        "repeat_only_correct":sum(r["repeat_correct"] and not r["targeted_correct"] for r in rows),
        "targeted_searches":sum(r["targeted_searches"] for r in rows),
        "repeat_searches":sum(r["repeat_searches"] for r in rows),
    }
    jdump(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=EXPERIMENT / "matched")
    run(p.parse_args().output)
