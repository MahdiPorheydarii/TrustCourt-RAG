"""Run a frozen synthetic suite. The inference loop has no reference labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from trustcourt import pipeline, data, retrieval
from trustcourt.data import Document, chunk_document
from trustcourt.pipeline import Engine, Exchange, Query
from trustcourt.retrieval import Index

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "evidence/experiment"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jdump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def csvout(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def infer(documents, inputs, config):
    chunks = [chunk for record in documents for chunk in chunk_document(Document(**record))]
    engine = Engine(Index(chunks), **{key: config[key] for key in
                                    ("initial_k", "challenge_k", "repair_k", "max_searches")})
    predictions = []
    traces = []
    for method in config["methods"]:
        histories = defaultdict(list)
        for record in inputs:
            q = Query(**record)
            history = histories[q.conversation_id]
            pred = engine.run(q, method, history)
            traces.append({"method": method, "case_id": q.case_id, "conversation_id": q.conversation_id,
                           "turn_id": q.turn_id, "history": [asdict(x) for x in history] if method != "no_history" else []})
            history.append(Exchange(q.conversation_id, q.turn_id, q.question, pred.answer))
            predictions.append(asdict(pred))
    return predictions, traces


def div(a, b):
    return a / b if b else None


def metrics(rows):
    n = len(rows)
    answer = sum(r["status"] == "ANSWER" for r in rows)
    errors = sum(r["status"] == "ERROR" for r in rows)
    positives = sum(r["expected_status"] == "ANSWER" for r in rows)
    correct_answer = sum(r["correct"] and r["status"] == "ANSWER" for r in rows)
    correct_abstain = sum(r["correct"] and r["status"] == "ABSTAIN" for r in rows)
    searches = sum(r["searches"] for r in rows)
    return dict(n=n, expected_answers=positives, answered=answer, correct_answers=correct_answer,
                correct_abstentions=correct_abstain, wrong_answers=answer-correct_answer,
                errors=errors, decisions_correct=correct_answer+correct_abstain,
                decision_agreement=(correct_answer+correct_abstain)/n, coverage=answer/n,
                selective_error=div(answer-correct_answer, answer),
                answerable_accuracy=div(correct_answer, positives), search_calls=searches,
                mean_searches=searches/n)


def evaluate(predictions, labels):
    by_case = {r["case_id"]: r for r in labels}
    rows = []
    for pred in predictions:
        label = by_case[pred["case_id"]]
        ok = pred["status"] == label["expected_status"] and pred["days"] == label["expected_days"]
        rows.append({**label, "method": pred["method"], "status": pred["status"], "days": pred["days"],
                     "correct": int(ok), "reason": pred["reason"], "searches": len(pred["searches"]),
                     "provider_calls": 0, "n_citations": len(pred["citations"])})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    mechanisms = list(dict.fromkeys(r["mechanism"] for r in rows))
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["method"], r["mechanism"]].append(r)
    aggregate = [dict(method=m, **metrics([r for r in rows if r["method"] == m])) for m in methods]
    strata = [dict(method=m, mechanism=k, **metrics(grouped[m,k])) for k in mechanisms for m in methods]
    rng = random.Random(42)
    draws = [rng.choices(mechanisms, k=len(mechanisms)) for _ in range(2000)]
    paired = []
    for m in methods:
        if m == "proposed":
            continue
        for endpoint in ("decision_agreement", "coverage", "mean_searches"):
            differences = {k: metrics(grouped["proposed",k])[endpoint] - metrics(grouped[m,k])[endpoint]
                           for k in mechanisms}
            replicas = sorted(mean(differences[k] for k in sample) for sample in draws)
            paired.append(dict(method_a="proposed", method_b=m, endpoint=endpoint,
                               difference=mean(differences.values()), resample_low=replicas[49],
                               resample_high=replicas[1949], n_mechanisms=len(mechanisms), n_pairs=len(labels)))
    return rows, aggregate, strata, paired


def run(frozen, output):
    spec = json.loads((frozen / "freeze.json").read_text())
    for name, digest in spec.items():
        if sha(frozen / name) != digest:
            raise ValueError("Frozen inputs changed: " + name)
    output.mkdir(parents=True, exist_ok=True)
    def load(name):
        return json.loads((frozen / f"{name}.json").read_text())
    config = load("config")
    predictions, traces = infer(load("documents"), load("inputs"), config)
    # Evaluation first sees reference labels after every method has finished.
    rows, agg, strata, paired = evaluate(predictions, load("labels"))
    for name, records in [("predictions", predictions), ("conversation_trace", traces)]:
        with (output / f"{name}.jsonl").open("w") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    for name, records in [("per_case", rows), ("aggregate", agg), ("by_mechanism", strata), ("paired", paired)]:
        csvout(output / f"{name}.csv", records)
    manifest = {"kind": "fictional controlled-language diagnostic", "source_hashes": {
        Path(p).name: sha(Path(p)) for p in (pipeline.__file__, data.__file__, retrieval.__file__, __file__)},
        "frozen_inputs": spec, "n_documents": len(load("documents")), "n_cases": len(load("inputs")),
        "n_predictions": len(predictions), "n_methods": len(config["methods"]), "provider_calls": 0,
        "status_counts": Counter(p["status"] for p in predictions),
        "generated_artifacts": {p.name: sha(p) for p in sorted(output.iterdir()) if p.suffix in (".csv",".jsonl")}}
    jdump(output / "run_manifest.json", manifest)
    return agg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frozen", type=Path, default=EXPERIMENT / "frozen")
    p.add_argument("--output", type=Path, default=EXPERIMENT / "results")
    args = p.parse_args()
    for row in run(args.frozen, args.output):
        print(f"{row['method']:<16} agreement {row['decisions_correct']}/{row['n']}, searches {row['search_calls']}")
