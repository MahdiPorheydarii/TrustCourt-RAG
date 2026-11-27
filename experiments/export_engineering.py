"""Project frozen synthetic predictions into diagnostic audit tables for tasks L10–L17."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from trustcourt.pipeline import DATE, DIGITS, GROUP

from .run_fixture import EXPERIMENT, ROOT, csvout, jdump


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))


def main():
    source = EXPERIMENT / "results"
    base = ROOT / "evidence/engineering"
    tasks = {i: base / f"L{i}" for i in range(10, 18)}
    for d in tasks.values():
        d.mkdir(parents=True, exist_ok=True)
    preds = [p for p in lines(source / "predictions.jsonl") if p["method"] == "proposed"]
    docs = {d["doc_id"]: d for d in json.loads((EXPERIMENT / "frozen/documents.json").read_text())}
    questions = {r["case_id"]: r["question"] for r in json.loads((EXPERIMENT / "frozen/inputs.json").read_text())}
    data = {}
    def put(task, name, **record):
        data.setdefault((task, name), []).append({"run_id": "controlled-deadline-v1", **record})
    for pred in preds:
        case = pred["case_id"]
        observed = {}
        text = questions[case]
        date = DATE.search(text.translate(DIGITS))
        scope = GROUP.search(text)
        sensitive = date is not None or (scope is not None and scope.group(1) != "عادی")
        for i, (search, snap) in enumerate(zip(pred["searches"], pred["snapshots"], strict=True), 1):
            for hit in search["hits"]:
                observed[hit["chunk_id"]] = hit["doc_id"]
            ids = {n["id"] for n in snap["nodes"]}
            assert len(ids) == len(snap["nodes"])
            assert all(e["source"] in ids and e["target"] in ids for e in snap["edges"])
            for n in snap["nodes"]:
                put(13, "graph_nodes", case_id=case, round=i, node_id=n["id"], node_type=n["kind"],
                    source_id=n.get("doc_id", "NA"))
            for j, e in enumerate(snap["edges"]):
                put(13, "graph_edges", case_id=case, round=i, edge_id=f"{case}:{i}:{j}",
                    source_node=e["source"], target_node=e["target"], relation=e["relation"],
                    validation_status="fixture_exact" if e["relation"] != "CITES" else "source_whitelisted",
                    confidence="NA")
                if e["relation"] in ("SUPPORTS_VALUE", "OPPOSES_VALUE"):
                    put(14, "nli_predictions", case_id=case, round=i, claim_id=e["target"],
                        chunk_id=e["source"][2:], p_entail="NA", p_contradict="NA", p_neutral="NA",
                        predicted_label=e["relation"], gold_label="NA", model_revision="deterministic-slot-grammar")
            put(13, "graph_checks", check_id="node_uniqueness_and_endpoints", case_id=case,
                round=i, expected="unique nodes, valid endpoints", observed=f"{len(ids)} nodes, {len(snap['edges'])} edges",
                status="PASS", reason="computed on snapshot")
            put(10, "advocate_outputs", case_id=case, round=i, proposals=snap["candidate_claims"],
                invalid_proposals=snap["rejected_proposals"])
            for proposal in snap["candidate_claims"]:
                chunk_id = proposal["chunk_id"]
                assert chunk_id in observed
                fragment = docs[observed[chunk_id]]["raw_text"][proposal["raw_start"]:proposal["raw_end"]]
                assert int(fragment) == proposal["days"]
                put(10, "claim_checks", case_id=case, round=i, claim_id=f"c:{proposal['days']}", citation_count=1,
                    valid_ids=True, support_status="fixture_numeric_slice_and_predicate", check_status="PASS")
                state = snap["applicability"][chunk_id]
                put(15, "temporal_predictions", case_id=case, round=i, claim_id=f"c:{proposal['days']}",
                    doc_id=observed[chunk_id], as_of_date=date.group() if date else "NA", validity_status=state,
                    scope_status=state if state in ("OUT_OF_SCOPE", "UNKNOWN_SCOPE") else "MATCH",
                    resolution_status=state, gold_status="NA")
            put(15, "resolution_trace", case_id=case, round=i, eligibility=snap["applicability"],
                explicit_override_edges=[e for e in snap["edges"] if e["relation"] == "EXPLICIT_OVERRIDE"])
            if search["stage"] == "challenge":
                prior_ids = {n["id"] for n in pred["snapshots"][i-2]["nodes"] if n["kind"] == "claim"}
                assert set(search["target_claim_ids"]) <= prior_ids
                for target in search["target_claim_ids"]:
                    for hit in search["hits"]:
                        put(11, "counter_search_hits", case_id=case, claim_id=target, round=i,
                            query_id=f"{case}:{i}", chunk_id=hit["chunk_id"], rank=hit["rank"], is_new=hit["new"])
                put(11, "objections", case_id=case, round=i, target_claim_ids=search["target_claim_ids"],
                    counterquery=search["query"], retrieved_ids=[hit["chunk_id"] for hit in search["hits"]],
                    validated_conflicts=[e for e in snap["edges"] if e["relation"] == "OPPOSES_VALUE"])
                put(11, "challenger_checks", check_id="bounded_claim_targeted_search", case_id=case, round=i,
                    expected="targets exist; at most 4 hits", observed=f"{len(search['hits'])} hits",
                    status="PASS" if len(search["hits"]) <= 4 else "FAIL", reason="actual query trace")
        decision_round = 1
        for d in pred["decisions"]:
            put(17, "decisions", case_id=case, round=decision_round, action=d["action"],
                risk_tier="context-sensitive" if sensitive else "default",
                risk_score=d.get("risk_score","NA"), reason_codes=d["reason"],
                remaining_calls=3-decision_round, remaining_tokens="NA")
            if "features" in d:
                put(16, "risk_features", case_id=case, round=decision_round, **d["features"],
                    score=d["risk_score"], threshold=d["threshold"])
            if d["action"] == "RETRIEVE_MORE":
                decision_round += 1
        assert pred["status"] in ("ABSTAIN", "ANSWER") and len(pred["searches"]) <= 3
        assert (pred["status"] == "ANSWER") == bool(pred["citations"])
        put(16, "policy_checks", check_id="terminal_action_consistency", case_id=case, expected="ANSWER iff cited",
            observed=pred["status"], status="PASS", reason=pred["reason"])
        put(17, "budget_checks", check_id="bounded_index_queries", case_id=case, expected="<=3 index queries",
            observed=len(pred["searches"]), status="PASS", reason="countersearch and repair share the cap")
        put(15, "temporal_checks", check_id="required_unknown_guard", case_id=case, expected="no answer from unknown",
            observed=pred["status"], status="PASS" if not (pred["snapshots"][-1]["unknown"] and pred["status"] == "ANSWER")
            else "FAIL", reason=pred["reason"])
        put(17, "e2e_predictions", case_id=case, status=pred["status"], answer=pred["answer"],
            reason=pred["reason"], citations=pred["citations"], index_queries=len(pred["searches"]))
        put(17, "edge_trace", case_id=case, trace=[{"stage":s["stage"], "query":s["query"], "k":s["k"],
            "n_hits":len(s["hits"]), "n_claims":len(snap["candidate_claims"]), "n_edges":len(snap["edges"])}
            for s,snap in zip(pred["searches"],pred["snapshots"])], decisions=pred["decisions"])
    for (task, name), records in data.items():
        if name in ("objections", "advocate_outputs", "resolution_trace", "e2e_predictions", "edge_trace"):
            jsonl(tasks[task] / f"{name}.jsonl", records)
        else:
            csvout(tasks[task] / f"{name}.csv", records)
    jdump(tasks[13] / "graph_sample.json", next(p for p in preds if p["case_id"] == "p10-2")["snapshots"][-1])
    records = list(csv.DictReader((source / "aggregate.csv").open()))
    csvout(tasks[12] / "baseline_smoke.csv", records)
    jsonl(tasks[12] / "conversation_trace.jsonl", lines(source / "conversation_trace.jsonl"))
    details = {
        "bm25_first": "Single BM25 hit; first validated numeric clause; no eligibility decision",
        "rrf_first": "Single RRF hit; first validated numeric clause; no eligibility decision",
        "no_challenger": "No proactive countersearch; retains repair when unresolved",
        "flat": "Same evidence, numeric matcher, eligibility, overrides and policy; tabular override filtering",
        "no_temporal": "Temporal checks disabled; scope guards retained",
        "fixed_depth": "Always requests the repair pass when budget permits",
        "no_history": "No previous turns supplied",
        "proposed": "Proactive countersearch and guarded adaptive repair",
    }
    csvout(tasks[12] / "comparator_registry.csv", [dict(method=m, setting="fictional", description=d)
                                                    for m,d in details.items()])
    csvout(tasks[14] / "nli_metrics.csv", [dict(metric="macro_F1", value="NA", numerator="NA", denominator=0,
        status="BLOCKED", reason="no learned model or independently labeled sentence pairs")])
    csvout(tasks[14] / "confusion_matrix.csv", [dict(gold_label="NA", predicted_label="NA", n_pairs=0,
        status="BLOCKED", reason="no independently labeled NLI pairs")])
    jdump(tasks[16] / "calibration.json", {"calibrated": False, "kind": "uncalibrated deterministic score",
        "coefficients": [-3., 3., 3., 3., .25], "thresholds": {"default":.50, "context-sensitive":.40},
        "interpretation": "hard guards already determine acceptability in this fixture",
        "fit_data": None})


if __name__ == "__main__":
    main()
