"""Repeat the frozen two-search comparison under balanced name and tie-key assignments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from experiments.equal_budget import infer
from experiments.run_fixture import EXPERIMENT, ROOT, csvout, jdump, sha
from trustcourt.data import Document, chunk_document
from trustcourt.pipeline import TOPIC
from trustcourt.retrieval import ARM_DEPTH, Hit, Index

STUDY = ROOT / "evidence/name_sensitivity"
PREFIX = "trustcourt-name-crossover-v1:"
ARMS = ("repeat_two", "target_two")


def rotation(values, shift):
    """Rotate a complete set of distinct identifiers in a fixed order."""
    if len(values) != len(set(values)) or not values:
        raise ValueError("A rotation requires unique, nonempty input")
    return {name:values[(i+shift) % len(values)] for i,name in enumerate(values)}


def name_order(items):
    first_turns = [item for item in items if item["turn_id"] == 1]
    names = [TOPIC.search(item["question"]).group(1) for item in first_turns]
    return sorted(names, key=lambda n:hashlib.sha256((PREFIX+n).encode()).hexdigest())


def rename(text, mapping):
    def substitution(match):
        before, after = match.span(1)
        return text[match.start():before] + mapping[match.group(1)] + text[after:match.end()]
    return TOPIC.sub(substitution, text)


def transform(documents, items, mapping):
    """Field-preserving changes to the explicitly named procedures."""
    inverse = {new:old for old,new in mapping.items()}
    if set(inverse) != set(mapping):
        raise ValueError("Names must form a bijection over the same vocabulary")
    chunks = []
    for record in documents:
        raw = rename(record["raw_text"], mapping)
        if rename(raw, inverse) != record["raw_text"]:
            raise ValueError("Procedure substitution failed to round-trip")
        document = Document(**{**record, "raw_text":raw})
        parts = chunk_document(document)
        if len(parts) != 1 or raw[parts[0].raw_start:parts[0].raw_end] != parts[0].text:
            raise ValueError("The fixture requires exactly one verified chunk per document")
        chunks.append(parts[0])
    questions = [{**item, "question":rename(item["question"],mapping)} for item in items]
    if any(rename(q["question"],inverse) != item["question"] for q,item in zip(questions,items,strict=True)):
        raise ValueError("Question substitution failed to round-trip")
    return chunks, questions


class DiagnosticIndex:
    """Use shadow keys for all tied ranks, then return original source chunk identities."""

    def __init__(self, chunks, keys):
        self.by_key = dict(zip(keys,chunks,strict=True))
        if len(self.by_key) != len(chunks):
            raise ValueError("Rank tie keys must be unique")
        self.index = Index(replace(c,chunk_id=key) for key,c in self.by_key.items())
        self.boundaries = []

    def search(self, text, k, method):
        # Asking for the next hit does not change the default 20-deep fusion pool.
        if method != "hybrid" or not 0 < k < ARM_DEPTH:
            raise ValueError("Boundary inspection requires the original shallow hybrid schedule")
        hits = self.index.search(text,k=k+1,method=method)
        self.boundaries.append(len(hits)>k and hits[k-1].score == hits[k].score)
        return [Hit(self.by_key[h.chunk.chunk_id],h.rank,h.score) for h in hits[:k]]


def measure(chunks, questions, keys, condition, shift):
    outputs = []
    for arm in ARMS:
        index = DiagnosticIndex(chunks, keys)
        predictions = infer(index, questions, targeted=arm=="target_two", repair=False)
        if len(index.boundaries) != 2*len(questions):
            raise ValueError("Unexpected number of searches")
        for i,p in enumerate(predictions):
            calls = p["searches"]
            if [s["k"] for s in calls] != [1,4]:
                raise ValueError("Unequal search budget")
            outputs.append({"condition":condition,"shift":shift,"case_id":p["case_id"],
                            "method":arm,"status":p["status"],"days":p["days"],
                            "distinct_hits":len({h for stage in calls for h in stage["hits"]}),
                            "first_boundary_tie":int(index.boundaries[2*i]),
                            "second_boundary_tie":int(index.boundaries[2*i+1])})
    return outputs


def check_identity(group, archived):
    if len(group) != len(archived):
        raise ValueError("Incomplete identity comparison")
    for r in group:
        old = archived[r["method"],r["case_id"]]
        if (r["status"] != old["status"] or r["days"] != (int(old["days"]) if old["days"] else None)
                or r["correct"] != int(old["correct"]) or r["distinct_hits"] != int(old["distinct_hits"])
                or int(old["searches"]) != 2 or int(old["search_slots"]) != 5):
            raise ValueError(f"Identity failed to reproduce {r['method']} {r['case_id']}")


def run(output):
    spec = json.loads((STUDY/"freeze.json").read_text())
    for filename,digest in spec["sha256"].items():
        if sha(ROOT/filename) != digest:
            raise ValueError(f"Changed protocol or implementation: {filename}")
    frozen = EXPERIMENT/"frozen"
    for filename,digest in json.loads((frozen/"freeze.json").read_text()).items():
        if sha(frozen/filename) != digest:
            raise ValueError(f"Changed frozen file: {filename}")

    documents = json.loads((frozen/"documents.json").read_text())
    items = json.loads((frozen/"inputs.json").read_text())
    names = name_order(items)
    base_chunks, _ = transform(documents,items,rotation(names,0))
    base_keys = [c.chunk_id for c in base_chunks]
    if (len(names),len(base_keys)) != (spec["rotations_names"],spec["rotations_tie_keys"]):
        raise ValueError("Unexpected fixture size")
    pooled = []
    for shift in range(len(names)):
        chunks, questions = transform(documents,items,rotation(names,shift))
        native_keys = [c.chunk_id for c in chunks]
        pooled.extend(measure(chunks,questions,native_keys,"names_native_keys",shift))
        pooled.extend(measure(chunks,questions,base_keys,"names_fixed_keys",shift))
    for shift in range(len(base_keys)):
        key_map = rotation(sorted(base_keys),shift)
        pooled.extend(measure(base_chunks,items,[key_map[k] for k in base_keys],"keys_only",shift))

    # The two schedules and every transformation have finished before this join.
    gold = {r["case_id"]:r for r in json.loads((frozen/"labels.json").read_text())}
    with (ROOT/"evidence/matched/per_case.csv").open(newline="") as f:
        prior = {(r["method"],r["case_id"]):r for r in csv.DictReader(f) if r["method"] in ARMS}
    groups = {}
    for r in pooled:
        label = gold[r["case_id"]]
        r["correct"] = int((r["status"],r["days"]) == (label["expected_status"],label["expected_days"]))
        identity = prior[r["method"],r["case_id"]]
        identity_days = int(identity["days"]) if identity["days"] else None
        r["changed_from_identity"] = int((r["status"],r["days"]) != (identity["status"],identity_days))
        groups.setdefault((r["condition"],r["shift"]),[]).append(r)
    counts = []
    for (condition,shift),rows in groups.items():
        if shift == 0:
            check_identity(rows,prior)
        metrics = {"condition":condition,"shift":shift,"n_turns":len(items)}
        by_arm = {arm:[r for r in rows if r["method"]==arm] for arm in ARMS}
        for arm, arm_rows in by_arm.items():
            pref = arm.removesuffix("_two") + "_"
            metrics.update({pref+"correct":sum(r["correct"] for r in arm_rows),
                            pref+"answered":sum(r["status"]=="ANSWER" for r in arm_rows),
                            pref+"wrong_answers":sum(r["status"]=="ANSWER" and not r["correct"] for r in arm_rows),
                            pref+"errors":sum(r["status"]=="ERROR" for r in arm_rows),
                            pref+"changes":sum(r["changed_from_identity"] for r in arm_rows),
                            pref+"first_boundary_ties":sum(r["first_boundary_tie"] for r in arm_rows),
                            pref+"second_boundary_ties":sum(r["second_boundary_tie"] for r in arm_rows),
                            pref+"index_queries":2*len(arm_rows),pref+"requested_hits":5*len(arm_rows)})
        metrics["target_minus_repeat_correct"] = metrics["target_correct"]-metrics["repeat_correct"]
        counts.append(metrics)

    output.mkdir(parents=True,exist_ok=True)
    csvout(output/"per_case.csv",pooled)
    csvout(output/"per_assignment.csv",counts)
    summary = {"scope":"finite, balanced sensitivity check on constructed turns",
               "input_freeze_sha256":sha(STUDY/"freeze.json"),"runner_sha256":sha(Path(__file__)),
               "original_name_order":names,"identity_matches_archived_case_methods_per_condition":len(prior),
               "conditions":{}}
    for cond in ("names_native_keys","names_fixed_keys","keys_only"):
        data=[r for r in counts if r["condition"]==cond]
        deltas=[r["target_minus_repeat_correct"] for r in data]
        columns = [arm+"_"+field for arm in ("repeat","target") for field in
                   ("correct","answered","wrong_answers","errors","changes","first_boundary_ties","second_boundary_ties")]
        summary["conditions"][cond] = {
            "assignments":len(data),"delta_histogram":dict(sorted(Counter(deltas).items())),
            "delta_range":[min(deltas),max(deltas)],
            "ranges":{key:[min(r[key] for r in data),max(r[key] for r in data)] for key in columns}}
    jdump(output/"summary.json",summary)
    crosscheck(output, documents, items, names)
    print(json.dumps(summary["conditions"],ensure_ascii=False))


CROSS_ARMS = ("topic1_none", "topic2_none", "topic2_exception")


def citation_sets(prediction, transformed, originals):
    current, reference = [], []
    for c in prediction["citations"]:
        doc = c["doc_id"]
        raw, old = transformed[doc], originals[doc]
        lo, hi = c["raw_start"], c["raw_end"]
        if TOPIC.search(raw).end() > lo:
            raise ValueError("Expected a citation after the topic label")
        change = len(raw)-len(old)
        if int(raw[lo:hi]) != c["days"] or old[lo-change:hi-change] != raw[lo:hi]:
            raise ValueError("Numeric source citation changed under inverse name substitution")
        current.append(f"{doc}:{lo}-{hi}")
        reference.append(f"{doc}:{lo-change}-{hi-change}")
    return sorted(set(current)), sorted(set(reference))


def crosscheck(output, documents, items, names):
    from experiments import query_attribution as attribution
    freeze = json.loads((STUDY/"crosscheck_freeze.json").read_text())
    for filename,digest in freeze["sha256"].items():
        if sha(ROOT/filename) != digest:
            raise ValueError(f"Changed query cross-check input {filename}")
    for stem in ("per_case","per_assignment"):
        if sha(output/(stem+".csv")) != freeze["previous_"+stem+"_sha256"]:
            raise ValueError("Earlier sensitivity analysis no longer reproduces")
    design = attribution.read_json(attribution.STUDY/"design.json")
    attribution.validate_files(attribution.STUDY,attribution.read_json(attribution.STUDY/"freeze.json")["sha256"])
    variants = [arm for arm in attribution.arms(design) if arm.name in CROSS_ARMS]
    if {a.name for a in variants} != set(CROSS_ARMS):
        raise ValueError("Missing frozen attribution arm")
    original_text = {d["doc_id"]:d["raw_text"] for d in documents}
    results = {}
    for shift in range(len(names)):
        chunks, questions = transform(documents,items,rotation(names,shift))
        corpus = {c.doc_id:c.text for c in chunks}
        index = Index(chunks)
        for arm in variants:
            for p in attribution.infer(index,questions,arm,design):
                current, reference = citation_sets(p,corpus,original_text)
                results[shift,arm.name,p["case_id"]] = {
                    "status":p["status"],"days":p["days"],"citations":current,"aligned":reference,
                    "ranking":p["queries"][1]["ranked_doc_ids"],
                }
    gold = {g["case_id"]:(g["expected_status"],g["expected_days"])
            for g in attribution.read_json(EXPERIMENT/"frozen/labels.json")}
    rows, aggregates = [], []
    for shift in range(len(names)):
        for arm in CROSS_ARMS:
            group = []
            for case in gold:
                p = results[shift,arm,case]
                target = results[shift,"topic2_exception",case]
                identity = results[0,arm,case]
                outcome = (p["status"],p["days"])
                correct = int(outcome==gold[case])
                group.append(dict(shift=shift,arm=arm,case_id=case,status=p["status"],days=p["days"],
                    correct=correct,wrong_answer=int(p["status"]=="ANSWER" and not correct),
                    decision_diff_target=int(outcome!=(target["status"],target["days"])),
                    citation_set_diff_target=int(p["aligned"]!=target["aligned"]),
                    ranking_diff_target=int(p["ranking"]!=target["ranking"]),
                    aligned_citation_diff_identity=int(p["aligned"]!=identity["aligned"]),
                    moved_offsets_only_vs_identity=int(p["citations"]!=identity["citations"] and
                                                       p["aligned"]==identity["aligned"]),
                    citations=" ".join(p["citations"]),aligned_citations=" ".join(p["aligned"]),
                    second_search_doc_ids=" ".join(p["ranking"])))
            rows.extend(group)
            summary = {"shift":shift,"arm":arm,"turns":len(group),
                       "answered":sum(r["status"]=="ANSWER" for r in group)}
            for field in ("correct","wrong_answer","decision_diff_target","citation_set_diff_target",
                          "ranking_diff_target","aligned_citation_diff_identity","moved_offsets_only_vs_identity"):
                summary[field] = sum(r[field] for r in group)
            aggregates.append(summary)
    csvout(output/"query_crosscheck_per_case.csv",rows)
    csvout(output/"query_crosscheck_per_assignment.csv",aggregates)
    summaries = {}
    for arm in CROSS_ARMS:
        group = [r for r in aggregates if r["arm"]==arm]
        fields = [k for k in group[0] if k not in ("shift","arm","turns")]
        summaries[arm] = {k:{"range":[min(r[k] for r in group),max(r[k] for r in group)],
                             "total_over_assignments":sum(r[k] for r in group)} for k in fields}
    jdump(output/"query_crosscheck.json",{"scope":"post hoc native-name crossover on the same 48 turns",
          "freeze_sha256":sha(STUDY/"crosscheck_freeze.json"),"attribution_runner_sha256":sha(Path(attribution.__file__)),
          "arms":summaries,"name_assignments":len(names),"case_arms_per_assignment":len(variants)*len(gold)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=STUDY/"results")
    run(p.parse_args().output)
