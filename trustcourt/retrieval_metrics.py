"""Evaluate pooled, externally reviewed chunk relevance judgments on a frozen split."""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .data import file_rows, rows_csv
from .retrieval import Index


def scores(relevance: dict[str, int], ranking: list[str], k: int) -> dict[str, float]:
    if k < 1 or not any(v > 0 for v in relevance.values()):
        raise ValueError("positive k and at least one judged relevant unit required")
    if len(set(ranking)) != len(ranking) or any(type(v) is not int or v < 0 for v in relevance.values()):
        raise ValueError("invalid relevance grades or duplicate ranked ID")
    grades = [relevance.get(x, 0) for x in ranking[:k]]
    ranks = [i for i, v in enumerate(grades, 1) if v > 0]

    def dcg(values):
        return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(values))

    return {"recall": len(ranks)/sum(v > 0 for v in relevance.values()),
            "mrr": 1/ranks[0] if ranks else 0.,
            "ndcg": dcg(grades)/dcg(sorted(relevance.values(), reverse=True)[:k])}


def evaluate(index: Index, runtime_rows, qrels, split: str, method: str, k: int):
    """Single-turn retrieval of provided user text. Unjudged hits count as nonrelevant."""
    runtime = {}
    for row in runtime_rows:
        if set(row) - {"case_id","conversation_id","turn_id","question","split"}:
            raise ValueError("runtime rows must contain only inference fields and split")
        if row["case_id"] in runtime:
            raise ValueError("duplicate runtime case ID")
        runtime[row["case_id"]] = row
    chunks = {c.chunk_id: c.doc_id for c in index.chunks}
    rel = defaultdict(dict)
    for row in qrels:
        case, chunk = row["case_id"], row["chunk_id"]
        if row["label_status"] not in {"reviewed", "adjudicated"} or not row["reviewer_id"].strip():
            raise ValueError("independent reviewer provenance required")
        if case not in runtime or chunk not in chunks or chunks[chunk] != row["doc_id"] or chunk in rel[case]:
            raise ValueError("unknown, inconsistent or duplicate relevance ID")
        grade = int(row["relevance"])
        if grade < 0:
            raise ValueError("negative relevance grade")
        rel[case][chunk] = grade
    eligible = [row for row in runtime.values() if row["split"] == split]
    by_conversation = defaultdict(list)
    for row in eligible:
        labels = rel[row["case_id"]]
        if any(v > 0 for v in labels.values()):
            hits = index.search(row["question"], k, method)
            by_conversation[row["conversation_id"]].append(scores(labels, [h.chunk.chunk_id for h in hits], k))
    pools = list(by_conversation.values())
    rows = [s for values in pools for s in values]
    for metric in ("recall","mrr","ndcg"):
        bounds = ["NA", "NA"]
        if len(pools) >= 2:
            rng = random.Random(42)
            draws = sorted(statistics.fmean(x[metric] for group in rng.choices(pools, k=len(pools)) for x in group)
                           for _ in range(2000))
            bounds = [draws[49],draws[1949]]
        yield {"split":split,"method":method,"k":k,"metric":metric,
               "value":statistics.fmean(x[metric] for x in rows) if rows else "NA",
               "n_labeled":len(rows),"n_total":len(eligible),"ci_low":bounds[0],"ci_high":bounds[1],
               "n_conversations_with_positive_qrels":len(pools),
               "judgment_rule":"unjudged=0; only cases with >=1 reviewed positive unit; current turn query only"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--qrels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--method", default="hybrid")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--dense-model", type=Path)
    a = p.parse_args()
    with a.qrels.open(encoding="utf-8",newline="") as handle:
        result = list(evaluate(Index.load(a.index,a.dense_model), file_rows(a.runtime), csv.DictReader(handle),
                               a.split, a.method, a.k))
    rows_csv(a.out,result[0],result)


if __name__ == "__main__":
    main()
