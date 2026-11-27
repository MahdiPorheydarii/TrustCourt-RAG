"""Audit the numeric spans and controlling sources cited on the fictional override panel."""
import csv
import json

from experiments.run_fixture import ROOT, csvout, sha
from trustcourt.data import Chunk, Document, chunk_document

PANEL = ROOT / "evidence/override-panel"
AUDIT = ROOT / "evidence/citation_audit"
OUTCOMES = (
    "correct_value",
    "exact_value_in_retrieved_spans",
    "supported_answer",
    "warranted_abstention",
    "supported_decision",
)


def exact_citation(citation: dict, days: int, source: str, chunk: Chunk | None) -> bool:
    """All offsets refer to the original document and use a half-open interval."""
    if chunk is None or chunk.doc_id != citation["doc_id"] or chunk.chunk_id != citation["chunk_id"]:
        return False
    start, end = citation["raw_start"], citation["raw_end"]
    if type(start) is not int or type(end) is not int:
        return False
    if not 0 <= chunk.raw_start <= start < end <= chunk.raw_end <= len(source):
        return False
    number = source[start:end]
    local_slice = chunk.text[start - chunk.raw_start:end - chunk.raw_start]
    if not number.isdecimal() or local_slice != number:
        return False
    # A citation of the first two digits of 160 does not support a claim of 16.
    if (start > 0 and source[start - 1].isdecimal()) or (end < len(source) and source[end].isdecimal()):
        return False
    return int(number) == citation["days"] == days


def evaluate_prediction(prediction, label, record, authority):
    documents = {doc["doc_id"]: Document(**doc) for doc in record["documents"]}
    determinate = label["expected_status"] == "ANSWER"
    if bool(authority) != determinate or (authority and authority not in documents):
        raise ValueError("Authority and frozen answerability disagree")

    # Rebuild each case’s own index membership with the same default chunker
    # used by run_override_panel. Local A/B identifiers recur in other cases.
    retrieved = {(hit["doc_id"], hit["chunk_id"]) for search in prediction["searches"] for hit in search["hits"]}
    retrieved_chunks = {
        (chunk.doc_id, chunk.chunk_id): chunk
        for doc in documents.values()
        for chunk in chunk_document(doc)
        if (chunk.doc_id, chunk.chunk_id) in retrieved
    }
    answered = prediction["status"] == "ANSWER"
    citations = prediction["citations"]
    if not answered and citations:
        raise ValueError("A terminal non-answer retains citations")
    exact_spans = []
    for citation in citations:
        doc_id = citation["doc_id"]
        chunk = retrieved_chunks.get((doc_id, citation["chunk_id"]))
        source = documents[doc_id].raw_text if doc_id in documents else ""
        exact_spans.append(exact_citation(citation, prediction["days"], source, chunk))

    correct_value = answered and determinate and prediction["days"] == label["expected_days"]
    copied = answered and bool(exact_spans) and all(exact_spans)
    cited_ids = sorted({citation["doc_id"] for citation in citations})
    supported = correct_value and copied and cited_ids == [authority]
    warranted = prediction["status"] == "ABSTAIN" and label["expected_status"] == "ABSTAIN"
    return {
        "case_id": prediction["case_id"],
        "arm": prediction["arm"],
        "status": prediction["status"],
        "expected_status": label["expected_status"],
        "days": prediction["days"],
        "controlling_doc": authority,
        "cited_docs": " ".join(cited_ids),
        "correct_value": int(correct_value),
        "exact_value_in_retrieved_spans": int(copied),
        "supported_answer": int(supported),
        "warranted_abstention": int(warranted),
        "supported_decision": int(supported or warranted),
    }


def main():
    freeze = json.loads((PANEL / "freeze.json").read_text())
    for filename, expected in freeze["sha256"].items():
        if sha(PANEL / filename) != expected:
            raise ValueError("Changed override-panel inputs")
    inputs = {row["case_id"]: row for row in json.loads((PANEL / "inputs.json").read_text())}
    labels = {row["case_id"]: row for row in json.loads((PANEL / "labels.json").read_text())}
    with (AUDIT / "authority.csv").open() as fp:
        definition = list(csv.DictReader(fp))
    authority = {row["case_id"]: row["controlling_doc_id"] for row in definition}
    if len(definition) != len(authority) or set(labels) != set(authority) or set(inputs) != set(labels):
        raise ValueError("Incomplete or repeated authority mapping")

    rows = []
    with (PANEL / "results/predictions.jsonl").open() as predictions:
        for line in predictions:
            prediction = json.loads(line)
            key = prediction["case_id"]
            rows.append(evaluate_prediction(prediction, labels[key], inputs[key], authority[key]))
    arms = ("original", "guarded")
    pairs = {(row["case_id"], row["arm"]) for row in rows}
    if len(rows) != len(pairs) or pairs != {(key, arm) for key in labels for arm in arms}:
        raise ValueError("Incomplete or repeated prediction pair")

    summaries = []
    for arm in arms:
        group = [row for row in rows if row["arm"] == arm]
        totals = {outcome: sum(row[outcome] for row in group) for outcome in OUTCOMES}
        summaries.append({
            "arm": arm,
            "cases": len(group),
            "determinate": sum(row["expected_status"] == "ANSWER" for row in group),
            "answered": sum(row["status"] == "ANSWER" for row in group),
            **totals,
        })
    output = AUDIT / "results"
    output.mkdir(exist_ok=True)
    csvout(output / "per_prediction.csv", rows)
    csvout(output / "summary.csv", summaries)
    print(summaries)


if __name__ == "__main__":
    main()
