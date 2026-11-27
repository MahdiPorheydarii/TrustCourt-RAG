"""Score the selected conversations after inference against the published fictional rules."""
import argparse
import json
from pathlib import Path

import score_p19

# Both p10 guest provisions apply and neither supersedes the other.
AUTHORITIES = {
    "p19-1": "p19-a", "p19-2": "p19-b",
    "p04-1": "p04-a", "p04-2": "p04-b",
    "p10-1": "p10-a", "p10-2": None,
}


def read_answer(prediction, chunks):
    claims = prediction["claims"]
    if not claims or prediction["answer"] != " ".join(c["text"] for c in claims):
        raise ValueError("Inconsistent answer and claims")
    cited = {reference for claim in claims for reference in claim["citations"]}
    retrieved = set(prediction["trace"]["initial"])
    for search in prediction["trace"]["countersearch"]:
        retrieved.update(set(search["hits"]) - set(search["withheld"]))
    if not cited or not cited <= retrieved or not cited <= chunks.keys():
        raise ValueError("Unretrieved or absent citation")
    return score_p19.explicit_days(claims), {chunks[reference] for reference in cited}


def score(path):
    _, chunks = score_p19.reference()
    labels = {r["case_id"]: r for r in json.loads((score_p19.FROZEN / "labels.json").read_text())}
    predictions = {}
    for line in path.read_text().splitlines():
        prediction = json.loads(line)
        case, method = pair = prediction["case_id"], prediction["method"]
        if pair in predictions or case not in AUTHORITIES or method not in score_p19.METHODS:
            raise ValueError(f"Unexpected row {pair}")
        predictions[pair] = prediction

    rows = []
    for case, authority in AUTHORITIES.items():
        target = labels[case]
        for method in score_p19.METHODS:
            prediction = predictions.get((case, method))
            status = prediction["status"] if prediction else "MISSING"
            if status not in {"ANSWER", "ABSTAIN", "ERROR", "MISSING"}:
                raise ValueError(f"Unexpected decision {status}")
            value, sources = read_answer(prediction, chunks) if status == "ANSWER" else (None, set())
            warranted = status == "ABSTAIN" and target["expected_status"] == "ABSTAIN"
            right_number = (status == "ANSWER" and target["expected_status"] == "ANSWER"
                            and value is not None and value == target["expected_days"])
            supported = right_number and sources == {authority}
            rows.append({
                "case_id": case, "method": method, "status": status,
                "reason": prediction["reason"] if prediction else None,
                "expected_status": target["expected_status"], "expected_days": target["expected_days"],
                "controlling_source": authority, "answer_days": value, "cited_sources": sorted(sources),
                "value_correct": right_number, "supported_answer": supported, "warranted_abstention": warranted,
                "decision_correct": warranted or right_number, "supported_decision": warranted or supported,
                "requires_text_review": status == "ANSWER" and (value is None or len(sources) > 1),
            })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    print(json.dumps(score(parser.parse_args().predictions), ensure_ascii=False, indent=2))
