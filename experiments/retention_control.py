"""Retrospective equal-coverage controls on the released 16-case override panel."""
import csv
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"


def read(relative):
    with (EVIDENCE / relative).open(newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(subsets, original):
    count = supported = wrong = 0
    for retained in subsets:
        count += 1
        supported += sum(int(original[key]["supported_answer"]) for key in retained)
        wrong += sum(1 - int(original[key]["correct_value"]) for key in retained)
    return {"subsets": count, "mean_supported": str(Fraction(supported, count)),
            "mean_wrong": str(Fraction(wrong, count))}


def main():
    audit = read("citation_audit/results/per_prediction.csv")
    arms = {arm: {r["case_id"]: r for r in audit if r["arm"] == arm}
            for arm in ("original", "guarded")}
    before, after = arms["original"], arms["guarded"]
    linked = read("override-panel/results/transitions.csv")
    if set(before) != set(after) or set(before) != {r["case_id"] for r in linked}:
        raise ValueError("Case identities differ between the panel and citation audit")
    pairs = {}
    for r in linked:
        pairs.setdefault(r["pair"], []).append(r["case_id"])
    original = sorted(k for k in before if before[k]["status"] == "ANSWER")
    retained = sorted(k for k in after if after[k]["status"] == "ANSWER")
    if any(k not in original or any(before[k][field] != after[k][field]
           for field in ("days", "cited_docs", "correct_value", "supported_answer")) for k in retained):
        raise ValueError("Guard changed a retained answer")
    blocks = [list(combinations([k for k in group if k in original], sum(k in retained for k in group)))
              for group in pairs.values()]
    blocked = (tuple(k for group in groups for k in group) for groups in product(*blocks))
    result = {
        "scope": "Post hoc uniform selection from the original answers with the published guard's coverage",
        "cases": len(before), "pairs": len(pairs), "original_answers": len(original),
        "retained": len(retained),
        "guarded": summarize([retained], before),
        "uniform": summarize(combinations(original, len(retained)), before),
        "uniform_within_pairs": summarize(blocked, before),
    }
    dest = EVIDENCE / "retention_control"
    dest.mkdir(exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
