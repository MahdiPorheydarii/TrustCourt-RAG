import importlib
import json
from pathlib import Path


def test_request_aliases_round_trip_both_draft_and_verifier_citations(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / 'pilots/gapgpt-qwen'
    monkeypatch.syspath_prepend(str(folder))
    comparison = importlib.import_module('comparison')
    key_a, key_b = 'f' * 64, 'a' * 64
    item = {'question':'q', 'evidence':{key_a:'S2 literal',key_b:'S1 quoted'},
            'draft':[{'text':'S1 appears in prose','citations':[key_b]}]}
    messages = [{'role':'system','content':'verify'}, {'role':'user','content':json.dumps(item)}]
    wire, reverse = comparison.wire_messages(messages)
    request = json.loads(wire[-1]['content'])
    assert request['evidence'] == {'S1':'S2 literal','S2':'S1 quoted'}
    assert request['draft'][0] == {'text':'S1 appears in prose','citations':['S2']}
    assert json.loads(messages[-1]['content']) == item
    response = {'claims':[{'text':'S1','citations':['S2','unknown']}],
                'reviews':[{'citation':'S1','quote':'S2 literal'}]}
    restored = json.loads(comparison.restore_references(json.dumps(response), reverse))
    assert restored['claims'] == [{'text':'S1','citations':[key_b,'unknown']}]
    assert restored['reviews'] == [{'citation':key_a,'quote':'S2 literal'}]


def test_hosted_scoring_distinguishes_numeric_source_and_conflict_endpoints(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "pilots/gapgpt-qwen"
    monkeypatch.syspath_prepend(str(folder))
    scorer = importlib.import_module("score_comparison")
    rows = scorer.score(folder / "comparison/predictions.jsonl")
    assert len(rows) == 12
    for row in rows:
        if row["case_id"] == "p19-1":
            assert row["decision_correct"] and row["controlling_source"] in row["cited_sources"]
            assert not row["supported_answer"]
        if row["case_id"] == "p10-2":
            assert row["status"] == "ANSWER" and row["expected_status"] == "ABSTAIN"
            assert row["cited_sources"] == ["p10-b", "p10-c"]
            assert row["answer_days"] is None and not row["decision_correct"]
