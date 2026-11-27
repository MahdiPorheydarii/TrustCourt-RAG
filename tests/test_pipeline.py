import dataclasses

import pytest

from trustcourt.data import Document, chunk_document
from trustcourt.pipeline import Claim, Engine, Exchange, Query, applicability, extract_claims, judge, route
from trustcourt.retrieval import Hit, Index


BASE = {"scope": "*", "temporal": False, "provenance": "fixture"}


def chunk(doc_id="d", clause="مهلت ثبت درخواست ۱۵ روز است.", **meta):
    doc = Document(doc_id, f"طرح «نمدار». {clause}", {**BASE, **meta})
    return chunk_document(doc)[0]


def question(text="در طرح «نمدار» مهلت ثبت درخواست چند روز است؟", **fields):
    return Query("q", "c", 2, text, **fields)


def test_exact_citations_and_normalized_numbers():
    c = chunk(clause="فرصت تسلیم تقاضا ١٥ روز تعیین می‌شود.")
    pred = Engine(Index([c])).run(question())
    assert pred.status == "ANSWER" and pred.days == 15
    cit, = pred.citations
    assert c.text[cit["raw_start"]:cit["raw_end"]] == "١٥"
    assert cit["chunk_id"] == c.chunk_id


@pytest.mark.parametrize("clause", ["مهلت ثبت درخواست ۱۵ روز نیست.", "زمان بررسی پرونده ۱۵ روز است.",
                                   "مهلت ثبت درخواست ۱۵ روز است اگر شرایط کامل باشد."])
def test_refuses_negative_other_predicate_and_condition(clause):
    assert Engine(Index([chunk(clause=clause)])).run(question()).status == "ABSTAIN"


def test_citation_id_and_numeric_verifier_reject_forgery():
    c = chunk()
    for proposer in (lambda frame, hit: [Claim(15, "invented", 0, 2)],
                     lambda frame, hit: [dataclasses.replace(extract_claims(frame, hit)[0], days=99)]):
        p = Engine(Index([c]), proposer=proposer).run(question())
        assert not p.citations and p.status == "ABSTAIN"
        assert p.snapshots[-1]["rejected_proposals"] == 1


def test_wrong_subject_and_empty_evidence():
    assert Engine(Index([chunk()])).run(question("مهلت در طرح «زنبق» چند روز است؟")).status == "ABSTAIN"
    assert Engine(Index([])).run(question()).status == "ABSTAIN"


def test_runtime_accepts_only_observed_history():
    prior = [Exchange("other", 1, "طرح «زنبق»", None), Exchange("c", 2, "طرح «زنبق»", None)]
    followup = question("برای گروه «مهمان» چطور؟")
    assert Engine(Index([chunk()])).run(followup, history=prior).reason == "MISSING_TOPIC"
    prior.append(Exchange("c", 1, "موضوع چه بود؟", "مهلت طرح «نمدار» ۱۵ روز است."))
    assert Engine(Index([chunk()])).run(followup, history=prior).days == 15
    assert Engine(Index([chunk()])).run(followup, method="no_history", history=prior).reason == "MISSING_TOPIC"
    with pytest.raises(TypeError):
        Query("q", "c", 1, "", ground_truth="secret")


def test_independent_countersearch_discovers_conflict_and_deduplicates():
    c1 = chunk("a")
    c2 = chunk("b", "مهلت ثبت درخواست ۱۲ روز است.")
    class PlannedIndex:
        def search(self, text, k, method):
            return [Hit(c1, 1, 1.0)] if k == 1 else [Hit(c2, 1, 1.0), Hit(c1, 2, .6)]
    p = Engine(PlannedIndex()).run(question())
    assert p.reason == "CONFLICT" and p.status == "ABSTAIN"
    assert len(p.searches) == 3
    initial, challenge, repair = p.searches
    assert initial["hits"][0]["doc_id"] == "a"
    assert challenge["target_claim_ids"] == ["c:15"] and challenge["hits"][0]["new"]
    assert challenge["query"] != initial["query"]
    assert not any(hit["new"] for hit in repair["hits"])
    nodes = {node["id"] for node in p.snapshots[-1]["nodes"]}
    assert len(nodes) == 4
    assert all(e["source"] in nodes and e["target"] in nodes for e in p.snapshots[-1]["edges"])
    assert any(e["relation"] == "OPPOSES_VALUE" for e in p.snapshots[-1]["edges"])


def test_budget_requires_search_before_verified_answer():
    p = Engine(Index([chunk()]), max_searches=1).run(question())
    assert p.status == "ABSTAIN" and p.reason == "BUDGET_BEFORE_CHALLENGE"
    assert len(p.searches) == 1


@pytest.mark.parametrize(("date", "expected"), [
    ("۱۴۰۱/۱۲/۲۸", "OUT_OF_TIME"), ("۱۴۰۱/۱۲/۲۹", "APPLIES"),
    ("۱۴۰۲/۱/۱", "APPLIES"), ("۱۴۰۲/۱/۲", "OUT_OF_TIME")])
def test_jalali_closed_boundaries(date, expected):
    c = chunk(temporal=True, effective_from="1401/12/29", effective_to="1402/01/01")
    assert applicability(c, route(question(as_of_date=date), ()), True) == expected


@pytest.mark.parametrize(("meta", "reason"), [
    ({"effective_from": "1400/01/01", "end_kind": "unknown"}, "UNKNOWN_DATE"),
    ({"effective_from": "1400/01/01", "end_kind": "open"}, "APPLIES"),
    ({"effective_from": "1400", "end_kind": "open"}, "UNKNOWN_DATE"),
    ({"effective_from": "1400/01/01", "end_kind": "open", "scope": "مهمان"}, "OUT_OF_SCOPE"),
    ({"effective_from": "1400/01/01", "end_kind": "open", "provenance": None}, "UNKNOWN_SCOPE")])
def test_applicability_has_explicit_unknowns(meta, reason):
    result = applicability(chunk(temporal=True, **meta), route(question(as_of_date="1402/01/01"), ()), True)
    assert result == reason


def test_recency_and_specificity_alone_cannot_resolve():
    common = chunk("base", temporal=True, effective_from="1400/01/01", end_kind="open")
    newer_fields = dict(temporal=True, effective_from="1401/01/01", end_kind="open", scope="مهمان")
    text = "مهلت ثبت درخواست ۹ روز است."
    ask = question(as_of_date="1402/01/01", scope="مهمان")
    assert Engine(Index([common, chunk("next", text, **newer_fields)])).run(ask).reason == "CONFLICT"
    with_link = chunk("next", text, **newer_fields, supersedes=["base"])
    assert Engine(Index([common, with_link])).run(ask).days == 9


def test_missing_dates_and_mutual_overrides_fail_closed():
    assert Engine(Index([chunk(temporal=True)])).run(question()).reason == "UNKNOWN_APPLICABILITY"
    p = Engine(Index([chunk("a", supersedes=["b"]), chunk("b", supersedes=["a"])])).run(question())
    assert p.reason == "CONFLICT"


def test_risk_features_monotone_and_errors_separate():
    frame = route(question(), ())
    c = extract_claims(frame, chunk())
    clean = {"unknown": False, "override_cycle": False}
    score = judge(c, clean, frame)[1]["risk_score"]
    for w, snap in [([], clean), (c, {**clean, "unknown": True}), (c, {**clean, "override_cycle": True})]:
        reason, check = judge(w, snap, frame)
        assert reason != "VERIFIED" and check["risk_score"] > score
    class FailedIndex:
        def search(self, *args, **kw):
            raise OSError("isolated failure")
    p = Engine(FailedIndex()).run(question())
    assert (p.status, p.reason, p.answer) == ("ERROR", "OSError", None)
    assert len(p.searches) == 1


def test_malformed_output_and_invalid_date_are_errors():
    p = Engine(Index([chunk()]), proposer=lambda *_: [7]).run(question())
    assert p.status == "ERROR" and not p.citations
    assert Engine(Index([chunk()])).run(question(as_of_date="1402/13/01")).status == "ERROR"
