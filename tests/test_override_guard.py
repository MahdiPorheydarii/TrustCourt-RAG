import pytest

from trustcourt.data import Document, chunk_document
from trustcourt.override_guard import GuardedEngine, METHOD, REASON
from trustcourt.pipeline import Engine, Query
from trustcourt.retrieval import Index


def run(replacement, *, topic="بامبو", name="b", **meta):
    def make(key, topic, clause, extra):
        return chunk_document(Document(key, f"طرح «{topic}». {clause}",
            {"provenance":"authored-test", "scope":"*", "temporal":False, **extra}))[0]
    general = make("a", "بامبو", "مهلت ثبت درخواست ۱۴ روز است.", {})
    revision = make(name, topic, replacement, meta)
    idx = Index([general, revision])
    query = Query("q","c",1,"در طرح «بامبو» مهلت ثبت درخواست در ۱۴۰۱/۰۳/۰۵ برای گروه «مهمان» چند روز است؟")
    baseline, guarded = Engine(idx).run(query), GuardedEngine(idx).run(query)
    assert guarded.method == METHOD
    assert guarded.searches == baseline.searches
    return baseline, guarded


@pytest.mark.parametrize(("meta","expected"), [
    ({"scope":"مهمان"}, "APPLIES"),
    ({"scope":None}, "UNKNOWN_SCOPE"),
    ({"temporal":True,"effective_from":"1400/01/01","end_kind":"unknown"}, "UNKNOWN_DATE"),
])
def test_guard_logs_material_unreadable_override(meta, expected):
    original, result = run("تبصره؛ برای درخواست هشت روز فرصت دارید.", supersedes=["a"], **meta)
    assert original.days == 14
    assert (result.status, result.reason, result.days, result.citations) == ("ABSTAIN", REASON, None, [])
    item, = result.decisions[-1]["overrides"]
    assert item["doc_id"] == "b" and item["targets"] == ["a"] and item["applicability"] == expected


@pytest.mark.parametrize("meta", [
    {"scope":"دیگر", "supersedes":["a"]},
    {"temporal":True,"effective_from":"1402/01/01","end_kind":"open","supersedes":["a"]},
    {"temporal":True,"effective_from":"1398/01/01","effective_to":"1400/01/01","supersedes":["a"]},
    {"supersedes":["A"]}, {"supersedes":["a-version"]}, {"supersedes":[]},
])
def test_specific_target_and_applicability_preserve_answers(meta):
    old, new = run("تبصره؛ برای درخواست هشت روز فرصت دارید.", **meta)
    assert old.days == new.days == 14 and old.citations == new.citations


def test_no_cross_topic_propagation_or_new_date_inference():
    old, new = run("اصلاحیه؛ برای درخواست هشت روز فرصت دارید.", topic="سپیدار", supersedes=["a"])
    assert old.days == new.days == 14
    old, new = run("اصلاحیه؛ برای درخواست هشت روز فرصت دارید.", temporal=True,
                   effective_from="1401/01/01", end_kind="open")
    assert old.days == new.days == 14


def test_readable_override_still_answers_using_its_source():
    old, new = run("مهلت ثبت درخواست ۸ روز است.", scope="مهمان", supersedes=["a"])
    assert old.days == new.days == 8
    assert new.citations == old.citations and {c["doc_id"] for c in new.citations} == {"b"}
