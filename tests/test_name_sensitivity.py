import csv
import json

import pytest

from experiments.name_sensitivity import ARMS, DiagnosticIndex, EXPERIMENT, ROOT, measure, name_order, rename, rotation, transform
from trustcourt.data import Document, chunk_document
from trustcourt.retrieval import Index


def test_rotations_balance_names_without_rewriting_scope():
    labels = ["بلوط", "بید", "سوسن"]
    for origin in labels:
        assert {rotation(labels, i)[origin] for i in range(3)} == set(labels)
    phrase = "طرح «بلوط» و گروه «بلوط» و طرح «بید»"
    new = rename(phrase,rotation(labels,1))
    assert new == "طرح «بید» و گروه «بلوط» و طرح «سوسن»"
    assert rename(new,rotation(labels,2)) == phrase


def test_inverse_substitution_preserves_metadata_and_offsets():
    d = {"doc_id":"unchanged-id", "raw_text":"طرح «کاج». مهلت ثبت درخواست ۹ روز است.",
         "metadata":{"supersedes":["other"], "scope":"کاج"}}
    q = {"turn_id":1, "case_id":"q", "conversation_id":"c", "question":"در طرح «کاج» چه؟"}
    chunks, questions = transform([d],[q],{"کاج":"شمشاد","شمشاد":"کاج"})
    assert chunks[0].metadata == d["metadata"]
    assert chunks[0].doc_id == d["doc_id"]
    assert chunks[0].text == d["raw_text"].replace("کاج","شمشاد")
    assert chunks[0].raw_end == len(chunks[0].text)
    assert q["question"] != questions[0]["question"]
    with pytest.raises(ValueError,match="bijection"):
        transform([d],[q],{"کاج":"شمشاد"})


def test_shadow_keys_control_ties_and_return_current_source_ids():
    chunks = [chunk_document(Document(f"d{i}", "متن مشابه"))[0] for i in range(3)]
    # Both underlying retrieval arms score these identical strings equally.
    shadow = DiagnosticIndex(chunks,["b","c","a"])
    result = shadow.search("متن",1,"hybrid")
    assert result[0].chunk == chunks[2]
    assert result[0].chunk.chunk_id == chunks[2].chunk_id
    assert len(shadow.boundaries)==1
    native = DiagnosticIndex(chunks,[c.chunk_id for c in chunks])
    assert native.search("متن",1,"hybrid") == Index(chunks).search("متن",1,"hybrid")


def test_zero_shift_matches_published_two_pass_outcomes():
    base = EXPERIMENT/"frozen"
    docs=json.loads((base/"documents.json").read_text())
    items=json.loads((base/"inputs.json").read_text())
    names=name_order(items)
    chunks,questions=transform(docs,items,rotation(names,0))
    preds=measure(chunks,questions,[c.chunk_id for c in chunks],"identity",0)
    with (ROOT/"evidence/matched/per_case.csv").open() as fp:
        expected={(r["method"],r["case_id"]):r for r in csv.DictReader(fp) if r["method"] in ARMS}
    assert len(preds)==len(expected)==96
    for p in preds:
        r=expected[p["method"],p["case_id"]]
        assert (p["status"],p["days"],p["distinct_hits"]) == (
            r["status"],int(r["days"]) if r["days"] else None,int(r["distinct_hits"]))


def test_crosscheck_aligns_unicode_offsets_separately_from_numeric_outcomes():
    from experiments.name_sensitivity import citation_sets
    original={"a":"طرح «کاج». مهلت ثبت درخواست ۱۴ روز است."}
    variant={"a":original["a"].replace("کاج","شمشاد")}
    start=variant["a"].index("۱۴")
    citation={"doc_id":"a","days":14,"raw_start":start,"raw_end":start+2}
    raw,aligned=citation_sets({"citations":[citation]},variant,original)
    fixed=original["a"].index("۱۴")
    assert raw == [f"a:{start}-{start+2}"]
    assert aligned == [f"a:{fixed}-{fixed+2}"]
    with pytest.raises(ValueError,match="Numeric source"):
        citation_sets({"citations":[{**citation,"days":15}]},variant,original)
