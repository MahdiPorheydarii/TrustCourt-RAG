"""Regression checks for the fixed-budget query-wording experiment."""
import pytest

from experiments import equal_budget, query_attribution as study
from trustcourt.data import Document, chunk_document
from trustcourt.pipeline import Frame
from trustcourt.retrieval import Index, terms


@pytest.fixture(scope="module")
def material():
    design = study.read_json(study.STUDY / "design.json")
    documents = study.read_json(study.FROZEN / "documents.json")
    items = study.read_json(study.FROZEN / "inputs.json")
    index = Index(chunk for row in documents for chunk in chunk_document(Document(**row)))
    return design, index, items


def test_factorial_cells_change_only_fixed_query_components(material):
    design, _, _ = material
    frame = Frame("سوسن", "مهمان", None, "این پرسش است")
    for arm in study.arms(design):
        schedule = study.search_plan(frame, arm, design)
        if not arm.occurrences:
            continue
        assert schedule[0] == (frame.contextual_query, 1)
        text, depth = schedule[1]
        assert depth == 4
        expected = ["طرح"] + [frame.topic] * arm.occurrences
        expected.extend(design["vocabulary"][arm.vocabulary].split())
        expected.extend(["گروه", frame.scope])
        assert terms(text) == expected


@pytest.mark.parametrize("targeted,name", [(False,"repeat"),(True,"topic2_exception")])
def test_endpoints_replay_published_two_search_schedules(material, targeted, name):
    design, index, items = material
    arm = next(arm for arm in study.arms(design) if arm.name == name)
    new = study.infer(index, items, arm, design)
    original = equal_budget.infer(index, items, targeted=targeted, repair=False)
    for p, q in zip(new, original, strict=True):
        assert (p["case_id"], p["status"], p["days"]) == (q["case_id"], q["status"], q["days"])
        actual = [(s["text"],s["k"],s["ranked_chunk_ids"]) for s in p["queries"]]
        previous = [(s["query"],s["k"],s["hits"]) for s in q["searches"]]
        assert actual == previous


def test_full_corpus_exposure_bypasses_search_and_receives_all_chunks(material):
    design, index, items = material
    class DirectEvidence:
        chunks = index.chunks
        def search(self, *args, **kwargs):
            pytest.fail("Full exposure must not invoke ranked retrieval")
    records = study.infer(DirectEvidence(), items[:2], study.Arm("full_corpus"), design)
    for row in records:
        assert not row["queries"]
        assert row["distinct_chunk_ids"] == [chunk.chunk_id for chunk in index.chunks]


def test_missing_predictions_cannot_be_scored():
    with pytest.raises(ValueError, match="Incomplete case set"):
        study.score({"repeat":[]}, [{"case_id":"absent"}])
