import pytest

from experiments.citation_audit import evaluate_prediction
from trustcourt.data import Document, chunk_document


def prediction(cited, chunk_id, start, end, retrieved_id):
    return {
        "arm": "original", "case_id": "example", "status": "ANSWER", "days": 16,
        "citations": [{"doc_id": cited, "chunk_id": chunk_id, "days": 16,
                       "raw_start": start, "raw_end": end}],
        "searches": [{"hits": [{"doc_id": cited, "chunk_id": retrieved_id}]}],
    }


@pytest.mark.parametrize(("cited", "end", "retrieved", "supported", "literal"), [
    ("B", 2, True, 1, 1), ("A", 2, True, 0, 1), ("B", 1, True, 0, 0), ("B", 2, False, 0, 0),
])
def test_same_number_requires_a_retrieved_span_in_the_controlling_source(cited, end, retrieved, supported, literal):
    record = {"documents": [{"doc_id": "A", "raw_text": "۱۶"}, {"doc_id": "B", "raw_text": "۱۶"}]}
    first = chunk_document(Document(cited, "۱۶"))[0]
    pred = prediction(cited, first.chunk_id, 0, end, first.chunk_id if retrieved else "unknown")
    row = evaluate_prediction(pred, {"expected_status": "ANSWER", "expected_days": 16}, record, "B")
    assert row["correct_value"] == 1
    assert row["supported_answer"] == supported
    assert row["exact_value_in_retrieved_spans"] == literal


def test_matching_number_in_another_chunk_of_retrieved_document_is_insufficient():
    source = "ماده ۱\nمهلت ۱۶ روز است.\nماده ۲\nمهلت ۱۶ روز است."
    first, second = chunk_document(Document("A", source))
    offset = source.rindex("۱۶")
    assert first.raw_end < offset and second.raw_start <= offset
    record = {"documents": [{"doc_id": "A", "raw_text": source}]}
    label = {"expected_status": "ANSWER", "expected_days": 16}
    outside = prediction("A", first.chunk_id, offset, offset + 2, first.chunk_id)
    inside = prediction("A", second.chunk_id, offset, offset + 2, second.chunk_id)
    assert evaluate_prediction(outside, label, record, "A")["exact_value_in_retrieved_spans"] == 0
    assert evaluate_prediction(inside, label, record, "A")["supported_answer"] == 1


def test_a_prefix_of_a_longer_number_does_not_establish_the_deadline():
    source = "۱۶۰"
    chunk = chunk_document(Document("A", source))[0]
    pred = prediction("A", chunk.chunk_id, 0, 2, chunk.chunk_id)
    record = {"documents": [{"doc_id": "A", "raw_text": source}]}
    label = {"expected_status": "ANSWER", "expected_days": 16}
    row = evaluate_prediction(pred, label, record, "A")
    assert row["correct_value"] == 1
    assert row["exact_value_in_retrieved_spans"] == 0
    assert row["supported_answer"] == 0
