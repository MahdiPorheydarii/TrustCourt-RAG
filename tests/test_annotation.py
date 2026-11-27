import csv
import hashlib
import json

import pytest

from trustcourt.annotation import LABEL_FIELDS, SPAN_FIELDS, agreement, reconcile


def csvfile(path, fields, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def readcsv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def files(tmp_path):
    def write(name, tuples):
        p = tmp_path/name
        p.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in tuples))
        return p
    text = "مهلت ۵ روز است."
    docs = write("documents.jsonl", [{"doc_id":"d", "raw_text":text}])
    cases = write("cases.jsonl", [{"case_id":"a", "scenario_family_id":"f", "split":"test"},
                                  {"case_id":"b", "scenario_family_id":"f", "split":"test"}])
    spans = tmp_path/"spans.csv"
    span = {"span_id":"d@5:6", "doc_id":"d", "doc_sha256":hashlib.sha256(text.encode()).hexdigest(),
            "raw_start":5, "raw_end":6, "quote":"۵"}
    csvfile(spans, SPAN_FIELDS, [span])
    claims = json.dumps([{"claim_id":"c1","text":"The rule specifies five days","supports":[span["span_id"]]}])
    row = dict(case_id="a", reviewer_id="R1", origin="human_independent", answerability="answerable",
               conflict_type="none", temporal_status="not_required", severity="low", as_of_date="", scope="",
               claims_json=claims, notes="fictional test only")
    review_a, review_b, adjud = [tmp_path/(key+".csv") for key in ("a","b","adj")]
    csvfile(review_a, LABEL_FIELDS, [row])
    csvfile(review_b, LABEL_FIELDS, [dict(row, reviewer_id="R2", answerability="indeterminate", severity="")])
    csvfile(adjud, LABEL_FIELDS, [dict(row, reviewer_id="R3", origin="human_adjudication")])
    return [cases,docs,spans,review_a,review_b,adjud,tmp_path/"out"]


def test_reconciles_preserves_originals_missing_denominators_and_never_overwrites(files):
    result = reconcile(*files)
    out = files[-1]
    assert (result["status"],result["n_cases"],result["n_adjudicated"],result["n_pending"]) == ("BLOCKED",2,1,1)
    rows = readcsv(out/"reviewer_labels.csv")
    assert [r["answerability"] for r in rows] == ["answerable","indeterminate"]
    final = json.loads((out/"adjudicated_cases.jsonl").read_text())
    assert final["evidence_ids"] == ["d@5:6"] and final["final"]["reviewer_id"] == "R3"
    assert final["reviewers"][1]["answerability"] == "indeterminate"
    stats = {r["field"]:r for r in readcsv(out/"agreement.csv")}
    assert stats["severity"]["n_paired"] == "0" and stats["severity"]["cohen_kappa"] == "NA"
    assert stats["answerability"]["n_paired"] == "1" and stats["answerability"]["n_agree"] == "0"
    assert stats["conflict_type"]["cohen_kappa"] == "NA"
    with pytest.raises(ValueError, match="new output"):
        reconcile(*files)


@pytest.mark.parametrize(("slot","key","bad"), [
    (2,"raw_start",4), (2,"quote","5"),(2,"doc_sha256","0"*64),(2,"span_id","bad-id"),
    (3,"origin","model"), (5,"origin","model"),(4,"reviewer_id"," r1 "), (5,"reviewer_id","R2"),
    (4,"case_id","unknown"),(5,"answerability",""),(3,"answerability",""),(5,"notes",""),
    (5,"claims_json",'[{"claim_id":"a","text":"value","supports":["invented"]}]'),
    (5,"temporal_status","applicable"), (5,"conflict_type","scope"),
])
def test_rejects_inconsistent_or_unattested_labels(files, slot, key, bad):
    row, = readcsv(files[slot])
    csvfile(files[slot], row.keys(), [dict(row, **{key:bad})])
    with pytest.raises(ValueError):
        reconcile(*files)
    assert not files[-1].exists()


def test_requires_two_reviews_and_split_family_consistency(files):
    csvfile(files[3], LABEL_FIELDS, [])
    with pytest.raises(ValueError, match="two independent"):
        reconcile(*files)


def test_family_leak_is_rejected(files):
    texts = files[0].read_text().splitlines()
    files[0].write_text(texts[0]+"\n"+texts[1].replace("test","train")+"\n")
    with pytest.raises(ValueError, match="crosses splits"):
        reconcile(*files)


def test_known_kappa():
    a = {"1":{"x":"a"},"2":{"x":"b"},"3":{"x":"a"},"4":{"x":"b"}}
    b = {**a,"2":{"x":"a"}}
    stats = agreement(a,a,b,"x")
    assert stats["observed_agreement"] == .75 and stats["cohen_kappa"] == .5


def test_complete_fixture_has_frozen_final_labels_and_input_hashes(files):
    cases = files[0]
    cases.write_text(cases.read_text().splitlines()[0]+"\n")
    result = reconcile(*files)
    assert result["status"] == "COMPLETE" and result["n_adjudicated"] == 1 and not result["n_pending"]
    assert set(result["input_sha256"]) == {"cases","documents","spans","review_a","review_b","adjudication"}
