import csv
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from trustcourt.benchmark import (CLOSED, CRITIC, GENERATION, METHODS, VERIFY, main,
                                  make_manifest, predict, read_questions, run_pilot, score)
from trustcourt.provider import AllowanceUnavailable


class Retrieval:
    def __init__(self):
        self.queries = []
    def search(self, query, k, method):
        self.queries.append((query,method))
        chunk = SimpleNamespace(chunk_id="e1",text="داده فرضی")
        if "استثنا تبصره" in query:
            chunk = SimpleNamespace(chunk_id="e2",text="استثنای فرضی")
        return [SimpleNamespace(chunk=chunk)]


class Model:
    def __init__(self, transform=None):
        self.calls = []
        self.transform = transform
    def complete(self, messages, *, case_id):
        instr = messages[0]["content"]
        item = json.loads(messages[1]["content"])
        if self.transform:
            self.transform(instr,item)
        self.calls.append((case_id,instr,item))
        if instr == CRITIC:
            return "بازبینی"
        if instr == VERIFY:
            return json.dumps({"reviews":[{"i":0,"verdict":"supported","citation":"e1","quote":"فرضی"}]})
        return json.dumps({"status":"ANSWER","claims":[{"text":"پاسخ پیش بینی "+case_id,
                                                         "citations":[] if instr==CLOSED else ["e1"]}]})
    def usage(self):
        return [{"input_tokens":23,"output_tokens":10} for _ in self.calls]


def question(c, turn):
    return {"case_id":f"{c}_{turn}","turn_id":turn,"conversation_id":c,"question":f"پرسش {turn}","split":"test"}


def jsonl(path, values):
    path.write_text("".join(json.dumps(v)+"\n" for v in values))


def manifest(path, cases, methods=None):
    path.mkdir(exist_ok=True)
    q = path/"questions.jsonl"
    jsonl(q,cases)
    idx = path/"index.json"
    idx.write_text("{}")
    return make_manifest(cases,question_file=q,index=idx,methods=list(methods or METHODS),model="fixture",
                         revision="test",split="test")


def test_runtime_schema_and_whole_conversation_selection(tmp_path):
    cases=[question("a",1),question("b",0),question("a",0)]
    p = tmp_path/"q"
    jsonl(p,cases)
    selected = read_questions(p,"test",2)
    assert [r["turn_id"] for r in selected if r["conversation_id"]=="a"] == [0,1]
    jsonl(p,[dict(cases[0],ground_truth="secret")])
    with pytest.raises(ValueError,match="gold"):
        read_questions(p,"test",1)
    jsonl(p,[cases[0],dict(cases[2],split="dev")])
    with pytest.raises(ValueError,match="crosses splits"):
        read_questions(p,"test",1)


def test_all_comparators_share_cases_and_resume_without_replay(tmp_path):
    cases = [question("a",1),question("a",2),question("b",1)]
    m=manifest(tmp_path,cases)
    model=Model()
    out = tmp_path/"run"
    result=run_pilot(out,m,cases,Retrieval(),model,resume=False)
    assert result["complete"] and result["calls"]==sum(n for _,n in METHODS.values())*3
    assert len((out/"predictions.jsonl").read_text().splitlines())==len(cases)*6
    for cid,instruction,item in model.calls:
        if instruction == CLOSED:
            assert "evidence" not in item
        if cid == "a_2":
            assert item["history"] == [["پرسش 1","پاسخ پیش بینی a_1"]]
        elif cid == "b_1":
            assert item["history"] == []
    count=len(model.calls)
    assert run_pilot(out,m,cases,Retrieval(),model,resume=True)==result
    assert len(model.calls)==count
    with pytest.raises(ValueError,match="mismatch"):
        run_pilot(out,{**m,"k":3},cases,Retrieval(),model,resume=True)


def test_countersearch_and_temporal_abstention():
    model=Model()
    result=predict("P_open",question("a",1),[],Retrieval(),model)
    assert result["trace"]["countersearch"][0]["hits"]==["e2"]
    evidence=model.calls[-1][2]["evidence"]
    assert set(evidence)=={"e1","e2"}
    result=predict("P_open",{**question("a",2),"question":"در سال ۱۴۰۲"},[],Retrieval(),model)
    assert result["status"]=="ABSTAIN" and result["reason"]=="temporal_review_required"


@pytest.mark.parametrize("response,reason",[
    ("no JSON","invalid_json"),
    (json.dumps({"status":"ANSWER","claims":[{"text":"x","citations":["invented"]}]}),"invalid_claim_or_citation"),
])
def test_bad_generation_is_error(response,reason):
    provider=SimpleNamespace(complete=lambda *a,**kw:response)
    out=predict("B1",question("a",1),[],Retrieval(),provider)
    assert out["status"]=="ERROR" and out["reason"]==reason


def test_untraceable_verification_is_error():
    class Bad(Model):
        def complete(self,messages,*,case_id):
            if messages[0]["content"]==VERIFY:
                return json.dumps({"reviews":[{"i":0,"verdict":"supported","citation":"e1","quote":"made up"}]})
            return super().complete(messages,case_id=case_id)
    assert predict("B3",question("a",1),[],Retrieval(),Bad())["reason"]=="untraceable_support"


def test_interrupted_request_no_replay(tmp_path):
    cases=[question("a",1),question("b",1)]
    m=manifest(tmp_path,cases,["B0"])
    model=Model()
    def crash(instr,item):
        raise KeyboardInterrupt()
    model.transform=crash
    with pytest.raises(KeyboardInterrupt):
        run_pilot(tmp_path/"run",m,cases,None,model,resume=False)
    model.transform=None
    summary=run_pilot(tmp_path/"run",m,cases,None,model,resume=True)
    assert summary["complete"] and summary["n_errors"]==1 and len(model.calls)==1
    assert json.loads((tmp_path/"run"/"predictions.jsonl").read_text().splitlines()[0])["reason"].startswith("interrupted")


def test_no_budget_is_partial_and_non_scientific(tmp_path):
    cases=[question("a",1)]
    m=manifest(tmp_path,cases,["B0"])
    def stop(instr,item):
        raise AllowanceUnavailable("approved_allowance_exhausted")
    out=tmp_path/"run"
    s=run_pilot(out,m,cases,None,Model(stop),resume=False)
    assert not s["complete"] and s["recorded_case_method_pairs"]==0
    with pytest.raises(ValueError,match="complete frozen"):
        score(out)


def test_scoring_requires_adjudication_and_preserves_denominators(tmp_path):
    cases=[question("a",1),question("b",1)]
    m=manifest(tmp_path,cases,["B3","P_open"])
    out=tmp_path/"run"
    run_pilot(out,m,cases,Retrieval(),Model(),resume=False)
    assert all(r["value"] is None for r in score(out) if r["metric"]=="conditional_accuracy")
    labels=tmp_path/"labels.csv"
    labels.write_text("case_id,method,answerable,correct,label_status\na_1,B3,1,0,adjudicated\n"
                      "b_1,B3,1,1,adjudicated\na_1,P_open,1,1,adjudicated\nb_1,P_open,1,1,adjudicated\n")
    values=score(out,labels)
    risk=next(r for r in values if r["method"]=="B3" and r["metric"]=="selective_risk")
    assert (risk["value"],risk["numerator"],risk["denominator"])==(.5,1,2)
    pair=list(csv.DictReader((out/"score_paired.csv").open()))[0]
    assert pair["delta"]=="0.5" and pair["n_pairs"]=="2"
    labels.write_text(labels.read_text().replace("adjudicated","automatic"))
    with pytest.raises(ValueError,match="unadjudicated"):
        score(out,labels)


def test_blind_packet_excludes_method_and_reuses_private_key(tmp_path):
    from trustcourt.benchmark import prepare_review
    cases = [question("a",0), question("a",1)]
    m = manifest(tmp_path, cases, ["B0"])
    out = tmp_path/"run"
    run_pilot(out,m,cases,None,Model(),resume=False)
    refs = tmp_path/"refs.jsonl"
    jsonl(refs,[dict(c,ground_truth="مرجع ارزیابی") for c in cases])
    q = tmp_path/"questions.jsonl"
    packet = prepare_review(out,refs,q)
    assert len(packet) == 2 and all("method" not in p for p in packet)
    assert all(p["reference_answer"] == "مرجع ارزیابی" for p in packet)
    assert any(p["prior_predicted_history"] for p in packet)
    assert prepare_review(out,refs,q) == packet
    path = tmp_path/"ratings.csv"
    path.write_text("blind_id,answerable,correct,label_status\n"+"".join(
        p["blind_id"]+",1,1,adjudicated\n" for p in packet))
    assert next(r for r in score(out,path) if r["metric"]=="answerable_accuracy")["value"]==1


def test_cli_rejects_remote_processing_for_local_only_even_with_live_flag(tmp_path,monkeypatch):
    cases=[question("a",0)]
    manifest(tmp_path,cases,["B0"])
    monkeypatch.setenv("LLMS__CLASSIFIER__MODEL","fixture")
    monkeypatch.setenv("LLMS__CLASSIFIER__BASE_URL","https://remote.invalid/v1")
    with pytest.raises(SystemExit) as exc:
        main(["pilot","--questions",str(tmp_path/"questions.jsonl"),"--run-dir",str(tmp_path/"run"),
              "--deployment-revision","fixture","--methods","B0","--tokenizer-dir",str(tmp_path),"--live"])
    assert exc.value.code == 2 and not (tmp_path/"run").exists()


def test_outcome_accounting_for_abstentions_errors_and_missing_reviews(tmp_path):
    observed = {"ae":"ERROR","aa":"ABSTAIN","missing":"ANSWER","wrong":"ANSWER",
                "ua":"ABSTAIN","ue":"ERROR","unreviewed":"ANSWER"}
    cases = [question(cid,0) for cid in observed]
    m = manifest(tmp_path,cases,["B0"])
    out = tmp_path/"run"
    out.mkdir()
    (out/"run_manifest.json").write_text(json.dumps(m))
    rows = [{"case_id":c["case_id"],"conversation_id":c["conversation_id"],"turn_id":0,
             "method":"B0","status":observed[c["conversation_id"]],"latency_ms":1,
             "llm_calls":1,"input_tokens":None,"output_tokens":None} for c in cases]
    jsonl(out/"predictions.jsonl",rows)
    labels=tmp_path/"labels.csv"
    labels.write_text("case_id,method,answerable,correct,label_status\n"
        "ae_0,B0,1,NA,adjudicated\naa_0,B0,1,NA,adjudicated\n"
        "missing_0,B0,1,NA,adjudicated\nwrong_0,B0,1,0,adjudicated\n"
        "ua_0,B0,0,NA,adjudicated\nue_0,B0,0,NA,adjudicated\n")
    out_metrics={r["metric"]:(r["numerator"],r["denominator"]) for r in score(out,labels) if r["subset"]=="all"}
    assert out_metrics["answerable_accuracy"]==(0,3)
    assert out_metrics["correct_abstention"]==(1,2)
    assert out_metrics["unanswerable_error_rate"]==(1,2)
    assert out_metrics["answerable_error_rate"]==(1,4)
    assert out_metrics["coverage"]==(3,7)
    assert out_metrics["error_rate"]==(2,7)
    assert out_metrics["answerability_label_coverage"]==(6,7)
    assert out_metrics["answered_correctness_label_coverage"]==(1,3)
    labels.write_text(labels.read_text().replace("wrong_0,B0,1,0", "wrong_0,B0,0,1"))
    with pytest.raises(ValueError, match="unanswerable case cannot be marked correct"):
        score(out,labels)
