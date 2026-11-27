"""Rebuild data engineering evidence without reaching gated files or a model service."""
import argparse
import csv
import hashlib
import json
import shutil
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

from trustcourt.data import (Document, canonicalize, chunk_document, dump, file_rows,
                            rows_csv, rows_json)
from trustcourt.retrieval import ARM_DEPTH, B, K1, RRF_K, Index, reciprocal_rank_fusion


def write_check(out, checks):
    rows=[]
    for key,expected,observed in checks:
        passed = expected == observed
        rows.append({"check_id":key,"case_id":"software_fixture","expected":expected,"observed":observed,
                     "status":"PASS" if passed else "FAIL","reason":"Authored input; software check"})
        if not passed:
            raise AssertionError((key,expected,observed))
    rows_csv(out,rows[0],rows)


def run(dest: Path, access_path: Path):
    report=json.loads(access_path.read_text(encoding="utf-8"))
    dest.mkdir(parents=True,exist_ok=True)
    for num in range(3,10):
        (dest/f"L{num:02}").mkdir(exist_ok=True)
    a,b,c,d,e,f,g = [dest/f"L{num:02}" for num in range(3,10)]
    dump(a/"access_report.json",report)
    source=report["card_url"]+"/resolve/"+report["revision"]+"/"
    inventory=[{"subset":item["rfilename"][:-5],"config":item["rfilename"][:-5],"split":"NA","revision":report["revision"],
                "rows":"NA","bytes":item["size"],"license_status":"No license specified in public metadata; manual access approval required",
                "source_uri":source+item["rfilename"],"provenance":"public Hub file metadata only"}
               for item in report["file_metadata"]]
    rows_csv(a/"inventory.csv",inventory[0],inventory)
    rows_csv(a/"file_manifest.csv",["relative_path","sha256","bytes","revision","source_uri"],[])
    # These do not stand in for authorized source inventory, splits or performance.
    docs=[{"id":"s01","content":"ماده ۱ - در طرح کاج مهلت درخواست پنج روز است.\nماده ۲ - ارائه رسید لازم است."},
          {"id":"s02","content":"ماده ۳ - در طرح نارون مهلت بررسی پرونده ده روز است."},
          {"id":"s03","content":"ماده ۴ - برای تمدید رسید جداگانه ارائه کنید."},
          {"id":"s01","content":"شناسه تکراری"}]
    inputs=[("g1",0,"مهلت درخواست طرح کاج چقدر است؟"),("g1",1,"ارائه چه چیزی لازم است؟"),
            ("g2",0,"مدت بررسی پرونده نارون چقدر است؟"),("g3",0,"شرط تمدید چیست؟"),("bad",2,"ناقص")]
    qa=[dict(conversation_id=x,turn_id=t,question=q,ground_truth="پاسخ طراحی‌شده برای آزمون نرم‌افزار")
        for x,t,q in inputs]
    with tempfile.TemporaryDirectory() as tmp:
        canonical=Path(tmp)/"canonical"
        canonicalize(qa,docs,canonical,"fixture-v1","synthetic:illustrative-software-input")
        for path in ("data_quality.csv","rejected_records.jsonl","schema_report.json"):
            shutil.copyfile(canonical/path,b/path)
        rows_json(b/"sample_preview.jsonl",(
            {"mode":"synthetic_software_fixture","doc_id":row["doc_id"],"raw_text":row["raw_text"]}
            for row in file_rows(canonical/"documents.jsonl")))
        for path in ("split_manifest.csv","leakage_report.json","split_hashes.json"):
            shutil.copyfile(canonical/path,c/path)
        source_docs=[Document(x["doc_id"],x["raw_text"]) for x in file_rows(canonical/"documents.jsonl")]
        chunks=[z for doc in source_docs for z in chunk_document(doc)]
        idx=Index(chunks)
        dbpath=Path(tmp)/"index.sqlite"
        idx.save(dbpath)
        idx2=Index.load(dbpath)
        stats=[]
        for doc in source_docs:
            units=[z for z in chunks if z.doc_id==doc.doc_id]
            lengths=[len(z.text.split()) for z in units]
            stats.append(dict(doc_id=doc.doc_id,chunk_count=len(units),token_min=min(lengths),token_max=max(lengths),
                              token_mean=statistics.mean(lengths),offset_errors=sum(
                                  z.text!=doc.raw_text[z.raw_start:z.raw_end] for z in units)))
        rows_csv(e/"chunk_stats.csv",stats[0],stats)
        dump(e/"index_manifest.json",dict(mode="synthetic_software_fixture",format="sqlite_v1",
             index_sha256=hashlib.sha256(dbpath.read_bytes()).hexdigest(),chunks=len(chunks),documents=len(source_docs),
             pretrained_checkpoint=None,arms=["bm25","char_trigram_tfidf"],max_tokens=400,overlap=50))
        write_check(e/"index_checks.csv",[("all_raw_offsets",0,sum(x["offset_errors"] for x in stats)),
                                         ("all_ids_unique",len(chunks),len({z.chunk_id for z in chunks})),
                                         ("documents_only",True,set(x.doc_id for x in source_docs)==set(z.doc_id for z in chunks))])
        query="مهلت درخواست کاج"
        hits, timing=[],[]
        for method in ("bm25","char","hybrid"):
            start=perf_counter()
            result=idx2.search(query,k=3,method=method)
            elapsed=(perf_counter()-start)*1000
            for r in result:
                hits.append(dict(case_id="software-probe",round=1,method=method,rank=r.rank,
                                 chunk_id=r.chunk.chunk_id,doc_id=r.chunk.doc_id,score=r.score,latency_ms=elapsed))
            timing.append(dict(method=method,query_count=1,latency_ms=elapsed,setting="warm, single process; fixture only"))
        rows_csv(f/"retrieval_hits.csv",hits[0],hits)
        rows_csv(f/"timing.csv",timing[0],timing)
        write_check(f/"retrieval_smoke.csv",[
            ("reload_rankings",True,all(idx.search(query,3,name)==idx2.search(query,3,name) for name in ("bm25","char","hybrid"))),
            ("one_based_rrf",1/61+1/62,reciprocal_rank_fusion([["a","b"],["b","a"]])["a"]),
            ("empty_query",0,len(idx.search(""))),("nonempty_arms",3,len({r["method"] for r in hits}))])
    for task in [b,c,e,f]:
        dump(task/"scope.json",{"scope":"synthetic software fixtures only","real_corpus_rows_inspected":0})
    (d/"dataset_card.md").write_text(
        "# LegalE2E data availability\n\nThe original public card describes Persian questions, reference answers and a document corpus. "
        "The public metadata identifies QA.json and Documents.json and supplies their field types. The card requires account "
        "information sharing and the repository uses manual approval. The pinned source file HEAD returned "
        f"HTTP {report['qa_file_head_http_status']}. No protected records were inspected in this release. Row counts, official splits, "
        "missing values, legal versions, evidence spans, and redistribution terms have not been established. The local authoring fixtures "
        "are recorded separately.\n\n[Dataset card]("+report["card_url"]+")\n",encoding="utf-8")
    rows_csv(d/"sample_audit.csv",["case_id","turn_id","topic","requires_history","requires_multi_doc","label_status","notes"],[])
    rows_csv(d/"annotation_template.csv",["case_id","reviewer_id","claim_id","chunk_id","doc_id","start","end",
             "relation","applicability","answerability","severity","rationale","adjudicator_id"],[])
    rows_csv(d/"label_coverage.csv",["label","observed_count","availability"],
             (dict(label=key,observed_count="NA",availability="No authorized records or adjudicated judgments")
              for key in ["retrieval relevance","temporal applicability","answerability","source support"]))
    rows_csv(g/"qrels.csv",["case_id","chunk_id","doc_id","relevance","label_status","reviewer_id"],[])
    rows_csv(g/"retrieval_metrics.csv",["split","method","k","metric","value","n_labeled","n_total","ci_low","ci_high"],
             (dict(split="dev",method=method,k=10,metric=metric,value="NA",n_labeled=0,n_total="NA",ci_low="NA",ci_high="NA")
              for method in ("bm25","char","hybrid") for metric in ("recall","mrr","ndcg")))
    dump(g/"retrieval_config.json",dict(software_default=True,dev_tuned=False,real_results_available=False,
         bm25={"k1":K1,"b":B},char="word-boundary-padded trigrams, raw TF and smoothed IDF, cosine",
         fusion="reciprocal rank fusion",rrf_constant=RRF_K,arm_depth=ARM_DEPTH,dense_checkpoint=None,
         metrics_blocked_by=["no authorized corpus","no independently reviewed qrels"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("evidence/data"))
    p.add_argument("--access",type=Path,default=Path("evidence/data_access.json"))
    a=p.parse_args()
    run(a.out,a.access)
