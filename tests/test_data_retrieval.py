import csv
import hashlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trustcourt import data, retrieval
from trustcourt.data import Document, canonicalize, chunk_document, file_rows, normalize, parse_jalali, split_cases
from trustcourt.retrieval import Index, from_documents, reciprocal_rank_fusion
from trustcourt.retrieval_metrics import evaluate, scores


def qa(cid="s1", turn=0, question="پرسش یک"):
    return {"conversation_id":cid, "turn_id":turn, "question":question, "ground_truth":"PRIVATE_REFERENCE"}


class CanonicalDataTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize(" كـتاب  \n مي‌رود ۱۲ ٤٥ "), "کتاب می رود 12 45")

    def test_streaming_array_boundaries_and_malformed_inputs(self):
        raw = ' [ 1.23E+15, {"طرح": "کاج]"}, null, 77 , {},true ]  '
        for width in (1,2,3,4,17,80):
            with self.subTest(width=width):
                self.assertEqual(list(data.array_rows(io.StringIO(raw.split("[",1)[1]),width)), json.loads(raw))
        for raw in ('] extra', '1 2]', '1,]', '1', '', '{"x":'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                list(data.array_rows(io.StringIO(raw),3))

    def test_common_followup_does_not_join_unrelated_conversations(self):
        inputs = [qa("a",0,"فرصت شکایت چند روز است؟"),qa("b",0,"تعریف قرارداد چیست؟"),
                  qa("a",1,"مثال بزنید؟"),qa("b",1,"مثال بزنید؟")]
        _, report = split_cases(inputs)
        self.assertEqual(report["group_count"],2)

    def test_jalali_precision_and_months(self):
        for value, expected in [("۱۴۰۳", (1403,)), ("۱۴۰۳/۱۲", (1403,12)), ("۱۴۰۳-۱۲-۳۰", (1403,12,30)),
                                ("۱۳۹۹/۱۲/۳۰", (1399,12,30)), ("۱۴۰۰/۰۶/۳۱", (1400,6,31))]:
            with self.subTest(value=value):
                self.assertEqual(parse_jalali(value), expected)
        for value in ("1402/12/30", "1402/7/31", "1400/2/0", "1400/13", "2026/01/20", "1400/01-01", "1400-"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_jalali(value)

    def test_chunk_roundtrip_articles_overlap(self):
        raw = "مقدمه\n   ماده ۱ - یک  دو سه چهار پنج\nماده ۲ ـ \n شش هفت هشت"
        chunks = chunk_document(Document("ق", raw), max_tokens=4, overlap=1)
        self.assertEqual(len(chunks), len(set(c.chunk_id for c in chunks)))
        self.assertTrue(any(c.article_id == "ماده ۲" for c in chunks))
        self.assertTrue(any(a.raw_end > b.raw_start for a,b in zip(chunks,chunks[1:])))
        for c in chunks:
            self.assertEqual(c.text, raw[c.raw_start:c.raw_end])
            self.assertEqual(c.normalized_text, normalize(c.text))
            self.assertLessEqual(len(c.text.split()),4)
            self.assertFalse("ماده ۱" in c.text and "ماده ۲" in c.text)
        self.assertEqual(chunk_document(Document("x"," \n")), [])
        with self.assertRaises(ValueError):
            chunk_document(Document("x","abc"),max_tokens=2,overlap=2)

    def test_canonical_records_private_boundary_reconciliation(self):
        docs = [{"id":"X","content":"کلمه"}, {"id":"X","content":"duplicate id"},
                {"id":"Y","content":"Data","ground_truth":"PRIVATE"}, {"id":"Z","content":"كلمه"}, None]
        qa_rows = [qa(), qa("s1",1), qa("b",1), qa("c",True), qa("c",0), qa("duplicate",0),qa("duplicate",0)]
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "canonical"
            canonicalize(qa_rows,docs,dest,"fixture","fixture:generated")
            self.assertEqual(dest.stat().st_mode & 0o077, 0)
            cases = list(file_rows(dest / "cases.jsonl"))
            self.assertEqual([r["turn_id"] for r in cases], [0,1])
            self.assertTrue(all(c["as_of_date"] is None for c in cases))
            self.assertEqual(len(list(file_rows(dest/"rejected_records.jsonl"))),8)
            columns = {"case_id","conversation_id","turn_id","question","split"}
            self.assertTrue(all(set(r) == columns for r in file_rows(dest/"runtime_questions.jsonl")))
            self.assertNotIn("PRIVATE", (dest/"runtime_questions.jsonl").read_text())
            self.assertNotIn("PRIVATE", (dest/"documents.jsonl").read_text())
            self.assertEqual(set(c.doc_id for c in from_documents(dest/"documents.jsonl")), {"X","Z"})
            self.assertEqual(json.loads((dest/"leakage_report.json").read_text())["normalized_duplicate_document_texts_beyond_first"],1)
            with (dest/"data_quality.csv").open() as f:
                for row in csv.DictReader(f):
                    self.assertEqual(int(row["total"]),int(row["passed"])+int(row["failed"]))
            with self.assertRaises(FileExistsError):
                canonicalize([],[],dest,"fixture","fixture:generated")
            with self.assertRaises(ValueError):
                list(from_documents(dest/"cases.jsonl"))

    def test_family_and_near_duplicate_grouping(self):
        rows = [{**qa(str(i),0,q),"scenario_family_id":fam} for i,(q,fam) in enumerate([
            ("What are the filing steps provided for this particular application system?", None),
            ("What are the filing steps provided for this particular application system", "related"),
            ("Distinct vocabulary", "related"),("Other words","d"),("Next unique entry","e"),
            ("What are the filing steps provided for this particular applications system?",None)])]
        a,report = split_cases(rows)
        b,_ = split_cases(rows[::-1])
        self.assertEqual(a,b)
        self.assertEqual(report["group_count"],3)
        self.assertEqual(len(set(a[i]["split"] for i in (0,1,2,5))),1)
        self.assertEqual(set(x["split"] for x in a),{"train","dev","test"})

    def test_official_split_conflict(self):
        rows = [dict(qa(),split="train"), dict(qa("s2"),split="test")]
        with self.assertRaises(ValueError):
            split_cases(rows)
        a,report=split_cases([dict(qa(),split="test")])
        self.assertEqual(a[0]["split"],"test")
        self.assertEqual(report["mode"],"official")

    def test_hash_verification(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"QA.json"
            path.write_bytes(b"sample")
            blob = hashlib.sha1(b"blob 6\0sample").hexdigest()
            with patch.dict(data.SOURCE_FILES,{"QA.json":(6,"git-sha1",blob)}):
                self.assertEqual(data.verify_file(path)["sha256"], hashlib.sha256(b"sample").hexdigest())
                path.write_bytes(b"alterd")
                with self.assertRaises(ValueError):
                    data.verify_file(path)

    def test_jsonl_invalid_retained(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"data.jsonl"
            path.write_text('{"ok": 1}\n{bad}\n')
            self.assertEqual(list(file_rows(path)),[{"ok":1},"{bad}"])

    def test_redirect_safety(self):
        req=data.Request("https://huggingface.co/file", headers={"Authorization":"test"})
        new=data.SafeRedirect().redirect_request(req,None,302,"",{},"https://cdn.test/file")
        self.assertFalse(new.has_header("Authorization"))
        with self.assertRaises(ValueError):
            data.SafeRedirect().redirect_request(req,None,302,"",{},"http://huggingface.co/file")

    def test_missing_credentials_prevent_download(self):
        with patch.object(data,"auth_token",return_value=None), patch.object(data, "open_hub") as network:
            with self.assertRaises(ValueError):
                data.acquire(Path("unused"))
            network.assert_not_called()


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [c for key,text in [("a","کاج مهلت پذیرش ۷ روز"), ("b","تمدید مهلت گردش"),
                       ("c","کاج مهلت پذیرش ۷ روز")] for c in chunk_document(Document(key,text))]
        self.idx = Index(self.chunks)

    def test_rank_fusion_by_rank(self):
        fused=reciprocal_rank_fusion([["a","b","b"],["b","a","c"]])
        self.assertAlmostEqual(fused["a"],1/61+1/62)
        self.assertAlmostEqual(fused["a"],fused["b"])
        self.assertAlmostEqual(fused["c"],1/63)

    def test_valid_id_deterministic_ties(self):
        other=Index(reversed(self.chunks))
        for method in ("bm25","char","hybrid"):
            result=self.idx.search("پذیرش",method=method)
            self.assertEqual(result,other.search("پذیرش",method=method))
            self.assertEqual([h.rank for h in result],list(range(1,len(result)+1)))
            self.assertEqual(result[0].chunk.chunk_id,min(c.chunk_id for c in self.chunks if c.doc_id in {"a","c"}))
            self.assertEqual(self.idx.search("  ؟ ",method=method),[])
            self.assertEqual(self.idx.search("qwxz",method=method),[])

    def test_bm25_closed_form(self):
        res = self.idx.search("تمدید",method="bm25")
        avg_len = 13/3
        expected = math.log1p(2.5/1.5) * 2.2 / (1+1.2*(.25+.75*3/avg_len))
        self.assertAlmostEqual(res[0].score,expected)

    def test_char_variants_and_score(self):
        self.assertGreater(len(self.idx.search("پذیر",method="char")),0)
        self.assertEqual(self.idx.search("پذیر",method="bm25"),[])
        a = self.idx.search(self.chunks[0].text,method="char")
        self.assertAlmostEqual(a[0].score,1.)

    def test_reloaded_index(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"index.sqlite"
            self.idx.save(path)
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            restored=Index.load(path)
            for method in ("bm25","char","hybrid"):
                self.assertEqual(self.idx.search("تمدید مهلت",method=method),restored.search("تمدید مهلت",method=method))
        self.assertEqual(Index([]).search("کاج"),[])

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            Index([self.chunks[0]]*2)
        for opts in ({"method":"invalid"},{"k":-1},{"method":"dense"}):
            with self.assertRaises(ValueError):
                self.idx.search("کاج",**opts)

    def test_reviewed_scores_and_missing_labels(self):
        labels={"a":2,"b":1}
        observed=scores(labels,["z","b","a"],2)
        self.assertEqual(observed["recall"],.5)
        self.assertEqual(observed["mrr"],.5)
        self.assertAlmostEqual(observed["ndcg"],1/math.log2(3)/(3+1/math.log2(3)))
        rows=[dict(case_id="1",conversation_id="conv",question="پذیرش",split="dev",turn_id=0)]
        empty=list(evaluate(self.idx,rows,[],"dev","bm25",2))
        self.assertEqual([x["value"] for x in empty],["NA"]*3)
        qrel = dict(case_id="1",chunk_id=self.chunks[0].chunk_id,doc_id="a",relevance=1,label_status="reviewed",reviewer_id="fixture-review")
        values=list(evaluate(self.idx,rows,[qrel],"dev","bm25",2))
        self.assertEqual(values[0]["value"],1)
        self.assertEqual(values[0]["ci_low"],"NA")
        with self.assertRaises(ValueError):
            list(evaluate(self.idx,rows,[dict(qrel,label_status="synthetic")],"dev","bm25",2))
        with self.assertRaises(ValueError):
            list(evaluate(self.idx,[dict(rows[0],ground_truth="secret")],[],"dev","bm25",2))


if __name__ == "__main__":
    unittest.main()
