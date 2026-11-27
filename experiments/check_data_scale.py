"""Exercise import, persisted sparse indexing and reload with generated, variable text."""
import argparse
import json
import random
import resource
import sys
import tempfile
import time
from pathlib import Path

from trustcourt.data import canonicalize, dump, file_rows
from trustcourt.retrieval import Index, from_documents

WORDS = "کاج نارون قرارداد طرح سال رسید دفتر نسخه پرونده موضوع مدت قانون ثبت بند نوبت کتاب تاریخ فرد تحویل برگ" .split()


def run(n):
    rng = random.Random(42)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        raw = root / "documents.json"
        with raw.open("w", encoding="utf-8") as f:
            f.write("[")
            for i in range(n):
                words = [rng.choice(WORDS) + str(rng.randrange(300)) for _ in range(64)]
                if i:
                    f.write(",\n")
                json.dump({"id": str(i),"content":" ".join(words)}, f, ensure_ascii=False)
            f.write("]")
        canonical = root / "canonical"
        start = time.monotonic()
        canonicalize([], file_rows(raw), canonical, "fixture-scale", "synthetic:benchmark")
        import_s = time.monotonic() - start
        start = time.monotonic()
        idx = Index(from_documents(canonical/"documents.jsonl"))
        index_s = time.monotonic() - start
        db = root / "index.sqlite"
        idx.save(db)
        query = "کاج20 قرارداد10"
        expected = idx.search(query)
        del idx
        start = time.monotonic()
        restored = Index.load(db)
        load_s = time.monotonic() - start
        start = time.monotonic()
        observed = restored.search(query)
        search_s = time.monotonic() - start
        if not expected or expected != observed:
            raise ValueError("missing or nonreproducible results")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"scope":"generated indexing workload only; no LegalE2E rows", "seed":42,
                "documents":n,"tokens_per_document":64,"chunks":len(restored.chunks),
                "raw_bytes":raw.stat().st_size,"sqlite_bytes":db.stat().st_size,
                "import_seconds":import_s,"index_build_seconds":index_s,"load_seconds":load_s,
                "one_query_seconds_after_reload":search_s,"returned_chunks":len(observed),"reload_match":True,
                "peak_process_rss_bytes":peak if sys.platform=="darwin" else 1024*peak,
                "limitation":"Synthetic controlled vocabulary; no extrapolation to the gated corpus."}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--documents",type=int,default=10000)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    dump(a.out,run(a.documents))
