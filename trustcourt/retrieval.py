"""Deterministic document retrieval and an optional local-only pretrained encoder."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import sqlite3
import tempfile
from array import array
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .data import DOC_FIELDS, Chunk, Document, chunk_document, digest, file_rows, normalize

METHODS = ("bm25", "char", "hybrid", "dense", "dense-hybrid")
K1, B, RRF_K, ARM_DEPTH = 1.2, .75, 60, 20


def terms(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", normalize(text), flags=re.UNICODE)


def trigrams(words: list[str]) -> Counter:
    result = Counter()
    for word in words:
        padded = "^" + word + "$"
        result.update(padded[i:i+3] for i in range(len(padded)-2))
    return result


def reciprocal_rank_fusion(orders, constant=RRF_K) -> dict:
    """Input ranks start at one. Each arm may vote once per identifier."""
    if constant < 0:
        raise ValueError("negative RRF constant")
    scores = Counter()
    for order in orders:
        for rank, key in enumerate(dict.fromkeys(order), 1):
            scores[key] += 1 / (constant + rank)
    return dict(scores)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    rank: int
    score: float


def _encoder(path: Path):
    if not path.is_dir():
        raise ValueError("dense retrieval requires a provisioned local encoder directory")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(path), local_files_only=True, trust_remote_code=False, device="cpu")
    hasher = hashlib.sha256()
    for entry in sorted(path.rglob("*")):
        if entry.is_file():
            hasher.update(str(entry.relative_to(path)).encode() + b"\0")
            with entry.open("rb") as file:
                hasher.update(hashlib.file_digest(file, "sha256").digest())
    return model, hasher.hexdigest()


def _pairs(postings):
    items = iter(postings)
    return zip(items, items, strict=True)


class Index:
    def __init__(self, chunks: Iterable[Chunk], dense_model: Path | None = None):
        self.chunks = tuple(chunks)
        if len({c.chunk_id for c in self.chunks}) != len(self.chunks):
            raise ValueError("duplicate chunk ID")
        self.word, self.char = defaultdict(lambda: array("I")), defaultdict(lambda: array("I"))
        self.lengths, self.char_norms = [], []
        self.model = self.model_digest = self.vectors = None
        for i, chunk in enumerate(self.chunks):
            if chunk.raw_start < 0 or chunk.raw_end - chunk.raw_start != len(chunk.text):
                raise ValueError("invalid raw chunk offsets")
            if chunk.normalized_text != normalize(chunk.text):
                raise ValueError("normalized chunk text differs from raw text")
            words = terms(chunk.normalized_text)
            self.lengths.append(len(words))
            for postings, counts in ((self.word, Counter(words)), (self.char, trigrams(words))):
                for key, count in counts.items():
                    postings[key].extend([i, count])
        self.avg_len = sum(self.lengths) / max(1, len(self.chunks))
        self.char_norms = [0.] * len(self.chunks)
        for postings in self.char.values():
            idf = self._char_idf(postings)
            for i, count in _pairs(postings):
                self.char_norms[i] += (count * idf)**2
        self.char_norms = [math.sqrt(v) for v in self.char_norms]
        if dense_model is not None:
            self.model, self.model_digest = _encoder(dense_model)
            self.vectors = self.model.encode([c.normalized_text for c in self.chunks],
                                              normalize_embeddings=True, show_progress_bar=False)

    def _char_idf(self, postings) -> float:
        return 1 + math.log((1+len(self.chunks)) / (1+len(postings)//2))

    def search(self, query: str, k: int = 10, method: str = "hybrid") -> list[Hit]:
        if type(k) is not int or k < 0 or method not in METHODS:
            raise ValueError("invalid result count or retrieval method")
        if method.startswith("dense") and self.model is None:
            raise ValueError("a frozen local dense encoder is required for this arm")
        words = terms(query)
        if not words or k == 0 or not self.chunks:
            return []
        if method in ("hybrid", "dense-hybrid"):
            other = "char" if method == "hybrid" else "dense"
            depth = max(k, ARM_DEPTH)
            arms = [self.search(query, depth, name) for name in ("bm25", other)]
            by_id = {hit.chunk.chunk_id: hit.chunk for arm in arms for hit in arm}
            scores = reciprocal_rank_fusion(([h.chunk.chunk_id for h in arm] for arm in arms))
            ids = sorted(scores, key=lambda key: (-scores[key], key))[:k]
            return [Hit(by_id[key], rank, scores[key]) for rank, key in enumerate(ids, 1)]
        scores = Counter()
        if method == "bm25":
            for word, qtf in Counter(words).items():
                p = self.word.get(word, ())
                df = len(p) // 2
                idf = math.log1p((len(self.chunks)-df+.5) / (df+.5))
                for i, tf in _pairs(p):
                    adjust = K1 * (1 - B + B * self.lengths[i] / self.avg_len)
                    scores[i] += qtf * idf * tf * (K1+1) / (tf+adjust)
        elif method == "char":
            query_sq = 0.
            for gram, tf in trigrams(words).items():
                p = self.char.get(gram, ())
                if not p:
                    continue
                idf = self._char_idf(p)
                query_sq += (tf * idf)**2
                for i, count in _pairs(p):
                    scores[i] += tf * count * idf**2
            for i in scores:
                scores[i] /= math.sqrt(query_sq) * self.char_norms[i]
        else:
            vector = self.model.encode([normalize(query)], normalize_embeddings=True, show_progress_bar=False)[0]
            scores.update({i: float(v) for i, v in enumerate(self.vectors @ vector)})
        indices = heapq.nsmallest(k, scores, key=lambda i: (-scores[i], self.chunks[i].chunk_id))
        return [Hit(self.chunks[i], rank, scores[i]) for rank, i in enumerate(indices, 1)]

    def save(self, path: Path) -> None:
        """Save chunks and postings in a versioned SQLite file without pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            work = Path(temp) / "index.sqlite"
            db = sqlite3.connect(work)
            try:
                with db:
                    db.executescript("""
                        CREATE TABLE meta (json TEXT);
                        CREATE TABLE chunks (i INTEGER PRIMARY KEY, json TEXT, length INTEGER, norm REAL);
                        CREATE TABLE postings (kind TEXT, term TEXT, counts TEXT, PRIMARY KEY(kind, term));
                        CREATE TABLE vectors (i INTEGER PRIMARY KEY, floats BLOB);
                    """)
                    db.execute("INSERT INTO meta VALUES (?)", (json.dumps({"version":1,"model":self.model_digest}),))
                    db.executemany("INSERT INTO chunks VALUES (?,?,?,?)", (
                        (i, json.dumps(asdict(c), ensure_ascii=False), self.lengths[i], self.char_norms[i])
                        for i, c in enumerate(self.chunks)))
                    for kind, postings in (("word", self.word), ("char", self.char)):
                        db.executemany("INSERT INTO postings VALUES (?,?,?)", (
                            (kind, key, json.dumps(list(values), separators=(",",":"))) for key, values in postings.items()))
                    if self.vectors is not None:
                        db.executemany("INSERT INTO vectors VALUES (?,?)", (
                            (i, row.astype("<f4").tobytes()) for i, row in enumerate(self.vectors)))
            finally:
                db.close()
            work.chmod(0o600)
            os.replace(work, path)

    @classmethod
    def load(cls, path: Path, dense_model: Path | None = None) -> Index:
        path = Path(path)
        db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
        try:
            meta = json.loads(db.execute("SELECT json FROM meta").fetchone()[0])
            if meta.get("version") != 1:
                raise ValueError("unrecognized index schema")
            obj = cls.__new__(cls)
            obj.model = obj.vectors = None
            obj.model_digest = meta["model"]
            if obj.model_digest:
                import numpy as np
                if dense_model is None:
                    raise ValueError("local encoder is required to load this dense index")
                obj.model, fingerprint = _encoder(dense_model)
                if fingerprint != obj.model_digest:
                    raise ValueError("encoder fingerprint differs from stored index")
                obj.vectors = np.array([np.frombuffer(v, dtype="<f4") for v, in db.execute(
                    "SELECT floats FROM vectors ORDER BY i")])
            chunks, obj.lengths, obj.char_norms = [], [], []
            for raw, length, norm in db.execute("SELECT json,length,norm FROM chunks ORDER BY i"):
                chunks.append(Chunk(**json.loads(raw)))
                obj.lengths.append(length)
                obj.char_norms.append(norm)
            obj.chunks = tuple(chunks)
            obj.avg_len = sum(obj.lengths) / max(1,len(chunks))
            obj.word, obj.char = {}, {}
            for kind, key, counts in db.execute("SELECT kind,term,counts FROM postings"):
                postings = obj.word if kind == "word" else obj.char
                postings[key] = array("I", json.loads(counts))
            return obj
        finally:
            db.close()


def from_documents(path: Path, max_tokens=400, overlap=50):
    seen = set()
    for row in file_rows(path):
        if not isinstance(row, dict) or any(key in row for key in ("ground_truth", "question", "turn_id")):
            raise ValueError("expected a canonical document-only input")
        doc_id, text = row["doc_id"], row["raw_text"]
        if doc_id in seen or digest(text) != row["content_sha256"]:
            raise ValueError("duplicate document ID or text mismatch")
        seen.add(doc_id)
        meta = {k: row[k] for k in (*DOC_FIELDS,"revision","source_uri") if row.get(k) is not None}
        yield from chunk_document(Document(doc_id,text,meta), max_tokens, overlap)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    cmd = sub.add_parser("index")
    cmd.add_argument("--documents", required=True, type=Path)
    cmd.add_argument("--out", required=True, type=Path)
    cmd.add_argument("--max-tokens", type=int, default=400)
    cmd.add_argument("--overlap", type=int, default=50)
    cmd.add_argument("--dense-model", type=Path)
    cmd = sub.add_parser("query")
    cmd.add_argument("--index", required=True, type=Path)
    cmd.add_argument("--text", required=True)
    cmd.add_argument("--method", choices=METHODS, default="hybrid")
    cmd.add_argument("--k", type=int, default=10)
    cmd.add_argument("--dense-model", type=Path)
    a = p.parse_args()
    if a.action == "index":
        Index(from_documents(a.documents,a.max_tokens,a.overlap), a.dense_model).save(a.out)
    else:
        idx = Index.load(a.index, a.dense_model)
        for hit in idx.search(a.text, a.k, a.method):
            print(json.dumps({"chunk_id":hit.chunk.chunk_id,"doc_id":hit.chunk.doc_id,
                              "rank":hit.rank,"score":hit.score},ensure_ascii=False))


if __name__ == "__main__":
    main()
