"""Bounded evidence controller for an explicitly delimited Persian deadline grammar."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable

from .data import Chunk, normalize, parse_jalali
from .retrieval import Index

DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
TOPIC = re.compile(r"طرح\s*«([^»]+)»")
GROUP = re.compile(r"گروه\s*«([^»]+)»")
DATE = re.compile(r"(?<!\d)\d{4}[/-]\d{1,2}[/-]\d{1,2}(?!\d)")
DEADLINE = re.compile(
    r"(?:^|[.؛\n]\s*)(?:مهلت ثبت درخواست|فرصت تسلیم تقاضا)\s+"
    r"(\d+)\s+روز\s+(?:است|تعیین می[‌ ]شود)(?=\s*[.؛\n]|\s*$)"
)
METHODS = (
    "bm25_first", "rrf_first", "no_challenger", "flat", "no_temporal",
    "fixed_depth", "no_history", "proposed",
)


@dataclass(frozen=True)
class Query:
    case_id: str
    conversation_id: str
    turn_id: int
    question: str
    as_of_date: str | None = None
    scope: str | None = None


@dataclass(frozen=True)
class Exchange:
    conversation_id: str
    turn_id: int
    question: str
    predicted_answer: str | None


@dataclass(frozen=True)
class Frame:
    topic: str
    scope: str
    as_of: tuple[int, ...] | None
    contextual_query: str


@dataclass(frozen=True)
class Claim:
    days: int
    chunk_id: str
    raw_start: int
    raw_end: int


@dataclass
class Prediction:
    case_id: str
    method: str
    status: str = "ABSTAIN"
    days: int | None = None
    answer: str | None = None
    reason: str = ""
    citations: list[dict] = field(default_factory=list)
    searches: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    snapshots: list[dict] = field(default_factory=list)


def route(query: Query, history: Iterable[Exchange]) -> Frame | None:
    prior = sorted((x for x in history if x.conversation_id == query.conversation_id
                    and x.turn_id < query.turn_id), key=lambda x: x.turn_id, reverse=True)
    hit = TOPIC.search(query.question)
    if hit is None:
        for exchange in prior:
            hit = TOPIC.search(exchange.question) or TOPIC.search(exchange.predicted_answer or "")
            if hit:
                break
    if not hit:
        return None
    topic = hit.group(1)
    group = GROUP.search(query.question)
    scope = query.scope or (group.group(1) if group else "عادی")
    mentioned_date = DATE.search(query.question.translate(DIGITS))
    date = query.as_of_date or (mentioned_date.group() if mentioned_date else None)
    as_of = parse_jalali(date) if date else None
    if as_of is not None and len(as_of) != 3:
        raise ValueError("A complete Jalali as-of date is required")
    contextual_query = query.question if TOPIC.search(query.question) else f"طرح «{topic}» {query.question}"
    return Frame(topic, scope, as_of, contextual_query)


def extract_claims(frame: Frame, chunk: Chunk) -> list[Claim]:
    topics = {normalize(t) for t in TOPIC.findall(chunk.text)}
    if topics != {normalize(frame.topic)}:
        return []
    claims = []
    # Digit mapping is length-preserving. Search the raw string to preserve exact offsets.
    for hit in DEADLINE.finditer(chunk.text.translate(DIGITS)):
        claims.append(Claim(int(hit.group(1)), chunk.chunk_id,
                            chunk.raw_start + hit.start(1), chunk.raw_start + hit.end(1)))
    return claims


def applicability(chunk: Chunk, frame: Frame, temporal: bool) -> str:
    meta = chunk.metadata
    if not meta.get("provenance") or not meta.get("scope"):
        return "UNKNOWN_SCOPE"
    if meta["scope"] not in ("*", frame.scope):
        return "OUT_OF_SCOPE"
    if not temporal or meta.get("temporal") is False:
        return "APPLIES"
    if frame.as_of is None or meta.get("temporal") is not True:
        return "UNKNOWN_DATE"
    start, end = meta.get("effective_from"), meta.get("effective_to")
    bounds = [parse_jalali(v) if v else None for v in (start, end)]
    if any(bound and len(bound) != 3 for bound in bounds):
        return "UNKNOWN_DATE"
    lower, upper = bounds
    if lower and upper and upper < lower:
        raise ValueError("Invalid validity interval")
    if (lower and frame.as_of < lower) or (upper and frame.as_of > upper):
        return "OUT_OF_TIME"
    if not lower or (not upper and meta.get("end_kind") != "open"):
        return "UNKNOWN_DATE"
    return "APPLIES"


def verify(frame: Frame, evidence: dict[str, Chunk], proposer: Callable,
           temporal: bool, flat: bool) -> tuple[list[Claim], dict]:
    """Validate source slices before applying any cross-document relationship."""
    claims = []
    rejected = 0
    nodes = {}
    edges = []
    states = {}
    for chunk_id, chunk in evidence.items():
        eid = "e:" + chunk_id
        nodes[eid] = {"id": eid, "kind": "evidence", "doc_id": chunk.doc_id,
                      "raw_start": chunk.raw_start, "raw_end": chunk.raw_end}
        verified = set(extract_claims(frame, chunk))
        for claim in proposer(frame, chunk):
            if not isinstance(claim, Claim):
                raise ValueError("Malformed claim")
            if claim not in verified:
                rejected += 1
                continue
            if claim in claims:
                continue
            claims.append(claim)
            cid = f"c:{claim.days}"
            nodes[cid] = {"id": cid, "kind": "claim", "days": claim.days}
            edges.append({"source": cid, "target": eid, "relation": "CITES",
                          "raw_start": claim.raw_start, "raw_end": claim.raw_end})
            edges.append({"source": eid, "target": cid, "relation": "SUPPORTS_VALUE"})
            states[chunk_id] = applicability(chunk, frame, temporal)
    applicable = [claim for claim in claims if states[claim.chunk_id] == "APPLIES"]
    doc_to_claims: dict[str, list[Claim]] = {}
    for claim in applicable:
        doc_to_claims.setdefault(evidence[claim.chunk_id].doc_id, []).append(claim)
    superseded = set()
    for claim in applicable:
        chunk = evidence[claim.chunk_id]
        for target in chunk.metadata.get("supersedes", ()):
            if target in doc_to_claims:
                superseded.add(target)
                for older in doc_to_claims[target]:
                    edges.append({"source": "e:" + claim.chunk_id, "target": "e:" + older.chunk_id,
                                  "relation": "EXPLICIT_OVERRIDE"})
    if flat:
        winners = [claim for claim in applicable if evidence[claim.chunk_id].doc_id not in superseded]
    else:
        suppressed_nodes = {edge["target"] for edge in edges if edge["relation"] == "EXPLICIT_OVERRIDE"}
        supported_nodes = {edge["source"] for edge in edges if edge["relation"] == "SUPPORTS_VALUE"}
        winners = [claim for claim in applicable if "e:" + claim.chunk_id in supported_nodes - suppressed_nodes]
    for claim in winners:
        for rival in {candidate.days for candidate in winners if candidate.days != claim.days}:
            edges.append({"source": "e:" + claim.chunk_id, "target": f"c:{rival}",
                          "relation": "OPPOSES_VALUE"})
    unknown = any(state.startswith("UNKNOWN") for state in states.values())
    return winners, {"nodes": list(nodes.values()) if not flat else [],
                     "edges": edges if not flat else [], "applicability": states,
                     "candidate_claims": [asdict(c) for c in claims],
                     "rejected_proposals": rejected, "unknown": unknown,
                     "override_cycle": bool(applicable and not winners)}


def judge(winners: list[Claim], snapshot: dict, frame: Frame) -> tuple[str, dict]:
    values = {claim.days for claim in winners}
    features = {"unsupported": int(not winners),
                "disputed": int(len(values) > 1 or snapshot["override_cycle"]),
                "unknown_applicability": int(snapshot["unknown"]),
                "sensitive_context": int(frame.as_of is not None or frame.scope != "عادی")}
    linear = -3 + 3 * sum(features[k] for k in ("unsupported", "disputed", "unknown_applicability"))
    score = 1 / (1 + math.exp(-(linear + .25 * features["sensitive_context"])))
    threshold = .40 if features["sensitive_context"] else .50
    if snapshot["unknown"]:
        reason = "UNKNOWN_APPLICABILITY"
    elif features["disputed"]:
        reason = "CONFLICT"
    elif not winners:
        reason = "NO_SUPPORTED_CLAIM"
    elif score >= threshold:
        reason = "RISK_THRESHOLD"
    else:
        reason = "VERIFIED"
    return reason, {"features": features, "risk_score": score, "threshold": threshold}


class Engine:
    def __init__(self, index: Index, *, proposer: Callable = extract_claims,
                 initial_k: int = 1, challenge_k: int = 4, repair_k: int = 4, max_searches: int = 3):
        if min(initial_k, challenge_k, repair_k, max_searches) < 1:
            raise ValueError("Positive search limits required")
        self.index, self.proposer = index, proposer
        self.initial_k, self.challenge_k = initial_k, challenge_k
        self.repair_k, self.max_searches = repair_k, max_searches

    def run(self, query: Query, method: str = "proposed", history: Iterable[Exchange] = ()) -> Prediction:
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}")
        out = Prediction(query.case_id, method)
        try:
            self._run(out, query, () if method == "no_history" else history)
        except Exception as exc:
            out.status, out.reason = "ERROR", type(exc).__name__
            out.days, out.answer, out.citations = None, None, []
            out.decisions.append({"action": "ERROR", "reason": out.reason})
        return out

    def _run(self, out: Prediction, query: Query, history: Iterable[Exchange]) -> None:
        frame = route(query, history)
        if frame is None:
            out.reason = "MISSING_TOPIC"
            out.decisions.append({"action": "ABSTAIN", "reason": out.reason})
            return
        evidence: dict[str, Chunk] = {}
        method = out.method

        def search(stage: str, text: str, k: int, target: list[int]) -> None:
            if len(out.searches) >= self.max_searches:
                raise RuntimeError("Search budget exceeded")
            arm = "bm25" if method == "bm25_first" else "hybrid"
            entry = {"stage": stage, "query": text, "target_claim_ids": [f"c:{n}" for n in target],
                     "hits": [], "arm": arm, "k": k}
            out.searches.append(entry)
            for hit in self.index.search(text, k=k, method=arm):
                c = hit.chunk
                entry["hits"].append({"chunk_id": c.chunk_id, "doc_id": c.doc_id, "rank": hit.rank,
                                      "score": hit.score, "new": c.chunk_id not in evidence})
                evidence[c.chunk_id] = c

        search("initial", frame.contextual_query, self.initial_k, [])
        flat = method == "flat"
        temporal = method != "no_temporal"
        def assess():
            winners, snap = verify(frame, evidence, self.proposer, temporal, flat)
            out.snapshots.append(snap)
            return winners, snap
        winners, snap = assess()
        if method in ("bm25_first", "rrf_first"):
            candidates = snap["candidate_claims"]
            if candidates:
                self._answer(out, frame, [Claim(**candidates[0])], evidence, "FIRST_EXTRACT")
            else:
                out.reason = "NO_EXTRACT"
                out.decisions.append({"action": "ABSTAIN", "reason": out.reason})
            return
        values = sorted({c["days"] for c in snap["candidate_claims"]})
        if values and method != "no_challenger":
            if len(out.searches) >= self.max_searches:
                out.reason = "BUDGET_BEFORE_CHALLENGE"
                out.decisions.append({"action": "ABSTAIN", "reason": out.reason})
                return
            challenge = f"طرح «{frame.topic}» {frame.topic} تبصره استثنا اصلاحیه تعارض گروه {frame.scope}"
            out.decisions.append({"action": "RETRIEVE_MORE", "reason": "COUNTERSEARCH"})
            search("challenge", challenge, self.challenge_k, values)
            winners, snap = assess()
        reason, info = judge(winners, snap, frame)
        if (reason != "VERIFIED" or method == "fixed_depth") and len(out.searches) < self.max_searches:
            out.decisions.append({"action": "RETRIEVE_MORE", "reason": reason if reason != "VERIFIED"
                                  else "FIXED_DEPTH", **info})
            repair = f"{frame.topic} {frame.topic} مهلت ثبت درخواست فرصت تسلیم تقاضا گروه {frame.scope}"
            search("repair", repair, self.repair_k, sorted({c["days"] for c in snap["candidate_claims"]}))
            winners, snap = assess()
            reason, info = judge(winners, snap, frame)
            # A claim first found by repair still needs the independent challenger.
            if not values and winners and method != "no_challenger":
                if len(out.searches) >= self.max_searches:
                    out.reason = "BUDGET_BEFORE_CHALLENGE"
                    out.decisions.append({"action": "ABSTAIN", "reason": out.reason, **info})
                    return
                out.decisions.append({"action": "RETRIEVE_MORE", "reason": "COUNTERSEARCH", **info})
                search("challenge", f"طرح «{frame.topic}» {frame.topic} تبصره استثنا اصلاحیه تعارض گروه {frame.scope}",
                       self.challenge_k, sorted({c.days for c in winners}))
                winners, snap = assess()
                reason, info = judge(winners, snap, frame)
        if reason == "VERIFIED":
            self._answer(out, frame, winners, evidence, reason, info)
        else:
            out.reason = reason
            out.decisions.append({"action": "ABSTAIN", "reason": reason, **info})

    @staticmethod
    def _answer(out, frame, claims, evidence, reason, info=None):
        if not claims or len({c.days for c in claims}) != 1:
            raise ValueError("Final output must have one verified day count")
        for c in claims:
            if c not in extract_claims(frame, evidence[c.chunk_id]):
                raise ValueError("Final citation failed source verification")
        out.status, out.reason, out.days = "ANSWER", reason, claims[0].days
        out.answer = f"مهلت ثبت درخواست در طرح «{frame.topic}» {out.days} روز است."
        out.citations = [dict(asdict(c), doc_id=evidence[c.chunk_id].doc_id) for c in claims]
        out.decisions.append({"action": "ANSWER", "reason": reason, **(info or {})})
