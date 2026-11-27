"""Opt-in terminal guard for explicit overrides whose replacement value is unreadable."""
from __future__ import annotations

from typing import Iterable

from .data import Chunk, normalize
from .pipeline import TOPIC, Claim, Engine, Exchange, Frame, Prediction, Query, applicability

METHOD = "unreadable_override_guard"
REASON = "UNREADABLE_OVERRIDE"


class GuardedEngine(Engine):
    """Preserve the original retrieval schedule and veto individual answers at emission."""

    def run(self, query: Query, history: Iterable[Exchange] = ()) -> Prediction:
        result = super().run(query, method="proposed", history=history)
        result.method = METHOD
        return result

    @staticmethod
    def _answer(out: Prediction, frame: Frame, claims: list[Claim], evidence: dict[str, Chunk],
                reason: str, info: dict | None = None) -> None:
        winning_docs = {evidence[c.chunk_id].doc_id for c in claims}
        readable_docs = {
            evidence[c["chunk_id"]].doc_id for c in out.snapshots[-1]["candidate_claims"]
        }
        topic = normalize(frame.topic)
        blockers = []
        for chunk in evidence.values():
            if chunk.doc_id in readable_docs:
                continue
            targets = chunk.metadata.get("supersedes", ())
            if not isinstance(targets, (list, tuple)) or not all(isinstance(t, str) for t in targets):
                raise ValueError("An explicit override requires a sequence of document IDs")
            matched = sorted(winning_docs.intersection(targets))
            if not matched or {normalize(t) for t in TOPIC.findall(chunk.text)} != {topic}:
                continue
            state = applicability(chunk, frame, temporal=True)
            if state in ("OUT_OF_SCOPE", "OUT_OF_TIME"):
                continue
            blockers.append({"chunk_id": chunk.chunk_id, "doc_id":chunk.doc_id,
                             "targets":matched, "applicability":state})
        if blockers:
            out.reason = REASON
            out.decisions.append({"action":"ABSTAIN", "reason":REASON,
                                  "overrides":blockers, **(info or {})})
        else:
            Engine._answer(out, frame, claims, evidence, reason, info)
