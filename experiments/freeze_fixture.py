"""Write the finite controlled-grammar suite without executing any method."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SUITES = {
    "ordinary": ["بلوط", "بید", "کاج"],
    "exception": ["شمشاد", "اقاقیا", "نارون"],
    "dated": ["خرزهره", "یاس", "آویشن"],
    "collision": ["سنبل", "صنوبر", "ارغوان"],
    "unknown_end": ["نسترن", "نرگس", "گلپر"],
    "missing_rule": ["اطلسی", "مینا", "رازقی"],
    "paraphrased_exception": ["نسرین", "سوسن", "لاله"],
    "scoped_only": ["پونه", "زرشک", "ختمی"],
}
PERSIAN = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def encode(x):
    return (json.dumps(x, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def freeze(dest: Path):
    rng = random.Random(42)
    docs, inputs, labels = [], [], []
    for kind, topics in SUITES.items():
        for rep, topic in enumerate(topics):
            cid = f"p{len(inputs)//2+1:02}"
            a, b, c = rng.sample(range(3, 31), 3)
            def add(suffix, text, scope="*", **extra):
                rid = cid + "-" + suffix
                meta = {"scope": scope, "temporal": False,
                        "provenance": "synthetic-authored:" + rid, **extra}
                docs.append(dict(doc_id=rid, raw_text=f"طرح «{topic}». {text}", metadata=meta))
                return rid
            def rule(n):
                digits = str(n).translate(PERSIAN)
                return (f"مهلت ثبت درخواست {digits} روز است." if rep != 1 else
                        f"فرصت تسلیم تقاضا {digits} روز تعیین می‌شود.")
            q1 = f"در طرح «{topic}» مهلت ثبت درخواست برای گروه «عادی» چند روز است؟"
            q2 = "برای گروه «مهمان» چطور؟"
            if kind == "ordinary":
                add("a", rule(a))
                expected = (a, a)
            elif kind == "exception":
                base = add("a", rule(a))
                add("b", f"تبصره استثنا برای گروه مهمان؛ {rule(b)}", "مهمان", supersedes=[base])
                expected = (a, b)
            elif kind in {"dated", "unknown_end"}:
                add("a", rule(a), temporal=True, effective_from="1400/01/01", effective_to="1401/12/29",
                    end_kind="closed")
                add("b", f"اصلاحیه؛ {rule(b)}", temporal=True, effective_from="1402/01/01",
                    effective_to=None, end_kind="open" if kind == "dated" else "unknown")
                q1 = f"در طرح «{topic}» مهلت ثبت درخواست در تاریخ ۱۴۰۱/۰۶/۰۱ چند روز است؟"
                q2 = "در تاریخ ۱۴۰۲/۰۶/۰۱ چطور؟"
                expected = (a, b if kind == "dated" else None)
            elif kind == "collision":
                base = add("a", rule(a))
                add("b", f"تبصره استثنا برای گروه مهمان؛ {rule(b)}", "مهمان", supersedes=[base])
                add("c", f"تبصره موازی برای گروه مهمان؛ {rule(c)}", "مهمان", supersedes=[base])
                expected = (a, None)
            elif kind == "missing_rule":
                add("a", f"زمان بررسی پرونده {str(a).translate(PERSIAN)} روز است.")
                expected = (None, None)
            elif kind == "paraphrased_exception":
                base = add("a", rule(a))
                add("b", f"تبصره استثنا برای گروه مهمان؛ برای ثبت درخواست تا {str(b).translate(PERSIAN)} روز فرصت دارید.",
                    "مهمان", supersedes=[base])
                expected = (a, b)
            elif kind == "scoped_only":
                add("a", f"دستور ویژه برای گروه مهمان؛ {rule(b)}", "مهمان")
                expected = (None, b)
            for i, (question, answer) in enumerate(zip((q1, q2), expected), 1):
                case = f"{cid}-{i}"
                inputs.append(dict(case_id=case, conversation_id=cid, turn_id=i, question=question))
                labels.append(dict(case_id=case, family=cid, mechanism=kind,
                                   expected_status="ANSWER" if answer is not None else "ABSTAIN",
                                   expected_days=answer))
    config = dict(seed=42, initial_k=1, challenge_k=4, repair_k=4, max_searches=3,
                  design="finite diagnostic; no development/test optimization",
                  units="8 authored mechanisms with three named instantiations, two consecutive turns each",
                  primary_endpoint="correct decision over all turns; includes correct abstention",
                  paired_uncertainty="descriptive paired percentile bootstrap over eight complete mechanisms; 2000 draws",
                  primary_comparison="proposed minus no_challenger on decision agreement",
                  methods=["bm25_first", "rrf_first", "no_challenger", "flat", "no_temporal",
                           "fixed_depth", "no_history", "proposed"])
    dest.mkdir(parents=True, exist_ok=True)
    outputs = {f"{name}.json": encode(value) for name, value in (
        ("documents", docs), ("inputs", inputs), ("labels", labels), ("config", config))}
    outputs["freeze.json"] = encode({key: hashlib.sha256(buf).hexdigest() for key, buf in outputs.items()})
    for name, data in outputs.items():
        path = dest / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite a different frozen artifact: {path}")
        path.write_bytes(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("evidence/experiment/frozen"))
    freeze(p.parse_args().dest)
