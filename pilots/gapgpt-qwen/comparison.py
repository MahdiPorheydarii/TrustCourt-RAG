"""Prospectively freeze and run the matched hosted comparison on three fictional conversations."""
import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import direct
import pilot
from trustcourt.benchmark import make_manifest, read_questions, run_pilot
from trustcourt.provider import QwenProvider
from trustcourt.retrieval import Index

MODEL = "qwen3.8-flash"
PUBLIC = pilot.HERE / "comparison"
WORK = pilot.WORK / "comparison"
QUESTIONS = WORK / "questions.jsonl"
CONVERSATIONS = ("p19", "p04", "p10")


@dataclass(frozen=True, init=False)
class ComparisonLimits:
    max_calls: int = 20
    min_interval_s: float = 5.
    max_input: int = 4096
    max_output: int = 8192
    max_generated: int = 65536
    timeout_s: float = 150.


def wire_messages(messages):
    """Replace opaque chunk digests with short per-request aliases, without changing excerpt text."""
    item = json.loads(messages[-1]["content"])
    original = item["evidence"]
    aliases = {key: f"S{i}" for i, key in enumerate(original, 1)}
    item["evidence"] = {aliases[key]: value for key, value in original.items()}
    for claim in item.get("draft", []):
        claim["citations"] = [aliases[key] for key in claim["citations"]]
    return [*messages[:-1], {**messages[-1], "content": json.dumps(item, ensure_ascii=False, separators=(",",":"))}], {v:k for k,v in aliases.items()}


def restore_references(content, reverse):
    try:
        obj = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(obj,dict):
        return content
    for claim in obj.get("claims", []) if isinstance(obj.get("claims"),list) else []:
        if isinstance(claim,dict) and isinstance(claim.get("citations"),list):
            claim["citations"] = [reverse.get(k,k) if isinstance(k,str) else k for k in claim["citations"]]
    for review in obj.get("reviews", []) if isinstance(obj.get("reviews"),list) else []:
        if isinstance(review,dict) and isinstance(review.get("citation"),str):
            review["citation"] = reverse.get(review["citation"],review["citation"])
    return json.dumps(obj,ensure_ascii=False)


def plan():
    pilot.prepare_inputs()
    WORK.mkdir(parents=True,mode=0o700,exist_ok=True)
    source = json.loads((pilot.FIXTURE/"inputs.json").read_text())
    rows = [{**row,"turn_id":row["turn_id"]-1,"split":"fictional_comparison"} for row in source
            if row["conversation_id"] in CONVERSATIONS]
    encoded = "".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows)
    if QUESTIONS.exists() and QUESTIONS.read_text()!=encoded:
        raise ValueError("Existing questions differ")
    if not QUESTIONS.exists():
        QUESTIONS.write_text(encoded)
    cases = read_questions(QUESTIONS,"fictional_comparison",3)
    cases.sort(key=lambda r:(CONVERSATIONS.index(r["conversation_id"]),r["turn_id"]))
    manifest=make_manifest(cases,question_file=QUESTIONS,index=pilot.INDEX,methods=pilot.METHODS,model=MODEL,
                           revision="GapGPT hosted alias; weight revision undisclosed",split="fictional_comparison")
    manifest.update(prior_freeze_sha256=pilot.digest(pilot.FREEZE),runner_sha256=pilot.digest(Path(__file__)),
                    transport_sha256=pilot.digest(Path(direct.__file__)),limits=asdict(ComparisonLimits()),
                    approved_max_calls=20,input_count_policy=pilot.COUNT_POLICY,base_url=direct.BASE,
                    enable_thinking=False,temperature=0,response_format={"type":"json_object"},
                    citation_labels="Short per-request aliases restored to original chunk IDs",
                    selection="p19 previously tested; first numbered explicit-exception and competing-rule conversations p04 and p10")
    return cases,manifest


def transport(url,key,payload,timeout):
    messages,reverse=wire_messages(payload["messages"])
    wire={**payload,"messages":messages,"response_format":{"type":"json_object"},"enable_thinking":False}
    result=direct.complete(url,key,wire,timeout,log_dir=WORK)
    if result.status==200 and isinstance(result.payload,dict):
        for choice in result.payload.get("choices",[]):
            msg=choice.get("message",{})
            if isinstance(msg.get("content"),str):
                msg["content"]=restore_references(msg["content"],reverse)
    return result


def main(key=None,resume=False):
    cases,manifest=plan()
    PUBLIC.mkdir(exist_ok=True)
    frozen=PUBLIC/"freeze.json"
    if not frozen.exists() and key is None:
        with frozen.open("x") as stream:stream.write(json.dumps(manifest,indent=2)+"\n")
    if json.loads(frozen.read_text())!=manifest:
        raise ValueError("Frozen configuration mismatch")
    if key is None:
        return manifest
    provider=QwenProvider(WORK,model=MODEL,base_url=direct.BASE,api_key=key,limits=ComparisonLimits(),
                          count_input=lambda m:pilot.count_input(wire_messages(m)[0]),
                          tokenizer_id=pilot.COUNT_POLICY,transport=transport)
    try:
        return run_pilot(WORK,manifest,cases,Index.load(pilot.INDEX),provider,resume=resume)
    finally:
        provider.export_usage(WORK/"provider_usage.csv", WORK.name)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live",action="store_true")
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    print(json.dumps(main(os.environ["GAPGPT_API_KEY"] if args.live else None,args.resume),indent=2))
