"""Replay the fixed two-turn Qwen pilot. Preparation is local; live execution is explicit."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from trustcourt.benchmark import make_manifest, predict, read_questions, run_pilot
from trustcourt.data import Document, chunk_document
from trustcourt.provider import Limits, QwenProvider
from trustcourt.retrieval import Index

WORK = ROOT / ".private/avalai-20261127"
FIXTURE = ROOT / "evidence/experiment/frozen"
QUESTIONS = WORK / "runtime_questions.jsonl"
INDEX = WORK / "index.sqlite"
TOKENIZER = WORK / "tokenizer"
RUN = WORK / "run"
FREEZE = HERE / "freeze.json"
MODEL = "qwen3.6-27b"
REVISION = "AvalAI alias qwen3.6-27b; serving weight revision undisclosed"
TOKENIZER_REVISION = "1cda14dd71a3f47115850eb790f416f165da1cb5"
FILES = ("config.json", "chat_template.jinja", "tokenizer_config.json", "tokenizer.json")
METHODS = ("B2", "P_open")
SPLIT = "fictional_pilot"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build_inputs():
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    published = json.loads((FIXTURE / "freeze.json").read_text())
    for filename in ("inputs.json", "documents.json"):
        if sha(FIXTURE / filename) != published[filename]:
            raise ValueError("Synthetic source differs from the published fixture")
    records = json.loads((FIXTURE / "inputs.json").read_text())
    questions = [
        {**record, "turn_id": record["turn_id"] - 1, "split": SPLIT}
        for record in records if record["conversation_id"] == "p19"
    ]
    QUESTIONS.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                 for row in questions))
    docs = json.loads((FIXTURE / "documents.json").read_text())
    Index(chunk for row in docs for chunk in chunk_document(Document(**row))).save(INDEX)


def inputs():
    cases = read_questions(QUESTIONS, SPLIT, conversations=1)
    if [row["case_id"] for row in cases] != ["p19-1", "p19-2"]:
        raise ValueError("Expected the complete p19 conversation in order")
    manifest = make_manifest(cases, question_file=QUESTIONS, index=INDEX, methods=METHODS,
                             model=MODEL, revision=REVISION, split=SPLIT)
    manifest.update(approved_max_calls=8, input_policy="external-processing-authorized")
    return cases, manifest


def freeze_record(manifest):
    return {
        "protocol": "One fictional p19 conversation selected from the published reading-failure example.",
        "tokenizer": {"repository": "Qwen/Qwen3.6-27B", "revision": TOKENIZER_REVISION,
                      "sha256": {name: sha(TOKENIZER / name) for name in FILES}},
        "source_files": {name: sha(FIXTURE / name) for name in ("inputs.json", "documents.json")},
        "manifest": manifest,
    }


def verify_freeze(manifest):
    if json.loads(FREEZE.read_text()) != freeze_record(manifest):
        raise ValueError("Pilot inputs or tokenizer differ from the frozen record")


def local_token_check(cases):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True,
                                               trust_remote_code=False)
    index = Index.load(INDEX)
    counts = {}

    class LocalAbstention:
        def complete(self, messages, *, case_id):
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            counts[case_id] = len(tokens["input_ids"] if hasattr(tokens, "keys") else tokens)
            return '{"status":"ABSTAIN","claims":[]}'

    for method in METHODS:
        history = []
        for case in cases:
            result = predict(method, case, history, index, LocalAbstention())
            assert result["status"] == "ABSTAIN" and result["reason"] == "model_abstained"
            history.append([case["question"], "[ABSTAIN]"])
    return {"first_prompt_tokens_per_method": counts["p19-1"],
            "followup_draft_tokens_if_previous_turn_abstained": counts["p19-2"]}


def live(*, transport=None, resume=False):
    """Call only with approved hosted credentials. An injected transport uses the same ledger."""
    cases, manifest = inputs()
    verify_freeze(manifest)
    if os.environ.get("LLMS__CLASSIFIER__MODEL") != MODEL:
        raise ValueError("Requested model differs from the frozen plan")
    provider = QwenProvider.from_env(RUN, TOKENIZER, live=True, limits=Limits(max_calls=8),
                                     input_policy=manifest["input_policy"])
    if transport is not None:
        provider.transport = transport
    try:
        return run_pilot(RUN, manifest, cases, Index.load(INDEX), provider, resume=resume)
    finally:
        provider.export_usage(RUN / "provider_usage.csv", RUN.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        if args.live or args.resume:
            parser.error("Preparation is offline")
        build_inputs()
        cases, manifest = inputs()
        verify_freeze(manifest)
        print(json.dumps({"manifest": manifest, **local_token_check(cases)}, indent=2))
    else:
        if not args.live:
            parser.error("Live inference requires --live")
        summary = live(resume=args.resume)
        print(json.dumps(summary, indent=2))
        return 0 if summary["complete"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
