"""Freeze and run the two-turn GapGPT study using an explicitly supplied network transport."""
import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from trustcourt.benchmark import make_manifest, read_questions, run_pilot
from trustcourt.data import Document, chunk_document
from trustcourt.provider import Limits, QwenProvider
from trustcourt.retrieval import Index

WORK = ROOT / ".private/gapgpt-20261127"
RUN = WORK / "run"
QUESTIONS = WORK / "runtime_questions.jsonl"
INDEX = WORK / "index.sqlite"
FIXTURE = ROOT / "evidence/experiment/frozen"
REFERENCE = HERE.parent / "avalai-qwen/freeze.json"
FREEZE = HERE / "freeze.json"
LIMITS = Limits(max_calls=8)
SPLIT = "fictional_pilot"
METHODS = ["B2", "P_open"]
COUNT_POLICY = "UTF-8 byte estimate of message roles and content plus 32 per message and 128 per request"
BASE_URLS = {"https://api.gapgpt.app/v1", "https://api.gapapi.com/v1"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def count_input(messages):
    """Conservative estimate with chat framing margin. Hosted usage is recorded separately."""
    size = 128
    for message in messages:
        size += 32 + len(message["role"].encode("utf-8")) + len(message["content"].encode("utf-8"))
    return size


def prepare_inputs():
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    precedent = json.loads(REFERENCE.read_text())
    for name, expected in precedent["source_files"].items():
        if digest(FIXTURE / name) != expected:
            raise ValueError(f"Changed fictional source {name}")
    if not QUESTIONS.exists():
        rows = json.loads((FIXTURE / "inputs.json").read_text())
        selected = [{**r, "turn_id": r["turn_id"] - 1, "split": SPLIT}
                    for r in rows if r["conversation_id"] == "p19"]
        QUESTIONS.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                     for r in selected))
    if not INDEX.exists():
        docs = json.loads((FIXTURE / "documents.json").read_text())
        Index(c for doc in docs for c in chunk_document(Document(**doc))).save(INDEX)

    for path, key in ((QUESTIONS, "questions_sha256"), (INDEX, "index_sha256")):
        if digest(path) != precedent["manifest"][key]:
            raise ValueError(f"Prepared inputs differ from the earlier p19 pilot at {key}")


def plan(model, base_url):
    if base_url not in BASE_URLS:
        raise ValueError("Unrecognized GapGPT base URL")
    prepare_inputs()
    cases = read_questions(QUESTIONS, SPLIT, conversations=1)
    manifest = make_manifest(cases, question_file=QUESTIONS, index=INDEX, methods=METHODS,
                             model=model, revision="GapGPT hosted model alias, weight revision undisclosed",
                             split=SPLIT)
    if manifest["case_ids"] != ["p19-1", "p19-2"]:
        raise ValueError("Unexpected case selection")
    manifest.update(base_url=base_url, approved_max_calls=LIMITS.max_calls, limits=asdict(LIMITS),
                    input_policy="external-processing-authorized", input_count_policy=COUNT_POLICY,
                    enable_thinking=False, temperature=0, stream=False,
                    runner_sha256=digest(Path(__file__)))
    return cases, manifest


def freeze(model, base_url):
    _, manifest = plan(model, base_url)
    if FREEZE.exists():
        if json.loads(FREEZE.read_text()) != manifest:
            raise ValueError("An incompatible pilot specification is already frozen")
    else:
        with FREEZE.open("x") as stream:
            stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def run(model, api_key, transport, base_url, *, resume=False):
    """The caller supplies the authorized transport and an in-memory credential."""
    cases, manifest = plan(model, base_url)
    if not FREEZE.is_file() or json.loads(FREEZE.read_text()) != manifest:
        raise ValueError("Prepare and verify the frozen pilot specification first")
    if not callable(transport):
        raise ValueError("Provide the selected direct transport")

    def send(url, key, payload, timeout):
        return transport(url, key, {**payload, "enable_thinking": False}, timeout)

    provider = QwenProvider(RUN, model=model, base_url=base_url, api_key=api_key,
                            count_input=count_input, tokenizer_id=COUNT_POLICY,
                            limits=LIMITS, transport=send)
    try:
        return run_pilot(RUN, manifest, cases, Index.load(INDEX), provider, resume=resume)
    finally:
        provider.export_usage(RUN / "provider_usage.csv", RUN.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze the fictional p19 pilot without sending requests")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True, choices=sorted(BASE_URLS))
    args = parser.parse_args()
    print(json.dumps(freeze(args.model, args.base_url), ensure_ascii=False, indent=2))
