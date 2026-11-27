"""Two-call, 1,024-output-token calibration authorized after the original pilot stopped."""
import argparse
import json
import os
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import pilot
import direct
from trustcourt.benchmark import make_manifest, run_pilot
from trustcourt.provider import QwenProvider
from trustcourt.retrieval import Index

PUBLIC = Path(__file__).resolve().parent / "calibration"
WORK = pilot.WORK / "calibration"
MODEL = "qwen3.8-flash"


@dataclass(frozen=True, init=False)
class CalibrationLimits:
    max_calls: int = 2
    min_interval_s: float = 5.0
    max_input: int = 4096
    max_output: int = 1024
    max_generated: int = 2048
    timeout_s: float = 45.0


def plan():
    cases, original = pilot.plan(MODEL, direct.BASE)
    manifest = make_manifest(cases, question_file=pilot.QUESTIONS, index=pilot.INDEX, methods=["B2"],
                             model=MODEL, revision=original["operator_recorded_deployment_revision"],
                             split=pilot.SPLIT)
    manifest.update(base_url=direct.BASE, input_count_policy=pilot.COUNT_POLICY,
                    limits=asdict(CalibrationLimits()), prior_freeze_sha256=pilot.digest(pilot.FREEZE),
                    runner_sha256=pilot.digest(Path(__file__)), transport_sha256=pilot.digest(Path(direct.__file__)),
                    temperature=0, enable_thinking=False, stream=False, approved_max_calls=2,
                    selection="Same two turns in order, direct retrieval arm only. Calls include any retry.")
    return cases,manifest


def freeze():
    PUBLIC.mkdir(exist_ok=True)
    _, manifest = plan()
    path = PUBLIC / "freeze.json"
    if not path.exists():
        with path.open("x") as out:
            out.write(json.dumps(manifest,indent=2)+"\n")
    if json.loads(path.read_text()) != manifest:
        raise ValueError("Frozen calibration differs from the proposed run")


def run(key, *, resume=False):
    cases, manifest = plan()
    if json.loads((PUBLIC / "freeze.json").read_text()) != manifest:
        raise ValueError("Frozen calibration mismatch")
    send = partial(direct.complete,log_dir=WORK)

    def request(url, credential, payload, timeout):
        return send(url, credential, {**payload,"enable_thinking":False}, timeout)

    provider = QwenProvider(WORK, model=MODEL,base_url=direct.BASE,api_key=key,
                            tokenizer_id=pilot.COUNT_POLICY,count_input=pilot.count_input,
                            limits=CalibrationLimits(),transport=request)
    try:
        return run_pilot(WORK,manifest,cases,Index.load(pilot.INDEX),provider,resume=resume)
    finally:
        provider.export_usage(WORK / "provider_usage.csv",WORK.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if args.live:
        print(json.dumps(run(os.environ["GAPGPT_API_KEY"],resume=args.resume),indent=2))
    else:
        freeze()
