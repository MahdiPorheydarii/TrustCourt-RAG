"""Replay the controlled studies and score the archived hosted pilot in a fresh offline environment."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "experiments.run_fixture": "evidence/experiment/results",
    "experiments.run_matched": "evidence/experiment/matched",
    "experiments.equal_budget": "evidence/matched",
    "experiments.run_language": "evidence/language/results",
    "experiments.run_override_guard": "evidence/override_guard",
    "experiments.run_override_panel": "evidence/override-panel/results",
    "experiments.citation_audit": "evidence/citation_audit/results",
    "experiments.retention_control": "evidence/retention_control",
    "experiments.query_attribution": "evidence/query_attribution/results",
    "experiments.name_sensitivity": "evidence/name_sensitivity/results",
}
PILOT = Path("pilots/gapgpt-qwen")
INPUTS = (
    "trustcourt", "experiments", "scripts", "tests", "requirements.txt",
    "evidence/persets/source.json",
    "evidence/persets/summary.json", "evidence/persets/scope_labels.csv",
    "evidence/persets/article_retrieval.json", "evidence/persets/consolidated_retrieval.json",
    "evidence/persets/consolidated_source.json",
    "evidence/experiment/frozen",
    "evidence/language/panel.json", "evidence/language/design.txt", "evidence/language/freeze.sha256",
    "evidence/override-panel/inputs.json", "evidence/override-panel/labels.json",
    "evidence/override-panel/freeze.json", "evidence/override-panel/protocol.md",
    "evidence/citation_audit/authority.csv",
    "evidence/query_attribution/freeze.json", "evidence/query_attribution/design.json",
    "evidence/query_attribution/protocol.md",
    "evidence/name_sensitivity/freeze.json", "evidence/name_sensitivity/protocol.md",
    "evidence/name_sensitivity/crosscheck.md", "evidence/name_sensitivity/crosscheck_freeze.json",
    PILOT / "comparison.py", PILOT / "pilot.py", PILOT / "direct.py",
    PILOT / "score_comparison.py", PILOT / "comparison/predictions.jsonl",
    PILOT / "score_p19.py", PILOT / "predictions.jsonl",
    PILOT / "freeze.json", "pilots/avalai-qwen/freeze.json",
    PILOT / "calibration/predictions.jsonl", PILOT / "calibration/freeze.json",
)
DATA_SUFFIXES = {".json", ".csv", ".jsonl"}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def data_paths(root, folder):
    return {p.relative_to(root) for p in (root / folder).rglob("*")
            if p.is_file() and p.suffix in DATA_SUFFIXES}


def compare_files(source, rebuilt, expected, observed):
    """Check both directions so a missing generated file cannot silently disappear."""
    if not expected or expected != observed:
        missing = sorted(str(p) for p in expected - observed)
        extra = sorted(str(p) for p in observed - expected)
        raise ValueError(f"Output inventory mismatch. Expected {len(expected)}, regenerated {len(observed)}. "
                         f"Missing {missing}. Extra {extra}.")
    rows = []
    for path in sorted(expected):
        before = digest(source / path)
        after = digest(rebuilt / path)
        rows.append({"path": path.as_posix(), "expected_sha256": before,
                     "observed_sha256": after, "identical": before == after})
    return rows


def copy_inputs(work):
    for relative in INPUTS:
        src = ROOT / relative
        dst = work / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.log", "*.pyc"))
        else:
            shutil.copy2(src, dst)


def fresh_run(work, output, persets_raw=None, authorities=None):
    commands = []
    comparisons = []
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLMS__", "HF_", "QWEN", "TRUSTCOURT_", "GAPGPT", "AVALAI", "OPENAI_"))}
    env.update({"PYTHONNOUSERSITE": "1", "MPLCONFIGDIR": str(work / "mpl"),
                "SOURCE_DATE_EPOCH": "1795780800", "UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never"})
    env.pop("PYTHONPATH", None)

    def execute(args):
        result = subprocess.run(list(map(str, args)), cwd=work, env=env, capture_output=True, text=True)
        log_args = [str(arg).replace(str(work), ".").replace(str(ROOT), "<project>") for arg in args]
        commands.append({"command": " ".join(log_args), "exit_code": result.returncode})
        if result.returncode:
            raise RuntimeError(f"Failed: {' '.join(log_args)}\n{result.stdout[-1800:]}{result.stderr[-1800:]}")
        return result.stdout

    report = {"status": "FAIL", "scope": "Controlled studies, hosted score replay, PerSets corpus analysis and statutory retrieval, from archived inputs",
              "python": platform.python_version(), "platform": platform.platform(),
              "persets_recounted_from_source": persets_raw is not None, "fresh_venv": True, "cached_dependencies_only": True, "external_model_calls_during_replay": 0,
              "frozen_dependencies": digest(ROOT / "requirements.txt"),
              "commands": commands, "file_comparisons": comparisons}
    try:
        copy_inputs(work)
        execute(["uv", "venv", "--python", sys.executable, work / ".venv"])
        python = work / ".venv/bin/python"
        execute(["uv", "pip", "sync", "--python", python, "requirements.txt"])

        for module, folder in RUNS.items():
            execute([python, "-m", module])
            comparisons.extend(compare_files(ROOT, work, data_paths(ROOT, folder), data_paths(work, folder)))

        for folder, scorer, options in ((PILOT, "score_p19.py", []), (PILOT / "calibration", "score_p19.py", ["--methods", "B2"]),
                                        (PILOT / "comparison", "score_comparison.py", [])):
            score_path = folder / "scores.json"
            scores = execute([python, PILOT / scorer, folder / "predictions.jsonl", *options])
            (work / score_path).write_text(scores, encoding="utf-8")
            comparisons.extend(compare_files(ROOT, work, {score_path}, {score_path}))

        if persets_raw is not None:
            summary = Path("evidence/persets/summary.json")
            (work / summary).unlink()
            packet = work / "private-question-packet.jsonl"
            execute([python, "-m", "experiments.persets_screen", "--raw", persets_raw,
                     "--out", work / summary.parent, "--private-packet", packet])
            with (work / "evidence/persets/scope_labels.csv").open() as stream:
                annotated_keys = [r["sample_key"] for r in csv.DictReader(stream)]
            sampled_keys = [json.loads(line)["sample_key"] for line in packet.read_text().splitlines()]
            if annotated_keys != sampled_keys or len(set(sampled_keys)) != 32:
                raise ValueError("Editorial labels differ from the deterministic question-only sample")
            report["persets_review_sample_keys_verified"] = len(sampled_keys)
            comparisons.extend(compare_files(ROOT, work, {summary}, {summary}))
            law_output = work / summary.parent
            for name in ("article_retrieval.json", "consolidated_retrieval.json"):
                (law_output / name).unlink()
            source_args = ["--raw", persets_raw, "--code-pdf", authorities / "ir024fa.pdf", "--out", law_output]
            execute([python, "-m", "experiments.persets_retrieval", *source_args])
            execute([python, "-m", "experiments.persets_consolidated", *source_args, "--html",
                     authorities / "civil-procedure.html", "--baseline", law_output / "article_ranks.csv"])
            rank_files = {summary.parent / name for name in ("article_ranks.csv", "consolidated_ranks.csv",
                         "article_retrieval.json", "consolidated_retrieval.json")}
            comparisons.extend(compare_files(ROOT, work, rank_files, rank_files))
            report["persets_statutory_rankings_replayed"] = True

        test_output = execute([python, "-m", "pytest", "-q", "tests"])
        (output / "tests.txt").write_text("Command: python -m pytest -q tests\nExit code: 0\n" + test_output)
        report["tests"] = test_output.strip().splitlines()[-1]
        report["files_compared"] = len(comparisons)
        if all(r["identical"] for r in comparisons):
            report["status"] = "PASS"
    finally:
        temp_path = output / "reproduction_report.tmp"
        temp_path.write_text(json.dumps(report, indent=2) + "\n")
        temp_path.replace(output / "reproduction_report.json")
    print(report["status"], report["tests"], f"{len(comparisons)} artifact checks")
    return report["status"] == "PASS"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproductions/latest")
    parser.add_argument("--offline", action="store_true", help="Use cached dependencies (default)")
    parser.add_argument("--persets-raw", type=Path, help="Independently recount the 13 verified private local JSONL shards")
    parser.add_argument("--persets-authorities", type=Path, default=ROOT / ".private/persets-authority",
                        help="Directory containing the hash-checked WIPO PDF and amended-code HTML")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trustcourt-repro-") as name:
        raise SystemExit(0 if fresh_run(Path(name), output, args.persets_raw.resolve() if args.persets_raw else None, args.persets_authorities.resolve()) else 1)
