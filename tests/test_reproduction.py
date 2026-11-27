from pathlib import Path

import pytest

from scripts.reproduce import compare_files, data_paths


def test_reproduction_rejects_omitted_and_unexpected_outputs(tmp_path):
    original, rebuilt = (tmp_path / name for name in ("expected", "observed"))
    for directory in (original, rebuilt):
        (directory / "results").mkdir(parents=True)
    for source, name in ((original, "expected.csv"), (rebuilt, "extra.csv")):
        (source / "results" / name).write_text("value\n1\n")
    with pytest.raises(ValueError, match="expected.csv.*extra.csv"):
        compare_files(original, rebuilt, data_paths(original, "results"), data_paths(rebuilt, "results"))


def test_reproduction_identifies_changed_contents(tmp_path):
    path = Path("results/day.json")
    original, rebuilt = (tmp_path / name for name in ("expected", "observed"))
    for folder, value in ((original, 12), (rebuilt, 15)):
        (folder / path).parent.mkdir(parents=True)
        (folder / path).write_text(str(value))
    [row] = compare_files(original, rebuilt, {path}, {path})
    assert row["path"] == "results/day.json"
    assert not row["identical"]
    assert row["expected_sha256"] != row["observed_sha256"]
