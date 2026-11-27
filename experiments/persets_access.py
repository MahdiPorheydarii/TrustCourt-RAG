"""Download, size-check and hash the 13 public PerSets JSONL shards at a pinned revision."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "PerSets/iran-legal-persian-qa"
REV = "1ad57d1ed7d10a45f83d5ce09f9c64bd4f86dcd7"
RAW = ROOT / ".private/persets" / REV
MANIFEST = ROOT / "evidence/persets/source.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire():
    info = json.loads(urlopen(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true",
                              timeout=45).read())
    if info["sha"] != REV or info["gated"] or info["private"]:
        raise ValueError("Unexpected revision or access mode")
    shards = [{"name": row["rfilename"], "bytes": row["size"], "sha256": row["lfs"]["sha256"]}
              for row in info["siblings"] if row["rfilename"].endswith(".jsonl")]
    if {s["name"] for s in shards} != {f"train_{i}.jsonl" for i in range(1, 14)}:
        raise ValueError("Unexpected shard inventory")
    shards.sort(key=lambda row: int(row["name"][6:-6]))
    RAW.mkdir(parents=True, exist_ok=True, mode=0o700)
    if shutil.disk_usage(RAW).free < sum(s["bytes"] for s in shards if not (RAW/s["name"]).exists()):
        raise OSError("Insufficient disk space for pinned shards")

    def fetch(shard):
        dest = RAW / shard["name"]
        if dest.exists() and dest.stat().st_size == shard["bytes"] and sha(dest) == shard["sha256"]:
            return
        pending = dest.with_suffix(".jsonl.part")
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{dest.name}?download=true"
        for attempt in range(4):
            if pending.exists() and pending.stat().st_size == shard["bytes"]:
                if sha(pending) == shard["sha256"]:
                    pending.replace(dest)
                    print(f"Verified {dest.name}", flush=True)
                    return
                pending.unlink()
            command = ["curl", "--fail", "--silent", "--show-error", "--location", "--continue-at", "-",
                       "--max-time", "900", "--speed-limit", "1024", "--speed-time", "90",
                       "--output", str(pending), url]
            result = subprocess.run(command)
            if result.returncode == 0 and pending.stat().st_size == shard["bytes"] and sha(pending) == shard["sha256"]:
                pending.replace(dest)
                print(f"Verified {dest.name}", flush=True)
                return
            time.sleep(attempt + 1)
        raise ValueError(f"Could not retrieve the verified bytes for {dest.name}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, shards))
    source = {"repo": REPO, "revision": REV, "private": info["private"], "gated": info["gated"],
              "card_metadata_license": info["cardData"]["license"], "card_prose_license": "CC0",
              "shards": shards}
    MANIFEST.parent.mkdir(exist_ok=True, parents=True)
    MANIFEST.write_text(json.dumps(source, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    acquire()
