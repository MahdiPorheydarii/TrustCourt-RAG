"""Cache cited public texts for a private, reproducible overlap audit."""
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits/similarity"
CACHE = ROOT / ".private/references"

def fetch(entry):
    name, url = entry
    pdf = "/pdf/" in url or url.endswith(".pdf")
    raw = CACHE / (name + (".pdf" if pdf else ".html"))
    if not raw.exists():
        temp = raw.with_suffix(".part")
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "120",
                        "-o", str(temp), url], check=True)
        temp.replace(raw)
    if pdf:
        if not raw.read_bytes().startswith(b"%PDF"):
            raise ValueError(f"Unexpected response for {name}")
        result = subprocess.run(["pdftotext", "-nopgbrk", str(raw), "-"],
                                capture_output=True, check=True)
        body = result.stdout.decode()
    elif "api.crossref.org" in url:
        record = json.loads(raw.read_bytes())["message"]
        body = " ".join(record["title"]) + " " + BeautifulSoup(record["abstract"], "html.parser").get_text(" ", strip=True)
    else:
        soup = BeautifulSoup(raw.read_bytes(), "html.parser")
        article = soup.select_one(".dataset-card") or soup.select_one("main") or soup
        body = article.get_text(" ", strip=True)
    dest = CACHE / (name + ".txt")
    dest.write_text(body)
    return {"id": name, "url": url, "kind": "pdf_full_text" if pdf else ("public_card" if name.endswith("-card") else "publisher_deposited_abstract"),
            "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "text_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            "extracted_characters": len(body)}

if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    urls = json.loads((OUT / "sources.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(fetch, urls.items()))
    (OUT / "sources_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    for record in records:
        print(record["id"], record["extracted_characters"])
