"""Download the daily ESSA feather files from Zenodo record 6379014 into
data/essa/.

Usage:
    python scripts/download_essa.py

Only the days in DAYS are downloaded: the 28 days of stage 1 and stage 2 (see
CLAUDE.md > Data). 09-04 is almost empty and 09-21 does not exist.
Files that already exist with the right size are skipped.
"""
from pathlib import Path

import requests

RECORD_URL = "https://zenodo.org/api/records/6379014"
DAYS = [f"202109{d:02d}" for d in range(1, 31) if d not in (4, 21)]
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "essa"


def download(url, path):
    # Write to a temporary name first, so a broken download never looks finished
    tmp = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.replace(path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = requests.get(RECORD_URL, timeout=60).json()["files"]
    wanted = {f"ESSA_{d}.feather" for d in DAYS}
    files = sorted((f for f in files if f["key"] in wanted), key=lambda f: f["key"])

    for f in files:
        name, size, url = f["key"], f["size"], f["links"]["self"]
        path = OUT_DIR / name
        if path.exists() and path.stat().st_size == size:
            print("have", name)
            continue
        print("get ", name, f"{size / 1e6:.0f} MB", flush=True)
        download(url, path)
        if path.stat().st_size != size:
            print("  SIZE MISMATCH, delete it and run again:", name)

    print("done")


if __name__ == "__main__":
    main()
