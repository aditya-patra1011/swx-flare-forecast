"""Download SWAN-SF archives from Harvard Dataverse, verify MD5, summarize contents.

Usage:
    python scripts/download_swansf.py                   # addenda.tar.gz and SWAN.tar.gz
    python scripts/download_swansf.py addenda.tar.gz    # only the named archive(s)
"""

import hashlib
import json
import shutil
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import requests

META = Path("data/external/swansf_metadata.json")
DEST = Path("data/external/swansf")
ACCESS_URL = "https://dataverse.harvard.edu/api/access/datafile/{id}"
HEADERS = {"User-Agent": "swx-flare-forecast/0.1 (student research project)"}
DEFAULT_WANTED = ["addenda.tar.gz", "SWAN.tar.gz"]


def load_files() -> dict[str, dict]:
    payload = json.loads(META.read_text(encoding="utf-8"))
    files = payload["data"]["latestVersion"]["files"]
    return {f["dataFile"]["filename"]: f["dataFile"] for f in files}


def expected_md5(df: dict) -> str | None:
    if df.get("md5"):
        return df["md5"]
    checksum = df.get("checksum", {})
    if checksum.get("type", "").upper() == "MD5":
        return checksum.get("value")
    return None


def check_disk(path: Path, need_bytes: int) -> None:
    free = shutil.disk_usage(path).free
    if free < need_bytes:
        sys.exit(f"Not enough disk: need {need_bytes / 1e9:.1f} GB, have {free / 1e9:.1f} GB")


def download(df: dict, dest: Path) -> Path:
    final = dest / df["filename"]
    part = final.with_suffix(final.suffix + ".part")
    size = df["filesize"]
    if final.exists() and final.stat().st_size == size:
        print(f"{final.name}: already downloaded")
        return final

    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        part.replace(final)
        return final

    headers = dict(HEADERS)
    if have:
        headers["Range"] = f"bytes={have}-"
    url = ACCESS_URL.format(id=df["id"])
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        resumed = r.status_code == 206
        done = have if resumed else 0
        with part.open("ab" if resumed else "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                done += len(chunk)
                print(f"\r{final.name}: {done / 1e6:8.1f} / {size / 1e6:.1f} MB", end="")
    print()
    part.replace(final)
    return final


def download_with_retries(df: dict, dest: Path, attempts: int = 5) -> Path:
    transient = (
        requests.ConnectionError,
        requests.Timeout,
        requests.exceptions.ChunkedEncodingError,
    )
    for attempt in range(1, attempts + 1):
        try:
            return download(df, dest)
        except transient as exc:
            wait = min(60, 5 * 2**attempt)
            print(f"\nattempt {attempt}/{attempts} failed: {type(exc).__name__}; retry in {wait}s")
            time.sleep(wait)
    sys.exit(f"{df['filename']}: gave up after {attempts} attempts; re-run when connection is OK")


def md5sum(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def summarize_tar(path: Path, show: int = 15) -> None:
    exts: Counter[str] = Counter()
    total = 0
    names: list[str] = []
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            exts[Path(member.name).suffix.lower() or "<none>"] += 1
            total += member.size
            if len(names) < show:
                names.append(member.name)
    print(f"{path.name}: {sum(exts.values())} files, {total / 1e9:.2f} GB uncompressed")
    for ext, n in exts.most_common(8):
        print(f"  {ext:8} {n}")
    for name in names:
        print("   ", name)


def main() -> None:
    files = load_files()
    wanted = sys.argv[1:] or DEFAULT_WANTED
    missing = [n for n in wanted if n not in files]
    if missing:
        sys.exit(f"not in metadata: {missing}")
    DEST.mkdir(parents=True, exist_ok=True)
    check_disk(DEST, int(sum(files[n]["filesize"] for n in wanted) * 1.1))

    for name in wanted:
        df = files[name]
        path = download_with_retries(df, DEST)
        want, got = expected_md5(df), md5sum(path)
        if want is None:
            print(f"{name}: md5 {got} (no checksum in metadata, cannot verify)")
        elif want == got:
            print(f"{name}: md5 OK")
        else:
            sys.exit(f"{name}: checksum MISMATCH (expected {want}, got {got}); delete and retry")
        summarize_tar(path)


if __name__ == "__main__":
    main()
