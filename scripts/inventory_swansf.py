"""Inventory the SWAN-SF dataset on Harvard Dataverse (metadata only, no download)."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import requests

DOI = "doi:10.7910/DVN/EBCFKM"
URL = "https://dataverse.harvard.edu/api/datasets/:persistentId/"
HEADERS = {"User-Agent": "swx-flare-forecast/0.1 (student research project)"}
OUT = Path("data/external/swansf_metadata.json")
MAX_LISTED = 80

resp = requests.get(URL, params={"persistentId": DOI}, headers=HEADERS, timeout=30)
resp.raise_for_status()
payload = resp.json()

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

version = payload["data"]["latestVersion"]
fields = version["metadataBlocks"]["citation"]["fields"]
title = next((f["value"] for f in fields if f["typeName"] == "title"), "<no title>")

print("TITLE:", title)
print("VERSION:", version.get("versionNumber"), version.get("versionMinorNumber"))
print("RELEASED:", version.get("releaseTime"))
print("LICENSE:", json.dumps(version.get("license"), default=str))
print("TERMS OF USE:", str(version.get("termsOfUse", "<none>"))[:500])
print("TERMS OF ACCESS:", str(version.get("termsOfAccess", "<none>"))[:300])

files = version["files"]
count_by_ext = Counter()
size_by_ext = defaultdict(int)
total = 0
for f in files:
    df = f["dataFile"]
    ext = Path(df["filename"]).suffix.lower() or "<none>"
    size = df.get("filesize", 0)
    count_by_ext[ext] += 1
    size_by_ext[ext] += size
    total += size

print(f"\nTOTAL: {total / 1e9:.2f} GB in {len(files)} files")
for ext, n in count_by_ext.most_common():
    print(f"  {ext:10} {n:6} files  {size_by_ext[ext] / 1e6:10.1f} MB")

print(f"\nFILES (first {MAX_LISTED} of {len(files)}):")
for f in files[:MAX_LISTED]:
    df = f["dataFile"]
    size = df.get("filesize", 0)
    name = f"{f.get('directoryLabel', '')}/{df['filename']}"
    flag = " RESTRICTED" if f.get("restricted") else ""
    print(f"{df['id']:>10}  {size / 1e6:10.1f} MB  {df.get('contentType', '?'):28} {name}{flag}")

print(f"\nRaw metadata saved to {OUT}")
