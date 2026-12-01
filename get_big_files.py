"""Download the big files (satellite images, trained models...) from this repo's GitHub Release
and put each one in the right folder.

    python get_big_files.py            -> everything (about 8 GB)
    python get_big_files.py models     -> only files whose path contains "models"

Files you already have (same size) are skipped, so you can stop and re-run it any time."""
import json, sys, urllib.request, zipfile
from pathlib import Path

REPO = "BhasinSaksham/cutoff-flood-assam"
TAG = "big-files-v1"
ROOT = Path(__file__).resolve().parent
files = json.loads((ROOT / "big_files_manifest.json").read_text())
words = sys.argv[1:]
if words:
    files = [f for f in files if any(w in f["path"] for w in words)]
print(f"{len(files)} files, {sum(f['bytes'] for f in files) / 2**30:.1f} GB")

for i, f in enumerate(files, 1):
    dest = ROOT / f["path"]
    if dest.exists() and dest.stat().st_size == f["bytes"]:
        print(f"[{i}/{len(files)}] already have {f['path']}"); continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{f['asset']}"
    print(f"[{i}/{len(files)}] downloading {f['path']} ({f['bytes'] / 2**20:.0f} MB) ...", flush=True)
    tmp = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    if dest.suffix == ".zip":                      # the benchmark dataset comes zipped
        with zipfile.ZipFile(dest) as z:
            z.extractall(ROOT)
        print("    unzipped")
print("done")
