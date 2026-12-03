r"""
3D SHAPE, STEP 1: download AlphaFold's predicted 3D structures for every fly protein.

AlphaFold (DeepMind/EMBL-EBI) has predicted the 3D shape of almost every protein. For the fly
reference proteome (UniProt UP000000803) they publish ONE archive (.tar) holding one file per
protein. We save it untouched in data\raw\alphafold\. Nothing is unpacked; step 2 reads straight
from the archive.

The script reads the EBI download folder, finds the fly archive (whatever the current version is,
v4, v6...), and downloads it with a progress line. It is a few GB, so expect 5-30 minutes.
If it stops half way, just run it again: it resumes.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/data/scripts/14_download_alphafold.py"
"""
import re, time, urllib.request
from pathlib import Path

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
OUT_DIR = ROOT / "data" / "raw" / "alphafold"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BASE = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"

listing = urllib.request.urlopen(BASE, timeout=60).read().decode("utf-8", "replace")
names = sorted(set(re.findall(r'(UP000000803_7227_DROME[^"\'<>\s]*\.tar)', listing)))
if not names:
    raise SystemExit("Could not find the fly archive in " + BASE + " - send Claude this message.")
name = names[-1]
url, out = BASE + name, OUT_DIR / name
part = out.with_suffix(".tar.part")
print("Archive:", name)

req = urllib.request.Request(url, method="HEAD")
total = int(urllib.request.urlopen(req, timeout=60).headers.get("Content-Length", 0))
print(f"Size: {total/1e9:.2f} GB")

if out.exists() and out.stat().st_size == total:
    print("Already downloaded:", out)
else:
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    t0, last = time.time(), 0
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
        done = have
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk); done += len(chunk)
            if time.time() - last > 5:
                last = time.time()
                speed = (done - have) / max(time.time() - t0, 1) / 1e6
                print(f"\r  {done/1e9:.2f} / {total/1e9:.2f} GB  ({speed:.1f} MB/s)", end="", flush=True)
    print()
    if part.stat().st_size != total:
        raise SystemExit("Download incomplete - run the script again to resume.")
    part.rename(out)
    print("Saved:", out)

(OUT_DIR / "SOURCE.txt").write_text(f"Downloaded from {url} on {time.strftime('%Y-%m-%d')}\n")
