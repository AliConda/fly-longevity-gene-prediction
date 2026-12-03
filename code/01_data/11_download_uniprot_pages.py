"""Download every fly (taxid 7227) UniProt entry via the EBI Proteins API
(rest.uniprot.org is blocked from the cloud machine; this API serves the same UniProt data).
Saves raw JSON pages, gzipped and untouched, to data/raw/uniprot/ebi_proteins_api_pages/.
Usage: python 11_download_uniprot_pages.py <project root>"""
import sys, gzip, time, requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else r"F:\Fly Longevity Gene Prediction")
OUT = ROOT / "data" / "raw" / "uniprot" / "ebi_proteins_api_pages"
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://www.ebi.ac.uk/proteins/api/proteins?offset={}&size=100&taxid=7227"
total = int(requests.get(URL.format(0), headers={"Accept": "application/json"}, timeout=120)
            .headers["x-pagination-totalrecords"])
def get(off):
    f = OUT / f"offset_{off:06d}.json.gz"
    if f.exists(): return
    for a in range(6):
        try:
            r = requests.get(URL.format(off), headers={"Accept": "application/json"}, timeout=300)
            r.raise_for_status()
            tmp = f.with_suffix(".tmp"); tmp.write_bytes(gzip.compress(r.content)); tmp.rename(f); return
        except Exception as e:
            time.sleep(5 * (a + 1))
    print("FAILED", off)
with ThreadPoolExecutor(4) as ex: list(ex.map(get, range(0, total, 100)))
print("total records", total, "pages", len(list(OUT.glob("*.json.gz"))))
