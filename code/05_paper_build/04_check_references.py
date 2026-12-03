"""Step 4. Check every reference against Crossref (title, journal, year, volume, pages, DOI).
Input: references.csv (key, query, doi). If doi is given it is looked up directly; otherwise Crossref search.
Output: references_checked.csv with what Crossref holds for each DOI, for manual comparison.
Run (needs internet):  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/04_check_references.py"
"""
import json, time, urllib.parse, urllib.request, urllib.error, csv, sys
from pathlib import Path
from common import PUB
SRC = PUB / "manuscript" / "references.csv"; OUT = PUB / "manuscript" / "references_checked.csv"
UA = {"User-Agent": "reference-checker/1.0 (python urllib)"}
def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1: raise
            time.sleep(5 * (i + 1))
rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
out = []
for r in rows:
    if r["query"] == "SKIP":
        out.append(dict(key=r["key"], doi="no DOI (checked by web search)")); continue
    try:
        if r["doi"]:
            m = get("https://api.crossref.org/works/" + urllib.parse.quote(r["doi"]))["message"]
        else:
            m = get("https://api.crossref.org/works?rows=1&query.bibliographic=" + urllib.parse.quote(r["query"]))["message"]["items"][0]
        au = m.get("author", [{}])
        out.append(dict(key=r["key"], doi=m.get("DOI"), title=(m.get("title") or [""])[0], journal=(m.get("container-title") or [""])[0],
                        short=(m.get("short-container-title") or [""])[0], year=(m.get("issued", {}).get("date-parts") or [[None]])[0][0],
                        volume=m.get("volume"), issue=m.get("issue"), page=m.get("page") or m.get("article-number"),
                        first_author=f"{au[0].get('family','')} {au[0].get('given','')}" if au else "", n_authors=len(au),
                        authors="; ".join(f"{a.get('family','')} {''.join(x[0] for x in a.get('given','').replace('-', ' ').split())}" for a in au[:7])))
    except Exception as e:
        out.append(dict(key=r["key"], doi="ERROR " + str(e)))
    time.sleep(1.5)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["key", "doi", "title", "journal", "short", "year", "volume", "issue", "page", "first_author", "n_authors", "authors"])
    w.writeheader(); w.writerows(out)
for o in out: print(o["key"], "|", o.get("doi"), "|", o.get("year"), "|", o.get("short") or o.get("journal"), o.get("volume"), o.get("page"), "|", (o.get("title") or "")[:90], "|", o.get("authors", "")[:80])
