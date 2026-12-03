"""
e1_make_enzyme_labels.py  (TEST_Python, exp_02 sanity check)  - label every gene "enzyme or not"

Why: exp_01 found almost nothing for ageing. Before blaming the idea, check that the depth maps + network
can learn ANYTHING from shape. "Is this protein an enzyme?" is a question shape should partly answer.

Label (from FlyBase GO annotations, data/raw/flybase, read only):
  enzyme = 1  : the gene has a molecular-function annotation to "catalytic activity" (GO:0003824)
                or any term below it in the GO tree (e.g. kinase activity, hydrolase activity ...)
  enzyme = 0  : the gene HAS molecular-function annotations, but none of them is catalytic
  left out    : no molecular-function annotation at all, or only "function unknown" (GO:0003674) -> we don't know
"NOT" annotations are ignored.

Output: exp_02_enzyme_sanity/results/enzyme_labels.csv  (gene_id, enzyme, n_function_terms)
Run:
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_02_enzyme_sanity/code/e1_make_enzyme_labels.py"
"""
import gzip, csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[4]
FB = ROOT / "data" / "raw" / "flybase"
OUT = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_02_enzyme_sanity\results")   # copy in publication\python_code: points at the original folder
OUT.mkdir(parents=True, exist_ok=True)
CATALYTIC, ROOT_MF = "GO:0003824", "GO:0003674"

# 1. GO tree: child -> parents (is_a only, molecular function stays inside molecular function)
parents, cur = defaultdict(set), None
with gzip.open(FB / "go-basic.obo.gz", "rt") as f:
    for line in f:
        line = line.strip()
        if line == "[Term]": cur = None
        elif line.startswith("id: GO:"): cur = line[4:]
        elif line.startswith("is_a: GO:") and cur: parents[cur].add(line[6:16])

def ancestors(t, memo={}):
    if t not in memo:
        a = set()
        for p in parents.get(t, ()):
            a |= {p} | ancestors(p)
        memo[t] = a
    return memo[t]

# 2. each gene's molecular-function terms
mf = defaultdict(set)
with gzip.open(FB / "gene_association.fb.gz", "rt") as f:
    for line in f:
        if line.startswith("!"): continue
        p = line.rstrip("\n").split("\t")
        if len(p) > 8 and p[8] == "F" and "NOT" not in p[3] and p[4] != ROOT_MF:
            mf[p[1]].add(p[4])

# 3. label the main-project genes
genes = [r["gene_id"] for r in csv.DictReader(open(ROOT / "Experiments" / "shared" / "data" / "split.csv", newline=""))]
rows = []
for g in genes:
    terms = mf.get(g, set())
    if not terms: continue
    enz = int(any(t == CATALYTIC or CATALYTIC in ancestors(t) for t in terms))
    rows.append((g, enz, len(terms)))
with open(OUT / "enzyme_labels.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["gene_id", "enzyme", "n_function_terms"]); w.writerows(rows)
n1 = sum(r[1] for r in rows)
print(f"Main-project genes: {len(genes):,}. With a known molecular function: {len(rows):,} "
      f"(left out, function unknown: {len(genes) - len(rows):,})")
print(f"Enzymes: {n1:,} ({100 * n1 / len(rows):.0f}%)   Not enzymes: {len(rows) - n1:,}")
print("Saved", OUT / "enzyme_labels.csv")
