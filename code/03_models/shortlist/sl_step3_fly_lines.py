"""
SHORTLIST, STEP 3: which fly lines already exist for each shortlisted gene (from FlyBase stock lists).

Inputs (untouched FlyBase downloads, release FB2026_03, in data\raw\flybase):
  stocks_FB2026_03.tsv.gz                         every public stock (Bloomington, Vienna/VDRC, Kyoto, NIG-Fly, FlyORF...)
  transgenic_construct_descriptions_fb_2026_03.tsv.gz   which construct belongs to which gene, and what it is
Counts per gene:
  RNAi            UAS-hairpin lines (TRiP, VDRC GD/KK, NIG) -> switch the gene DOWN
  overexpression  UAS-cDNA / ORF lines -> switch the gene UP
  mutant_or_insertion  classical mutants and transposon insertions in the gene
  CRISPR_guide    sgRNA lines (knockout or CRISPR activation, needs a Cas9 line)
Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/shortlist/code/sl_step3_fly_lines.py"
"""
from pathlib import Path
import re
import pandas as pd

PROJECT = Path(r"F:\Fly Longevity Gene Prediction")
FB = PROJECT / "data" / "raw" / "flybase"
RESULTS = PROJECT / "Experiments" / "shortlist" / "results"

sl = pd.read_csv(RESULTS / "shortlist_for_augie.csv", index_col=0)
genes = list(sl.loc[sl.status == "shortlist", "gene_symbol"])

tc = pd.read_csv(FB / "transgenic_construct_descriptions_fb_2026_03.tsv.gz", sep="\t", comment="#", header=None, dtype=str)
tc["gene"] = tc[0].str.extract(r"^(.+?)\[")[0]
tc = tc[tc.gene.isin(genes)].copy()

def kind(r):
    cls, name = str(r[4]), str(r[2]) + " " + str(r[0])
    if "RNAi" in cls: return "RNAi"
    if "GAL4" in name: return "other"
    if "UAS" in name or "FlyORF" in name or "UAS" in str(r[6]): return "overexpression"
    if "gRNA" in name or "sgRNA" in cls: return "CRISPR_guide"
    return "other"
tc["kind"] = tc.apply(kind, axis=1)
tc["key"] = tc[2].str.extract(r"^\w+\{(.+)\}$")[0]          # P{TRiP.JF01365} -> TRiP.JF01365

st = pd.read_csv(FB / "stocks_FB2026_03.tsv.gz", sep="\t", dtype=str)
st = st[st.species == "Dmel"]
geno = st.FB_genotype.fillna("")

rows = []
for g in genes:
    found = {}
    for _, r in tc[tc.gene == g].dropna(subset=["key"]).iterrows():
        for i in st.index[geno.str.contains(re.compile(r"[{=]" + re.escape(r.key) + r"\}"))]:
            found.setdefault(i, r.kind)
    for i in st.index[geno.str.contains(re.compile(r"(?<![\w.\-])" + re.escape(g) + r"\["))]:
        found.setdefault(i, "mutant_or_insertion")
    k = pd.Series(found, dtype=str)
    d = {"gene_symbol": g}
    for kk in ["RNAi", "overexpression", "mutant_or_insertion", "CRISPR_guide", "other"]:
        idx = k[k == kk].index
        d[kk] = len(idx)
        d[kk + "_centres"] = "; ".join(f"{c} {n}" for c, n in st.loc[idx, "collection_short_name"].value_counts().items())
    rows.append(d)

out = pd.DataFrame(rows)
out.to_csv(RESULTS / "fly_lines.csv", index=False)
pd.set_option("display.width", 220)
print(out[["gene_symbol", "RNAi", "overexpression", "mutant_or_insertion", "CRISPR_guide"]].to_string(index=False))
print("\nSaved results\\fly_lines.csv (with stock centres per line type)")
