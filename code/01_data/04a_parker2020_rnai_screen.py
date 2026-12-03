"""Parker et al. 2020 (G3 10:1087): RNAi lifespan screen of 57 genes, both sexes.

Written 2 Dec 2026 to rebuild two files that were first made by hand-run code that was not saved.
Checked: rebuilds both files byte for byte.

Reads (untouched):
  data/raw/Amir_downloads/RNAi manuscript supplementary data_G3.xlsx
      Table S13: call per gene and sex (Increased / Decreased / n.s.)
      Table S8 : per-sex ANOVA, the Genotype row's "Prob > F" = p value (B1 female, B2 male)
      Table S4 : VDRC (Vienna) stock number of the RNAi line
  data/processed/all_experiments.csv     (to say whether we already had each gene)
Writes:
  data/processed/parker2020_rnai_lifespan_results.csv   one row per gene x sex, all_experiments.csv columns
  data/processed/parker2020_gene_verdicts.csv           one row per gene

Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/01_data/04a_parker2020_rnai_screen.py"
Optional arguments: project folder, output folder (default <project>/data/processed).
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\Fly Longevity Gene Prediction")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "processed"
XLSX = ROOT / "data" / "raw" / "Amir_downloads" / "RNAi manuscript supplementary data_G3.xlsx"
REF = "Parker GA et al. (2020) G3 10:1087 doi:10.1534/g3.120.401041"
DIRECTION = {"Increased": "increase", "Decreased": "decrease", "n.s.": "no_change"}

x = pd.read_excel(XLSX, sheet_name=None, header=None, dtype=str)

# Table S13: header on row 2 of the sheet
s13 = x["Table S13"].iloc[2:, [1, 3, 5, 6]]
s13.columns = ["fbgn", "symbol", "female", "male"]
s13 = s13.dropna(subset=["fbgn"])
s13 = s13.apply(lambda c: c.str.strip())

# Table S4: FBgn -> VDRC stock
s4 = x["Table S4"].iloc[2:, [0, 2, 3]].dropna()
vdrc = dict(zip(s4[0].str.strip(), s4[3].str.strip()))
symbol_s4 = dict(zip(s4[0].str.strip(), s4[2].str.strip()))

# S4 lists 57 screened genes, S13 only 56: dnc (FBgn0000479) is missing from S13.
# It was not significant in either sex (Table S8: female p=0.5072, male p=0.346), so it is added as n.s.
for fb in vdrc:
    if fb not in set(s13.fbgn):
        s13.loc[len(s13) + 1000] = [fb, symbol_s4[fb], "n.s.", "n.s."]

# Table S8: per-sex ANOVA. Gene name is on the Genotype row (columns 8-14 female, 16-22 male)
s8 = x["Table S8"]
def genotype_p(gene_col):
    out = {}
    for _, r in s8.iloc[3:].iterrows():
        if isinstance(r[gene_col], str) and r[gene_col + 1] == "Genotype":
            out[r[gene_col].strip()] = r[gene_col + 6]
    return out
p_value = {"female": genotype_p(8), "male": genotype_p(16)}

cols = pd.read_csv(ROOT / "data" / "processed" / "all_experiments.csv", nrows=0).columns
rows = []
for _, g in s13.iterrows():
    for sex in ("female", "male"):
        call = g[sex]
        current = g.symbol.split("/")[0]          # "CG12018/Pol31" -> "CG12018" (the name used in Table S8)
        rows.append({
            "source": "Parker2020_G3",
            "source_record_id": f"{g.symbol}|{vdrc[g.fbgn]}|{sex}",
            "species": "Drosophila melanogaster",
            "gene_symbol_source": g.symbol, "fbgn": g.fbgn, "gene_symbol_current": current,
            "fbgn_mapping": "fbgn_from_paper", "n_genes_manipulated": "1",
            "intervention_type": "RNAi_knockdown",
            "intervention_detail": f"RNAi VDRC {vdrc[g.fbgn]} vs control line",
            "lifespan_direction": DIRECTION[call],
            "significant": "no" if call == "n.s." else "yes",
            "p_value": p_value[sex][current], "sex": sex, "label_class": "screen_tested",
            "evidence_text": f"Supp Table S13 call: {call}; p = Table S8 per-sex ANOVA Genotype term",
            "reference": REF})
res = pd.DataFrame(rows).reindex(columns=cols).fillna("")
res.to_csv(OUT / "parker2020_rnai_lifespan_results.csv", index=False)

# one row per gene + what all_experiments.csv already said about it
old = pd.read_csv(ROOT / "data" / "processed" / "all_experiments.csv", dtype=str, keep_default_na=False)
old = old[old.species == "Drosophila melanogaster"]
def what_we_had(fbgn):
    vc = old.loc[old.fbgn == fbgn, "lifespan_direction"].value_counts()
    return ";".join(f"{k}:{v}" for k, v in vc.items())   # most common first; ties in table order

ORDER = {"effect in both sexes": 0, "effect in one sex only": 1, "no effect either sex": 2}
genes = []
for _, g in s13.iterrows():
    f, m = DIRECTION[g.female], DIRECTION[g.male]
    n = (f != "no_change") + (m != "no_change")
    verdict = ["no effect either sex", "effect in one sex only", "effect in both sexes"][n]
    had = what_we_had(g.fbgn)
    genes.append(dict(gene=g.symbol.split("/")[0], fbgn=g.fbgn, female_lifespan=f, male_lifespan=m, verdict=verdict,
                      already_in_our_data="yes" if had else "no", what_our_data_says=had))
genes = pd.DataFrame(genes)
genes = genes.sort_values(["verdict", "gene"], key=lambda c: c.map(ORDER) if c.name == "verdict" else c)
genes.to_csv(OUT / "parker2020_gene_verdicts.csv", index=False)
print(f"{len(res)} gene x sex rows, {len(genes)} genes written to {OUT}")
