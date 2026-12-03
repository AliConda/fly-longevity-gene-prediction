"""Durham et al. 2014 (Nat Commun 5:4338) and Murali 2024 (Lancaster PhD thesis): fly lifespan results typed in by hand.

Written 2 Dec 2026 to rebuild a file first made by hand-run code that was not saved.
Checked: rebuilds the file byte for byte.

What is typed in (read from the papers, in data/raw/Amir_downloads/):
  Durham 2014, "Genome-wide analysis in Drosophila reveals ..." Fig 2a: ubiquitous RNAi (tubulin-GAL4 x TRiP),
      mated females, whole life. Stars = Dunnett test vs control cross. The n.s. genes were read from the figure.
  Murali 2024, "Identification of novel anti-ageing genes" (PhD thesis): adult-only GeneSwitch (da-GS / Act-GS + RU486),
      mated males, backcrossed to wDah. Thesis, not peer reviewed; the thesis notes fungal contamination.
What the script works out itself:
  FBgn + current symbol (FlyBase FB2026_03, via flybase_lookup.py), and whether we already had the gene
  (data/processed/fly_genes_one_row_each.csv).
Writes:
  data/processed/durham2014_murali2024_gene_verdicts.csv

Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/01_data/04b_durham2014_murali2024.py"
Optional arguments: project folder, output folder (default <project>/data/processed).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flybase_lookup

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\Fly Longevity Gene Prediction")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "processed"

PAPER = {
    "Durham2014": ("Durham2014_NatCommun", "female (mated)", "ubiquitous RNAi (tubulin-GAL4 x TRiP line), whole life"),
    "Murali2024": ("Murali2024_LancasterPhD", "male (mated)", "adult GeneSwitch (da-GS / Act-GS + RU486), backcrossed to wDah"),
}
THESIS = " Thesis, not peer reviewed; fungal contamination noted."
FIG = " (Fig 2a, read from figure)"

# (paper, gene name as written in the paper, verdict, detail)
RESULTS = [
    ("Durham2014", "A2bp1", "decrease", "Dunnett vs control cross ****"),
    ("Durham2014", "CG11340", "decrease", "Dunnett vs control cross ***"),
    ("Durham2014", "shot", "decrease", "Dunnett vs control cross ***"),
    ("Durham2014", "Ten-a", "decrease", "Dunnett vs control cross **"),
    ("Durham2014", "cac", "decrease", "Dunnett vs control cross *"),
    ("Durham2014", "CG34370", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Durham2014", "rdgA", "decrease", "Dunnett vs control cross *"),
    ("Durham2014", "Mrtf", "decrease", "Dunnett vs control cross *"),
    ("Durham2014", "CG11293", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Durham2014", "beat-IIa", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Durham2014", "scrib", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Durham2014", "cora", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Durham2014", "dally", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Durham2014", "DmsR-1", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Durham2014", "Ork1", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Durham2014", "Ptp61F", "no_effect", "Dunnett vs control cross n.s." + FIG),
    ("Murali2024", "Gpdh1", "inconsistent", "RNAi GD/14102 n.s. (p=0.44); RNAi KK/107796 decrease (p=0.0026; KK lines have a known lifespan artefact)." + THESIS),
    ("Murali2024", "fkh", "decrease_one_driver", "RNAi: decrease with da-GS and Act-GS at high RU486 (p=0.02)." + THESIS),
    ("Murali2024", "CG2811", "inconsistent", "RNAi: da-GS decrease p=0.03; Act-GS n.s. p=0.14." + THESIS),
    ("Murali2024", "dyw", "no_effect", "RNAi: da-GS n.s. p=0.07; Act-GS n.s. p=0.10; knockdown not confirmed by qPCR." + THESIS),
    ("Murali2024", "CG6005", "inconsistent", "RNAi: da-GS decrease; Act-GS n.s. p=0.23." + THESIS),
    ("Murali2024", "MTF-1", "inconsistent", "Overexpression: da-GS decrease; Act-GS n.s.." + THESIS),
    ("Murali2024", "Adck1", "unreliable", "Overexpression decrease, but RU486 alone also cut lifespan in the same driver controls." + THESIS),
]

find = flybase_lookup.load(ROOT)
had = flybase_lookup.what_we_had(ROOT)
rows = []
for paper, gene, verdict, detail in RESULTS:
    name, sex, intervention = PAPER[paper]
    fbgn, symbol = find(gene)
    already, says = had(fbgn)
    rows.append(dict(paper=name, gene_in_paper=gene, fbgn=fbgn, gene_symbol_current=symbol, sex=sex,
                     intervention=intervention, verdict=verdict, detail=detail,
                     already_in_our_data=already, what_our_data_says=says))
out = pd.DataFrame(rows)
missing = out[out.fbgn == ""]
if len(missing):
    print("NOT MATCHED to FlyBase:", list(missing.gene_in_paper))
out.to_csv(OUT / "durham2014_murali2024_gene_verdicts.csv", index=False)
print(f"{len(out)} genes written to {OUT / 'durham2014_murali2024_gene_verdicts.csv'}")
