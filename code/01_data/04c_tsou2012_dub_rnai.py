"""Tsou et al. 2012 (PLoS One 7:e43112): RNAi of fly deubiquitinases (DUBs), lifespan typed in by hand.

Written 2 Dec 2026 to rebuild a file first made by hand-run code that was not saved.
Checked: rebuilds the file byte for byte.

What is typed in (read from the paper and its supplement, data/raw/screens/PMC3427330/):
  each gene's CG number, its human match, the VDRC RNAi lines with the knockdown achieved, and the verdict.
  Sexes were not split and no survival statistics were given, so this paper is "medium" evidence (08_merge_new_papers.py).
  Genes whose RNAi did not knock the gene down are kept but marked not usable.
What the script works out itself:
  FBgn + current symbol from the CG number (FlyBase FB2026_03, via flybase_lookup.py), and whether we already
  had the gene (data/processed/fly_genes_one_row_each.csv).
Writes:
  data/processed/tsou2012_dub_rnai_gene_verdicts.csv

Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/01_data/04c_tsou2012_dub_rnai.py"
Optional arguments: project folder, output folder (default <project>/data/processed).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flybase_lookup

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\Fly Longevity Gene Prediction")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "processed"

# (CG number, human match, RNAi lines and knockdown, verdict)
RESULTS = [
    ("CG4265", "UCHL3", "VDRC-26468 64%; VDRC-26469 94%; VDRC-103614 91%", "no_effect"),
    ("CG15817", "USP1", "VDRC-100992 52%; VDRC-41605 35%", "no_effect"),
    ("CG7023", "USP12", "VDRC-27802 41%; VDRC-100586 42%", "no_effect"),
    ("CG5384", "USP14", "VDRC-27405 64%; VDRC-110227 80%", "no_effect"),
    ("CG30421", "USP31", "VDRC-33726 68%", "no_effect"),
    ("CG8334", "USP32", "VDRC-18982 39%", "no_effect"),
    ("CG4968", "OTUB1", "VDRC-21978 no knockdown", "not_usable_rnai_did_not_work"),
    ("CG6091", "OTUD5", "VDRC-27559, VDRC-109912 no knockdown", "not_usable_rnai_did_not_work"),
    ("CG7857", "OTUD6B", "VDRC-105469 no knockdown", "not_usable_rnai_did_not_work"),
]

find = flybase_lookup.load(ROOT)
had = flybase_lookup.what_we_had(ROOT)
rows = []
for cg, human, lines, verdict in RESULTS:
    fbgn, symbol = find(cg)
    already, says = had(fbgn)
    rows.append(dict(gene=symbol, cg_id=cg, fbgn=fbgn, human_match=human, rnai_lines_and_knockdown=lines,
                     verdict=verdict, already_in_our_data=already, what_our_data_says=says))
out = pd.DataFrame(rows)
out.to_csv(OUT / "tsou2012_dub_rnai_gene_verdicts.csv", index=False)
print(f"{len(out)} genes written to {OUT / 'tsou2012_dub_rnai_gene_verdicts.csv'}")
