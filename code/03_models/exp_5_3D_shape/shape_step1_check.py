r"""
EXPERIMENT 5 (3D shape), STEP 1: first look at the new 3D shape numbers, before any model.

For each shape number it prints:
  - how many genes have it
  - median for known longevity genes (absolute_yes) vs untested genes
  - AP if you ranked genes by that ONE number alone (random = 0.034; paper count alone = 0.139)
  - rank correlation with paper count (is it just another "fame" signal?)

Run in Jupyter (after data\scripts\15_make_3d_shape_features.py):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_5_3D_shape/code/shape_step1_check.py"
"""
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
DATA = ROOT / "Experiments" / "shared" / "data"
shape = pd.read_csv(ROOT / "data" / "features" / "features_3d_shape.csv", index_col="gene_id").drop(columns="3d__uniprot")
labels = pd.read_parquet(DATA / "y.parquet")["label"]
papers = pd.read_parquet(DATA / "gene_info.parquet")["fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)

shape = shape.reindex(labels.index)
has_model = shape.notna().any(axis=1)
full = shape.notna().all(axis=1)                      # same genes as the tuned model runs: every number real
hit = labels == "absolute_yes"
print(f"Genes with an AlphaFold model: {has_model.sum():,} of {len(labels):,}  (known hits: {int((hit & has_model).sum())} of {int(hit.sum())})")
print(f"Genes with ALL 16 numbers real (used below and in the model runs): {full.sum():,}  (known hits: {int((hit & full).sum())})\n")
shape, labels, papers, hit = shape[full], labels[full], papers.reindex(labels.index)[full], hit[full]
rows = []
for c in shape.columns:
    s = shape[c]; ok = s.notna()              # always all True here
    ap_up = average_precision_score(hit[ok], s[ok])
    ap_down = average_precision_score(hit[ok], -s[ok])
    rows.append({"feature": c.replace("3d__", ""), "genes": int(ok.sum()),
                 "median_hits": round(float(s[hit].median()), 3),
                 "median_untested": round(float(s[labels == "unknown"].median()), 3),
                 "AP_alone": round(max(ap_up, ap_down), 3),
                 "direction": "higher = more hits" if ap_up >= ap_down else "lower = more hits",
                 "corr_with_papers": round(float(s.corr(papers, method="spearman")), 2)})
out = pd.DataFrame(rows).sort_values("AP_alone", ascending=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
print(f"\nRandom AP on these genes = {hit.mean():.3f}.  AP_alone takes the better of the two directions, so it is a rough guide only.")
print("For scale: paper count alone = 0.139 on all genes. A single shape number above ~0.06 is a useful signal.")
