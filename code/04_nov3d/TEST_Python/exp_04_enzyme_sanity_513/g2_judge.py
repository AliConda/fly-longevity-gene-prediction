"""
g2_judge.py  (TEST_Python, exp_04)  - FULL-SIZE (513) enzyme check. Identical to exp_02 e3_judge.py.

Per fold: AP (vs random = share of enzymes) and ROC AUC (vs random = 0.5), then mean and spread.
Also a dumb comparison: protein LENGTH alone (amino acids) as the score. If the network can't beat length,
it is only seeing "big vs small", not shape.

Run after g1:
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_04_enzyme_sanity_513/code/g2_judge.py"
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_04_enzyme_sanity_513\code")   # copy in publication\python_code: points at the original folder
ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = HERE.parents[3]
RESULTS = HERE.parent / "results" / ("quick_test" if "quick" in sys.argv[1:] else "")
sc = pd.read_csv(RESULTS / "enzyme_out_of_fold_scores.csv", index_col="gene_id")
idx = pd.read_csv(ROOT / "Nov3D" / "depth_maps_513" / "data" / "index.csv", index_col="gene_id")
sc["length"] = idx["n_amino_acids"].reindex(sc.index).astype(float)

rows = []
for name, col in [("3 ResNets on depth maps", "score_enzyme"), ("protein length alone", "length")]:
    per = [(average_precision_score(d.enzyme, d[col]), d.enzyme.mean(), roc_auc_score(d.enzyme, d[col]))
           for _, d in sc.groupby("fold")]
    per = np.array(per)
    rows.append({"score": name, "AP": round(per[:, 0].mean(), 3), "AP_sd": round(per[:, 0].std(ddof=1), 3) if len(per) > 1 else None,
                 "AP_random": round(per[:, 1].mean(), 3), "ROC_AUC": round(per[:, 2].mean(), 3),
                 "AUC_sd": round(per[:, 2].std(ddof=1), 3) if len(per) > 1 else None, "AUC_random": 0.5})
print(f"Genes: {len(sc):,}   enzymes: {int(sc.enzyme.sum()):,}   folds: {sc.fold.nunique()}")
print(pd.DataFrame(rows).to_string(index=False))
out = Path(ROOT / "Nov3D" / "TEST_Python" / "results_table.csv")
line = pd.DataFrame([{"experiment": "Nov3D_exp04_enzyme_sanity_513", "trained_on": "enzyme", "judged_on": "enzyme",
                      "avg_precision": rows[0]["AP"], "avg_precision_sd": rows[0]["AP_sd"],
                      "avg_precision_random": rows[0]["AP_random"], "notes": f"ROC AUC {rows[0]['ROC_AUC']}; length alone AUC {rows[1]['ROC_AUC']}"}]).reindex(columns=[
    "experiment", "trained_on", "judged_on", "avg_precision", "avg_precision_sd", "avg_precision_random",
    "hits_in_top20_per_fold", "recall_top5pct", "no_genes_avg_rank_pct", "notes", "data_version"])     # same columns as fly_eval
if "quick" not in sys.argv[1:]:
    line.to_csv(out, mode="a", index=False, header=not out.exists())
    print("Appended 1 row to", out)
