"""
f2_judge.py  (TEST_Python, exp_03)  - judge the FULL-SIZE (513) 3-ResNet scores. Identical to exp_01 t4_judge.py.

1. Shared scoring (Experiments/shared/code/fly_eval.py): AP per fold on absolute_yes and any_yes,
   hits in top 20, recall in top 5%, where the 13 "no" genes land.
   The row goes to Nov3D/TEST_Python/results_table.csv, NOT the main Experiments table (this is a test).
2. Fair comparison on the SAME genes (only genes with a structure): tuned XGBoost, tuned linear SVM,
   paper count and random, all with the same folds.
3. Inside fame bands (1 = least famous, 5 = most famous), like the fame check before.

Run after f1:
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_03_three_resnets_513/code/f2_judge.py"
"""
import sys, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[4]
EXP = ROOT / "Experiments"
HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_03_three_resnets_513\code")   # copy in publication\python_code: points at the original folder
RESULTS = HERE.parent / "results" / ("quick_test" if "quick" in sys.argv[1:] else "")

spec = importlib.util.spec_from_file_location("fly_eval", EXP / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(spec); spec.loader.exec_module(fly_eval)
fly_eval.RESULTS_TABLE = ROOT / "Nov3D" / "TEST_Python" / "results_table.csv"     # keep tests out of the main table

sc = pd.read_csv(RESULTS / "3resnet_out_of_fold_scores.csv", index_col="gene_id")
genes = sc.index
labels, folds, scores = sc.label, sc.fold, sc.score_3resnet
print(f"Genes judged: {len(genes):,} (main-project genes with a structure). "
      f"Hits (absolute_yes): {(labels == 'absolute_yes').sum()}")

print("\n=== 1. Shared scoring: 3 ResNets on depth maps (trained on absolute_yes) ===")
fly_eval.evaluate(scores, labels, folds, experiment="Nov3D_exp03_3resnet_depth_maps_513", trained_on="absolute_yes",
                  notes="TEST: 3 small ResNets on x/y/z depth-map pairs, images 513 (full size), batch 32, untuned, no augmentation")

# ---------- 2. same genes, other models ----------
papers = pd.read_csv(ROOT / "data" / "features" / "features_fame.csv", index_col="gene_id")[
    "papers_mentioning_gene"].reindex(genes).astype(float)
others = {
    "3 ResNets (this)": scores,
    "XGBoost tuned": pd.read_csv(EXP / "exp_2e_XGB_tuning" / "results" / "xgb_tuned_out_of_fold_scores.csv",
                                 index_col="gene_id")["score_xgb_tuned"].reindex(genes),
    "linear SVM tuned": pd.read_csv(EXP / "exp_3_SVM" / "results" / "svm_tuned_out_of_fold_scores.csv",
                                    index_col="gene_id")["score_linear_tuned"].reindex(genes),
    "paper count": papers,
}
rows = []
for name, s in others.items():
    per = [fly_eval.score_one_fold(s[folds == k], labels[folds == k], ["absolute_yes"]) for k in sorted(folds.unique())]
    rows.append({"model": name, "AP": round(np.mean([p["avg_precision"] for p in per]), 4),
                 "AP_sd": round(np.std([p["avg_precision"] for p in per], ddof=1), 4),
                 "hits_top20_per_fold": round(np.mean([p["hits_in_top20"] for p in per]), 1)})
rows.append({"model": "random", "AP": round(np.mean([p["avg_precision_random"] for p in per]), 4)})
print("\n=== 2. Same genes, same folds (judged on absolute_yes) ===")
print(pd.DataFrame(rows).to_string(index=False))
print("All-gene numbers from before: XGBoost 0.185, model average 0.201, random 0.034")

# ---------- 3. fame bands ----------
band = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
is_hit = labels == "absolute_yes"
rows = []
for b in [1, 2, 3, 4, 5]:
    m = band == b
    r = {"fame_band": b, "hit_genes": int(is_hit[m].sum()), "AP_random": round(float(is_hit[m].mean()), 3)}
    if is_hit[m].sum():
        r["AP_paper_count"] = round(float(average_precision_score(is_hit[m], papers[m])), 3)
        r["AP_XGBoost"] = round(float(average_precision_score(is_hit[m], others["XGBoost tuned"][m])), 3)
        r["AP_3ResNets"] = round(float(average_precision_score(is_hit[m], scores[m])), 3)
    rows.append(r)
print("\n=== 3. Inside fame bands (1 = least famous, 5 = most famous) ===")
print(pd.DataFrame(rows).to_string(index=False))
print(f"Rank correlation with paper count: 3 ResNets {scores.corr(papers, method='spearman'):.2f}, "
      f"XGBoost {others['XGBoost tuned'].corr(papers, method='spearman'):.2f}")
