"""
EXPERIMENT 4, STEP 5: judge a trained network with the shared scoring, plus the fame check.

Run in Jupyter after step 4:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_4_Deep_learning/code/dl_step5_judge.py" branched
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_4_Deep_learning/code/dl_step5_judge.py" flat
"""
import importlib.util, sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

CODE = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments" / "exp_4_Deep_learning" / "code"
spec = importlib.util.spec_from_file_location("dl_common", CODE / "dl_common.py")
common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
fly_eval = common.load_fly_eval()

arch = sys.argv[1] if len(sys.argv) > 1 else "branched"
X, labels, folds, family, papers = common.load()
scores = pd.read_csv(common.RESULTS / f"dl_{arch}_out_of_fold_scores.csv", index_col=0)[f"score_{arch}"].reindex(X.index)

print(f"=== Deep network ({arch}), tuned by nested CV, trained on absolute_yes ===")
fly_eval.evaluate(scores, labels, folds, experiment=f"exp_4_DL_{arch}", trained_on="absolute_yes",
                  notes="Keras, nested CV: 3 inner family folds, 8 settings, 5 random starts averaged")
print("\nFor comparison (hits = absolute_yes): tuned XGBoost 0.185, tuned linear SVM 0.183, "
      "paper count 0.139, random 0.034")

band = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
is_hit = labels == "absolute_yes"
rows = []
for b in [1, 2, 3, 4, 5]:
    m = band == b
    rows.append({"fame_band": b, "hit_genes": int(is_hit[m].sum()),
                 "AP_random": round(float(is_hit[m].mean()), 3),
                 "AP_paper_count": round(float(average_precision_score(is_hit[m], papers[m])), 3),
                 f"AP_{arch}": round(float(average_precision_score(is_hit[m], scores[m])), 3)})
print("\n=== Inside fame bands (1 = least famous, 5 = most famous) ===")
print(pd.DataFrame(rows).to_string(index=False))
print("Tuned XGBoost for comparison: band 4 0.108, band 5 0.239")
print(f"Rank correlation with paper count: {scores.corr(papers, method='spearman'):.2f}  (tuned XGBoost 0.72)")
