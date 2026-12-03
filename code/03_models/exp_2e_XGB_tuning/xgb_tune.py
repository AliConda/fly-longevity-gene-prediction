"""
EXPERIMENT 2e: TUNE XGBoost properly (nested cross-validation), trained on absolute_yes.
Same scheme as the SVM tuning (exp_3b), so the comparison is fair.

Outer loop = our usual 5 family folds (gives the honest score).
Inner loop = inside the 4 training folds only, 3 tuning folds split by family.
             Try 25 random settings from the grid below, keep the best average precision,
             refit on all 4 training folds, score the held-out fold.

Grid (25 random combinations are tried per outer fold, same 25 each time):
  max_depth 3 / 4 / 6 / 8, learning_rate 0.02 / 0.05 / 0.1, n_estimators 300 / 600 / 1000,
  colsample_bytree 0.1 / 0.3 / 0.5, subsample 0.6 / 0.8 / 1.0, min_child_weight 1 / 5 / 20,
  reg_lambda 1 / 5 / 20
Runs on the GPU, one fit at a time. Expect roughly 40-60 minutes.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_2e_XGB_tuning/code/xgb_tune.py"
"""
import importlib.util, time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_2e_XGB_tuning" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
DEVICE  = "cuda"            # change to "cpu" if no GPU
N_TRIES = 25

_spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fly_eval)

X      = pd.read_parquet(DATA / "X.parquet")                  # clean X
labels = pd.read_parquet(DATA / "y.parquet")["label"].reindex(X.index)
split  = pd.read_csv(DATA / "split.csv", index_col="gene_id").reindex(X.index)
folds, family = split["fold"], split["family_id"]
papers = pd.read_parquet(DATA / "gene_info.parquet").reindex(X.index)[
    "fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)

keep = labels != "yes"                                         # absolute_yes vs unknown + no
y = (labels == "absolute_yes").astype(int)

grid = {"max_depth": [3, 4, 6, 8], "learning_rate": [0.02, 0.05, 0.1],
        "n_estimators": [300, 600, 1000], "colsample_bytree": [0.1, 0.3, 0.5],
        "subsample": [0.6, 0.8, 1.0], "min_child_weight": [1, 5, 20], "reg_lambda": [1, 5, 20]}

scores = pd.Series(np.nan, index=X.index)
chosen = []
for k in range(5):
    t0 = time.time()
    train, test = keep & (folds != k), folds == k
    n_hits, n_miss = int(y[train].sum()), int((y[train] == 0).sum())
    model = xgb.XGBClassifier(tree_method="hist", device=DEVICE, eval_metric="aucpr",
                              scale_pos_weight=n_miss / n_hits, random_state=42)
    rs = RandomizedSearchCV(model, grid, n_iter=N_TRIES, scoring="average_precision",
                            cv=GroupKFold(n_splits=3), n_jobs=1, refit=True, random_state=42)
    rs.fit(X[train], y[train], groups=family[train])           # tuning sees training folds only
    best = rs.best_estimator_
    best.set_params(device="cpu")                              # predict on CPU: no device warning
    scores[test] = best.predict_proba(X[test])[:, 1]
    chosen.append({"outer_fold": k, **rs.best_params_, "inner_AP": round(float(rs.best_score_), 4)})
    print(f"outer fold {k}: best {rs.best_params_}  inner AP {rs.best_score_:.3f}  ({time.time()-t0:.0f}s)")

scores.rename("score_xgb_tuned").to_frame().join(labels).join(folds).to_csv(RESULTS / "xgb_tuned_out_of_fold_scores.csv")
pd.DataFrame(chosen).to_csv(RESULTS / "xgb_tuned_chosen_settings.csv", index=False)

print("\n=== XGBoost, TUNED, trained on absolute_yes ===")
fly_eval.evaluate(scores, labels, folds, experiment="exp_2e_XGB_tuned", trained_on="absolute_yes",
                  notes=f"nested CV: 3 inner family folds, {N_TRIES} random settings")
print("\nFor comparison (hits = absolute_yes): XGBoost untuned 0.151, linear SVM tuned 0.153, "
      "RBF SVM tuned 0.145, paper count 0.139")

# ---- Fame check ----
band = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
is_hit = labels == "absolute_yes"
rows = []
for b in [1, 2, 3, 4, 5]:
    m = band == b
    rows.append({"fame_band": b, "hit_genes": int(is_hit[m].sum()),
                 "AP_random": round(float(is_hit[m].mean()), 3),
                 "AP_paper_count": round(float(average_precision_score(is_hit[m], papers[m])), 3),
                 "AP_xgb_tuned": round(float(average_precision_score(is_hit[m], scores[m])), 3)})
print("\n=== Inside fame bands (1 = least famous, 5 = most famous) ===")
print(pd.DataFrame(rows).to_string(index=False))
print(f"Rank correlation with paper count: {scores.corr(papers, method='spearman'):.2f}")
print("Settings picked per outer fold: results\\xgb_tuned_chosen_settings.csv")
