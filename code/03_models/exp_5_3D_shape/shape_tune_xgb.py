r"""
EXPERIMENT 5 (3D shape): XGBoost, FULLY TUNED with nested CV, without vs with shape.
Same tuning as exp_2e: outer = our 5 family folds; inner = 3 family folds inside the training genes,
25 random settings from the same grid, best average precision wins, refit, score the held-out fold.
Run twice on the SAME genes (only those with all 3D numbers real) and SAME folds:
    A) clean X          B) clean X + 16 shape numbers
Grid: max_depth 3/4/6/8, learning_rate 0.02/0.05/0.1, n_estimators 300/600/1000,
      colsample_bytree 0.1/0.3/0.5, subsample 0.6/0.8/1.0, min_child_weight 1/5/20, reg_lambda 1/5/20
GPU. Expect roughly 1.5-2 hours for both versions. Don't run at the same time as the neural net (both use the GPU).

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_5_3D_shape/code/shape_tune_xgb.py"
"""
import importlib.util, time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, GroupKFold

CODE = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments" / "exp_5_3D_shape" / "code"
_spec = importlib.util.spec_from_file_location("shape_common", CODE / "shape_common.py")
common = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(common)
fly_eval = common.load_fly_eval()
DEVICE, N_TRIES = "cuda", 25

X, X3, labels, folds, family = common.load()
keep = labels != "yes"
y = (labels == "absolute_yes").astype(int)
grid = {"max_depth": [3, 4, 6, 8], "learning_rate": [0.02, 0.05, 0.1],
        "n_estimators": [300, 600, 1000], "colsample_bytree": [0.1, 0.3, 0.5],
        "subsample": [0.6, 0.8, 1.0], "min_child_weight": [1, 5, 20], "reg_lambda": [1, 5, 20]}

scores, chosen = pd.DataFrame(index=X.index), []
for version, M in [("without_shape", X), ("with_shape", X3)]:
    scores[version] = np.nan
    for k in range(5):
        t0 = time.time()
        train, test = keep & (folds != k), folds == k
        model = xgb.XGBClassifier(tree_method="hist", device=DEVICE, eval_metric="aucpr",
                                  scale_pos_weight=(y[train] == 0).sum() / y[train].sum(), random_state=42)
        rs = RandomizedSearchCV(model, grid, n_iter=N_TRIES, scoring="average_precision",
                                cv=GroupKFold(n_splits=3), n_jobs=1, refit=True, random_state=42)
        rs.fit(M[train], y[train], groups=family[train])
        best = rs.best_estimator_; best.set_params(device="cpu")
        scores.loc[test, version] = best.predict_proba(M[test])[:, 1]
        chosen.append({"version": version, "outer_fold": k, **rs.best_params_,
                       "inner_AP": round(float(rs.best_score_), 4)})
        print(f"{version:13s} outer fold {k}: best {rs.best_params_}  inner AP {rs.best_score_:.3f}  "
              f"({time.time()-t0:.0f}s)")

scores.join(labels).join(folds).to_csv(common.RESULTS / "xgb_tuned_shape_out_of_fold_scores.csv")
pd.DataFrame(chosen).to_csv(common.RESULTS / "xgb_tuned_shape_chosen_settings.csv", index=False)
for version in ["without_shape", "with_shape"]:
    print(f"\n=== XGBoost tuned, {version} ===")
    fly_eval.evaluate(scores[version], labels, folds, experiment=f"exp_5_xgb_tuned_{version}",
                      trained_on="absolute_yes",
                      notes=f"genes with all 3D numbers real ({len(X):,}); nested CV as exp_2e")
print("\nCompare the two avg_precision values: same genes, same folds, same tuning.")
