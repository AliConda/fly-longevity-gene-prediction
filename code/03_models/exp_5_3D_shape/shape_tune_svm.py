r"""
EXPERIMENT 5 (3D shape): linear SVM, FULLY TUNED with nested CV, without vs with shape.
Same tuning as exp_3c: outer = our 5 family folds; inner = 3 family folds inside the training genes,
every C tried, best average precision wins, refit, score the held-out fold.
Grid: C = 0.000001 / 0.000003 / 0.00001 / 0.00003 / 0.0001
Run twice on the SAME genes (only those with all 3D numbers real) and SAME folds:
    A) clean X          B) clean X + 16 shape numbers
The 16 shape numbers have no gaps on these genes. The old columns get exactly the same
handling as in every earlier SVM run.
CPU only, so it can run at the same time as the XGBoost or neural net script. Expect roughly 15-30 minutes.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_5_3D_shape/code/shape_tune_svm.py"
"""
import importlib.util, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, GroupKFold

CODE = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments" / "exp_5_3D_shape" / "code"
_spec = importlib.util.spec_from_file_location("shape_common", CODE / "shape_common.py")
common = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(common)
fly_eval = common.load_fly_eval()

X, X3, labels, folds, family = common.load()
keep = labels != "yes"
y = (labels == "absolute_yes").astype(int)
pipe = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                 ("svm", LinearSVC(class_weight="balanced", max_iter=5000, random_state=42))])
grid = {"svm__C": [1e-6, 3e-6, 1e-5, 3e-5, 1e-4]}

scores, chosen = pd.DataFrame(index=X.index), []
for version, M in [("without_shape", X), ("with_shape", X3)]:
    scores[version] = np.nan
    for k in range(5):
        t0 = time.time()
        train, test = keep & (folds != k), folds == k
        gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=GroupKFold(n_splits=3),
                          n_jobs=-1, refit=True)
        gs.fit(M[train], y[train], groups=family[train])
        scores.loc[test, version] = gs.decision_function(M[test])
        chosen.append({"version": version, "outer_fold": k, **gs.best_params_,
                       "inner_AP": round(float(gs.best_score_), 4)})
        print(f"{version:13s} outer fold {k}: best {gs.best_params_}  inner AP {gs.best_score_:.3f}  "
              f"({time.time()-t0:.0f}s)")

scores.join(labels).join(folds).to_csv(common.RESULTS / "svm_tuned_shape_out_of_fold_scores.csv")
pd.DataFrame(chosen).to_csv(common.RESULTS / "svm_tuned_shape_chosen_settings.csv", index=False)
for version in ["without_shape", "with_shape"]:
    print(f"\n=== linear SVM tuned, {version} ===")
    fly_eval.evaluate(scores[version], labels, folds, experiment=f"exp_5_svm_tuned_{version}",
                      trained_on="absolute_yes",
                      notes=f"genes with all 3D numbers real ({len(X):,}); nested CV as exp_3c")
print("\nCompare the two avg_precision values: same genes, same folds, same tuning.")
