"""
EXPERIMENT 3b: TUNE the SVMs properly (nested cross-validation), trained on absolute_yes.

Outer loop = our usual 5 family folds (gives the honest score).
Inner loop = inside the 4 training folds only, split again by family into 3 tuning folds,
             try every setting, keep the one with the best average precision.
Then refit that setting on all 4 training folds and score the held-out fold.
The test fold is never used to pick settings.

Grids:
  linear: C in 0.0001, 0.0003, 0.001, 0.003, 0.01
  rbf:    PCA 50 / 100 / 200  x  C 0.1 / 1 / 10  x  gamma 0.0002 / "scale" (~0.0006) / 0.002
Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_3_SVM/code/svm_tune.py"
Uses all CPU cores. Expect roughly 30-60 minutes. Progress prints after every outer fold.
"""
import importlib.util, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import GridSearchCV, GroupKFold

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_3_SVM" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fly_eval)

X      = pd.read_parquet(DATA / "X.parquet")
labels = pd.read_parquet(DATA / "y.parquet")["label"].reindex(X.index)
split  = pd.read_csv(DATA / "split.csv", index_col="gene_id").reindex(X.index)
folds, family = split["fold"], split["family_id"]

keep = labels != "yes"                                   # train on absolute_yes vs unknown + no
y = (labels == "absolute_yes").astype(int)
n_features = X.shape[1]

def searches():
    linear = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                       ("svm", LinearSVC(class_weight="balanced", max_iter=5000, random_state=42))])
    rbf = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                    ("pca", PCA(random_state=42)), ("svm", SVC(kernel="rbf", class_weight="balanced"))])
    # gamma "scale" works out at about 0.0005-0.0008 here, so try ~3x smaller, scale, ~3x bigger
    rbf_grid = {"pca__n_components": [50, 100, 200], "svm__C": [0.1, 1, 10],
                "svm__gamma": [0.0002, "scale", 0.002]}
    return {"linear": (linear, {"svm__C": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]}),
            "rbf": (rbf, rbf_grid)}

scores = pd.DataFrame(index=X.index)
chosen = []
for kind, (pipe, grid) in searches().items():
    col = f"score_{kind}_tuned"
    scores[col] = np.nan
    for k in range(5):
        t0 = time.time()
        train, test = keep & (folds != k), folds == k
        gs = GridSearchCV(pipe, grid, scoring="average_precision",
                          cv=GroupKFold(n_splits=3), n_jobs=-1, refit=True)
        gs.fit(X[train], y[train], groups=family[train])     # tuning sees training folds only
        scores.loc[test, col] = gs.decision_function(X[test])
        chosen.append({"svm": kind, "outer_fold": k, **gs.best_params_,
                       "inner_AP": round(float(gs.best_score_), 4)})
        print(f"{kind:6s} outer fold {k}: best {gs.best_params_}  inner AP {gs.best_score_:.3f}  "
              f"({time.time()-t0:.0f}s)")

scores.join(labels).join(folds).to_csv(RESULTS / "svm_tuned_out_of_fold_scores.csv")
pd.DataFrame(chosen).to_csv(RESULTS / "svm_tuned_chosen_settings.csv", index=False)

for kind in ["linear", "rbf"]:
    print(f"\n=== SVM {kind}, TUNED, trained on absolute_yes ===")
    fly_eval.evaluate(scores[f"score_{kind}_tuned"], labels, folds,
                      experiment=f"exp_3b_SVM_{kind}_tuned", trained_on="absolute_yes",
                      notes="nested CV: 3 inner family folds, grid on C (and PCA, gamma for rbf)")

print("\nUntuned, for comparison (hits = absolute_yes): linear AP 0.120, rbf AP 0.114, XGBoost 0.151")
print("Settings picked per outer fold: results\\svm_tuned_chosen_settings.csv")
