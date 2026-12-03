"""
EXPERIMENT 3d: RBF SVM follow-up. In exp_3c the RBF SVM picked C=0.1 (LARGEST on offer) and
gamma=0.0001 (SMALLEST on offer) in all 5 folds, so its best setting may lie outside that grid.
Same nested cross-validation, trained on absolute_yes, RBF only. Also prints the fame-band check.

Outer loop = our usual 5 family folds (gives the honest score).
Inner loop = inside the 4 training folds only, split again by family into 3 tuning folds,
             try every setting, keep the one with the best average precision.
Then refit that setting on all 4 training folds and score the held-out fold.
The test fold is never used to pick settings.

Grid (still includes the exp_3c winner):
  rbf: PCA 100  x  C 0.1 / 0.3 / 1 / 3  x  gamma 0.00002 / 0.00005 / 0.0001
Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_3_SVM/code/svm_rbf_followup.py"
Uses all CPU cores. Expect roughly 10 minutes. Progress prints after every outer fold.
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
    rbf_grid = {"pca__n_components": [100], "svm__C": [0.1, 0.3, 1, 3],
                "svm__gamma": [0.00002, 0.00005, 0.0001]}
    return {"rbf": (rbf, rbf_grid)}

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

scores.join(labels).join(folds).to_csv(RESULTS / "svm_rbf_followup_out_of_fold_scores.csv")
pd.DataFrame(chosen).to_csv(RESULTS / "svm_rbf_followup_chosen_settings.csv", index=False)

for kind in ["rbf"]:
    print(f"\n=== SVM {kind}, TUNED (follow-up grid), trained on absolute_yes ===")
    fly_eval.evaluate(scores[f"score_{kind}_tuned"], labels, folds,
                      experiment="exp_3d_SVM_rbf_followup", trained_on="absolute_yes",
                      notes="nested CV, rbf follow-up: higher C, lower gamma")

print("\nFor comparison (hits = absolute_yes): exp_3c linear 0.183, rbf 0.162; XGBoost untuned 0.151; paper count 0.139")

# ---- Fame check (hits = absolute_yes) ----
from sklearn.metrics import average_precision_score
papers = pd.read_parquet(DATA / "gene_info.parquet").reindex(X.index)[
    "fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)
band = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
is_hit = labels == "absolute_yes"
rows = []
for b in [1, 2, 3, 4, 5]:
    m = band == b
    r = {"fame_band": b, "hit_genes": int(is_hit[m].sum()),
         "AP_random": round(float(is_hit[m].mean()), 3),
         "AP_paper_count": round(float(average_precision_score(is_hit[m], papers[m])), 3)}
    for kind in ["rbf"]:
        r[f"AP_{kind}_tuned"] = round(float(average_precision_score(is_hit[m], scores[f"score_{kind}_tuned"][m])), 3)
    rows.append(r)
print("\n=== Inside fame bands (1 = least famous, 5 = most famous) ===")
print(pd.DataFrame(rows).to_string(index=False))
for kind in ["rbf"]:
    print(f"Rank correlation with paper count, {kind}: {scores[f'score_{kind}_tuned'].corr(papers, method='spearman'):.2f}")
print("Settings picked per outer fold: results\\svm_rbf_followup_chosen_settings.csv")
