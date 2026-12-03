r"""
n3_xgb_with_without.py  (TEST_Python, exp_05)  - tuned XGBoost WITHOUT vs WITH the 384 network shape numbers.

Same genes (the 13,591 with depth maps), same 5 family folds, same tuning as exp_2e and exp_5:
outer = the 5 family folds; inner = 3 family folds inside the training genes, 25 random settings, best AP wins,
refit, score the held-out fold. Trained on absolute_yes vs unknown + no ("yes" genes left out of training, as always).
    A) clean X (2,691 features)
    B) clean X + 384 shape numbers. For outer fold k the shape numbers come from enzyme network k ONLY
       (n2's shape_features_fold_k), which never saw fold k.
Grid: max_depth 3/4/6/8, learning_rate 0.02/0.05/0.1, n_estimators 300/600/1000, colsample_bytree 0.1/0.3/0.5,
      subsample 0.6/0.8/1.0, min_child_weight 1/5/20, reg_lambda 1/5/20
Results: rows in Nov3D\TEST_Python\results_table.csv only (never the main Experiments table).
GPU, roughly 1.5-2 hours for both versions. Don't run while n1/n2 use the GPU.

Run:
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_05_net_features_into_xgb/code/n3_xgb_with_without.py" quick
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_05_net_features_into_xgb/code/n3_xgb_with_without.py"
quick = the 600 quick genes, fold 0 only, 3 settings; prints AP, writes nothing to the results table.
"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.metrics import average_precision_score

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[4]
EXP, DATA = ROOT / "Experiments", ROOT / "Experiments" / "shared" / "data"
HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_05_net_features_into_xgb\code")   # copy in publication\python_code: points at the original folder
QUICK = "quick" in sys.argv[1:]
RESULTS = HERE.parent / "results" / ("quick_test" if QUICK else "")
FEATS = RESULTS / "net_features"
DEVICE, N_TRIES = "cuda", (3 if QUICK else 25)
FOLDS = [0] if QUICK else [0, 1, 2, 3, 4]

spec = importlib.util.spec_from_file_location("fly_eval", EXP / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(spec); spec.loader.exec_module(fly_eval)
fly_eval.RESULTS_TABLE = ROOT / "Nov3D" / "TEST_Python" / "results_table.csv"      # tests stay out of the main table

net = {k: pd.read_parquet(FEATS / f"shape_features_fold_{k}.parquet") for k in FOLDS}
genes = net[FOLDS[0]].index
X = pd.read_parquet(DATA / "X.parquet")
missing = genes.difference(X.index)
assert len(missing) == 0, f"{len(missing)} genes with shape numbers are not in clean X"
X = X.loc[genes]
labels = pd.read_parquet(DATA / "y.parquet")["label"].reindex(genes)
split = pd.read_csv(DATA / "split.csv", index_col="gene_id").reindex(genes)
folds, family = split["fold"], split["family_id"]
keep = labels != "yes"
y = (labels == "absolute_yes").astype(int)
print(f"Genes: {len(genes):,} (main-project genes with depth maps)   hits (absolute_yes): {int(y.sum())}   "
      f"features: A {X.shape[1]:,}, B {X.shape[1] + 384:,}" + ("   QUICK TEST" if QUICK else ""))

grid = {"max_depth": [3, 4, 6, 8], "learning_rate": [0.02, 0.05, 0.1],
        "n_estimators": [300, 600, 1000], "colsample_bytree": [0.1, 0.3, 0.5],
        "subsample": [0.6, 0.8, 1.0], "min_child_weight": [1, 5, 20], "reg_lambda": [1, 5, 20]}

scores, chosen = pd.DataFrame(index=genes), []
for version in ["without_net", "with_net"]:
    scores[version] = np.nan
    for k in FOLDS:
        t0 = time.time()
        M = X if version == "without_net" else X.join(net[k].loc[genes])   # fold k uses network k only
        train, test = keep & (folds != k), folds == k
        model = xgb.XGBClassifier(tree_method="hist", device=DEVICE, eval_metric="aucpr",
                                  scale_pos_weight=(y[train] == 0).sum() / y[train].sum(), random_state=42)
        rs = RandomizedSearchCV(model, grid, n_iter=N_TRIES, scoring="average_precision",
                                cv=GroupKFold(n_splits=3), n_jobs=1, refit=True, random_state=42)
        rs.fit(M[train], y[train], groups=family[train])
        best = rs.best_estimator_; best.set_params(device="cpu")
        scores.loc[test, version] = best.predict_proba(M[test])[:, 1]
        ap = average_precision_score(y[test], scores.loc[test, version]) if y[test].sum() else float("nan")
        chosen.append({"version": version, "outer_fold": k, **rs.best_params_,
                       "inner_AP": round(float(rs.best_score_), 4), "test_AP": round(float(ap), 4)})
        print(f"{version:11s} fold {k}: test AP {ap:.3f}  inner AP {rs.best_score_:.3f}  best {rs.best_params_}  "
              f"({time.time() - t0:.0f}s)")

scores.join(labels).join(folds).to_csv(RESULTS / "xgb_with_without_net_out_of_fold_scores.csv")
pd.DataFrame(chosen).to_csv(RESULTS / "xgb_with_without_net_chosen_settings.csv", index=False)

if QUICK:
    print("\nQuick test finished (nothing written to the results table).")
else:
    for version in ["without_net", "with_net"]:
        print(f"\n=== XGBoost tuned, {version} ===")
        fly_eval.evaluate(scores[version], labels, folds, experiment=f"Nov3D_exp05_xgb_tuned_{version}",
                          trained_on="absolute_yes",
                          notes=f"TEST: {len(genes):,} genes with depth maps; nested CV as exp_2e"
                                + ("; + 384 merge-layer numbers from enzyme net (513), net k for outer fold k"
                                   if version == "with_net" else ""))
    # how much does XGBoost actually use the shape numbers? (gain share, last fold's refit model)
    imp = pd.Series(best.get_booster().get_score(importance_type="total_gain"))
    share = imp[imp.index.str.startswith("shapenet_")].sum() / imp.sum()
    print(f"\nShare of XGBoost's total gain from the 384 shape numbers (fold {FOLDS[-1]}, with_net): {100 * share:.1f}%")
    print("Compare the two absolute_yes avg_precision values: same genes, same folds, same tuning. "
          "Earlier same-gene number: XGBoost tuned 0.187.")
