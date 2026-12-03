"""
EXPERIMENT 1 RE-RUN: Random Forest on the clean X (job tags without lifespan papers).
Same forest as step 3, same 5 folds, both training versions. Judged, fame-checked, compared to the old run.
New rows in results_table.csv are named exp_1_RF_clean.

Run in Jupyter (after the job leak check):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_1_Random_Forest/code/rf_rerun_clean.py"
"""
import importlib.util, time
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_1_Random_Forest" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
NAME = "exp_1_RF_clean"

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
step3    = load("rf_step3", EXPERIMENTS / "exp_1_Random_Forest" / "code" / "rf_step3_model.py")
fly_eval = load("fly_eval",  EXPERIMENTS / "shared" / "code" / "fly_eval.py")

X      = step3.prepare_X(pd.read_parquet(DATA / "X.parquet"))   # X.parquet is the clean one now
labels = pd.read_parquet(DATA / "y.parquet")["label"].reindex(X.index)
folds  = pd.read_csv(DATA / "split.csv", index_col="gene_id")["fold"].reindex(X.index)
papers = pd.read_parquet(DATA / "gene_info.parquet").reindex(X.index)[
    "fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)

# ---- Train fold by fold (same loop as RF step 4) ----
scores = pd.DataFrame(index=X.index)
importance = pd.DataFrame(index=X.columns)
for trained_on in ["absolute_yes", "any_yes"]:
    y_all, keep = step3.make_training_target(labels, trained_on)
    col = f"score_trained_on_{trained_on}"
    scores[col] = float("nan")
    t0 = time.time()
    for k in range(5):
        train, test = keep & (folds != k), folds == k
        y_train = y_all.reindex(X.index[train])
        model = step3.make_model()
        model.fit(X[train], y_train)
        scores.loc[test, col] = model.predict_proba(X[test])[:, 1]
        importance[f"{trained_on}_fold{k}"] = model.feature_importances_
    print(f"trained on {trained_on}: 5 folds done in {time.time()-t0:.0f}s")
scores.join(labels).join(folds).to_csv(RESULTS / "rf_clean_out_of_fold_scores.csv")
importance.mean(axis=1).sort_values(ascending=False).rename("importance").to_csv(
    RESULTS / "rf_clean_feature_importance.csv")

# ---- Judge (appends to results_table.csv) --------------------------------
for trained_on in ["absolute_yes", "any_yes"]:
    print(f"\n=== Random Forest, clean X, trained on {trained_on} ===")
    fly_eval.evaluate(scores[f"score_trained_on_{trained_on}"], labels, folds, experiment=NAME,
                      trained_on=trained_on, notes="same forest as exp_1, clean X")

# ---- Side by side with the old forest run ----
table = pd.read_csv(fly_eval.RESULTS_TABLE)
both = table[table.experiment.isin(["exp_1_Random_Forest", NAME])].drop_duplicates(
    ["experiment", "trained_on", "judged_on"], keep="last")
print("\n=== Before (exp_1_Random_Forest, old X) vs after (clean X) ===")
print(both[["experiment", "trained_on", "judged_on", "avg_precision", "hits_in_top20_per_fold",
            "no_genes_avg_rank_pct"]].sort_values(["trained_on", "judged_on", "experiment"]).to_string(index=False))

# ---- Fame bands (hits = absolute_yes, trained on absolute_yes) ------------
band = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
is_hit = labels == "absolute_yes"
s = scores["score_trained_on_absolute_yes"]
rows = []
for b in [1, 2, 3, 4, 5]:
    m = band == b
    rows.append({"fame_band": b, "papers_range": f"{papers[m].min():.0f}-{papers[m].max():.0f}",
                 "hit_genes": int(is_hit[m].sum()),
                 "AP_random": round(float(is_hit[m].mean()), 3),
                 "AP_paper_count": round(float(average_precision_score(is_hit[m], papers[m])), 3),
                 "AP_forest_clean": round(float(average_precision_score(is_hit[m], s[m])), 3)})
bands = pd.DataFrame(rows)
print("\n=== Inside fame bands (1 = least famous, 5 = most famous) ===")
print(bands.to_string(index=False))
print(f"\nRank correlation with paper count: {s.corr(papers, method='spearman'):.2f}")
bands.to_csv(RESULTS / "rf_clean_within_fame_bands.csv", index=False)
