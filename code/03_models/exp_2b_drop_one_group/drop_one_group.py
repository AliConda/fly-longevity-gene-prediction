"""
EXPERIMENT 2b: which feature group is XGBoost really leaning on? (hunting for hidden cheats)

Same XGBoost, same settings, same 5 folds, trained on absolute_yes. Run 13 times:
  - "full":            all features (reference)
  - "without <group>": that whole group removed
  - "only <group>":    nothing but that group

If one group is a hidden cheat, removing it makes the score collapse,
and "only that group" scores suspiciously high.

Run in Jupyter (after XGBoost step 3):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_2b_drop_one_group/code/drop_one_group.py"
Takes ~10 minutes on the GPU (13 runs x 5 folds).
"""
import importlib.util, io, contextlib, time
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_2b_drop_one_group" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
step3    = load("xgb_step3", EXPERIMENTS / "exp_2_XGBOOST" / "code" / "xgb_step3_model.py")
fly_eval = load("fly_eval",  EXPERIMENTS / "shared" / "code" / "fly_eval.py")

X      = pd.read_parquet(DATA / "X.parquet")
labels = pd.read_parquet(DATA / "y.parquet")["label"]
folds  = pd.read_csv(DATA / "split.csv", index_col="gene_id")["fold"].reindex(labels.index)
papers = pd.read_parquet(DATA / "gene_info.parquet").reindex(labels.index)[
    "fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)
band   = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])

# Feature group = the prefix before "__". has__protein_ai belongs with protein_ai.
group_of = pd.Series({c: ("protein_ai" if c == "has__protein_ai" else c.split("__")[0]) for c in X.columns})
groups = ["protein_ai", "job", "body_map", "location", "friends", "cousins"]

y_all, keep = step3.make_training_target(labels, "absolute_yes")
is_hit = labels == "absolute_yes"

def out_of_fold_scores(cols):
    """Train on 4 folds, score the 5th, rotate. Returns one score per gene."""
    scores = pd.Series(float("nan"), index=labels.index)
    for k in range(5):
        train, test = keep & (folds != k), folds == k
        y_train = y_all.reindex(X.index[train])
        model = step3.make_model(n_hits=int(y_train.sum()), n_misses=int((y_train == 0).sum()))
        model.fit(X.loc[train, cols], y_train)
        model.set_params(device="cpu")          # predict on CPU: data is on CPU, so no warning
        scores[test] = model.predict_proba(X.loc[test, cols])[:, 1]
    return scores

runs = [("full", list(X.columns))]
runs += [(f"without {g}", list(group_of.index[group_of != g])) for g in groups]
runs += [(f"only {g}",    list(group_of.index[group_of == g])) for g in groups]

rows = []
for name, cols in runs:
    t0 = time.time()
    s = out_of_fold_scores(cols)
    per_fold = pd.DataFrame([fly_eval.score_one_fold(s[folds == k], labels[folds == k], ["absolute_yes"])
                             for k in range(5)])
    row = {"run": name, "features": len(cols),
           "AP": round(float(per_fold.avg_precision.mean()), 4),
           "hits_top20": round(float(per_fold.hits_in_top20.mean()), 1)}
    for b in [3, 4, 5]:
        m = band == b
        row[f"AP_band{b}"] = round(float(average_precision_score(is_hit[m], s[m])), 3)
    rows.append(row)
    # also append to the shared results table (quietly)
    with contextlib.redirect_stdout(io.StringIO()):
        fly_eval.evaluate(s, labels, folds, experiment=f"exp_2b_xgb_{name.replace(' ', '_')}",
                          trained_on="absolute_yes", notes="drop-one / only-one feature group")
    print(f"{name:22s} {len(cols):5d} features  AP {row['AP']:.3f}  ({time.time()-t0:.0f}s)")

out = pd.DataFrame(rows)
out.insert(3, "AP_change_vs_full", (out.AP - out.AP[0]).round(4))
print("\nHits = absolute_yes. Random AP = 0.034. Fame bands: 3 = middle, 5 = most famous.")
print(out.to_string(index=False))
out.to_csv(RESULTS / "drop_one_group.csv", index=False)
print("\nSaved", RESULTS / "drop_one_group.csv")
