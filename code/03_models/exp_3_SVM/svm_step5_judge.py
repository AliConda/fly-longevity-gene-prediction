"""
EXPERIMENT 3, STEP 5: judge both SVMs (same rules as every model), compare with the other clean results,
and run the fame check (rank correlation with paper count + AP inside 5 fame bands).

Run in Jupyter (after step 4):
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_3_SVM/code/svm_step5_judge.py"
"""
import importlib.util
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_3_SVM" / "results"

_spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
fly_eval = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fly_eval)

oof = pd.read_csv(RESULTS / "svm_out_of_fold_scores.csv", index_col="gene_id")
labels, folds = oof["label"], oof["fold"]
papers = pd.read_parquet(DATA / "gene_info.parquet").reindex(oof.index)[
    "fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)

# ---- Judge each SVM x training version (appends to results_table.csv) ----
for kind in ["linear", "rbf"]:
    for trained_on in ["absolute_yes", "any_yes"]:
        print(f"\n=== SVM {kind}, trained on {trained_on} ===")
        fly_eval.evaluate(oof[f"score_{kind}_trained_on_{trained_on}"], labels, folds,
                          experiment=f"exp_3_SVM_{kind}", trained_on=trained_on,
                          notes="linear: LinearSVC C=0.001" if kind == "linear"
                                else "rbf: median fill, scale, PCA 100, SVC C=1")

# ---- All clean results side by side (hits = absolute_yes) ----
table = pd.read_csv(fly_eval.RESULTS_TABLE)
clean = table[table.data_version.astype(str).str.startswith(("clean", "n/a")) &
              (table.judged_on == "absolute_yes")].drop_duplicates(
              ["experiment", "trained_on", "judged_on"], keep="last")
print("\n=== All clean results, hits = absolute_yes (random AP = 0.034) ===")
print(clean[["experiment", "trained_on", "avg_precision", "hits_in_top20_per_fold",
             "no_genes_avg_rank_pct"]].sort_values("avg_precision", ascending=False).to_string(index=False))

# ---- Fame check (trained on absolute_yes, hits = absolute_yes) ----
band = pd.qcut(papers.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
is_hit = labels == "absolute_yes"
rows = []
for b in [1, 2, 3, 4, 5]:
    m = band == b
    r = {"fame_band": b, "papers_range": f"{papers[m].min():.0f}-{papers[m].max():.0f}",
         "hit_genes": int(is_hit[m].sum()),
         "AP_random": round(float(is_hit[m].mean()), 3),
         "AP_paper_count": round(float(average_precision_score(is_hit[m], papers[m])), 3)}
    for kind in ["linear", "rbf"]:
        r[f"AP_svm_{kind}"] = round(float(average_precision_score(
            is_hit[m], oof[f"score_{kind}_trained_on_absolute_yes"][m])), 3)
    rows.append(r)
bands = pd.DataFrame(rows)
print("\n=== Inside fame bands (1 = least famous, 5 = most famous) ===")
print(bands.to_string(index=False))
for kind in ["linear", "rbf"]:
    rho = oof[f"score_{kind}_trained_on_absolute_yes"].corr(papers, method="spearman")
    print(f"Rank correlation with paper count, SVM {kind}: {rho:.2f}")
bands.to_csv(RESULTS / "svm_within_fame_bands.csv", index=False)
print("\nSaved", RESULTS / "svm_within_fame_bands.csv")
