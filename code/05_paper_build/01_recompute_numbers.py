"""Step 1. Recompute EVERY number used in the manuscript from the saved out-of-fold score files.
Nothing is retrained. Writes CSV tables to publication/tables/ and a plain-text log to publication/experiments/.
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/01_recompute_numbers.py"
"""
import json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from common import ROOT, EXP, NOV, PUB, fold_metrics, no_rank, within_fold_pct

T = PUB / "tables"; T.mkdir(parents=True, exist_ok=True)
LOG = PUB / "experiments"; LOG.mkdir(parents=True, exist_ok=True)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

# ---------- genes, labels, folds, paper counts
split = pd.read_csv(EXP / "shared/data/split.csv", index_col="gene_id")
info = pd.read_parquet(EXP / "shared/data/gene_info.parquet").set_index("gene_id") if "gene_id" in pd.read_parquet(EXP / "shared/data/gene_info.parquet").columns else pd.read_parquet(EXP / "shared/data/gene_info.parquet")
labels = info["label__label"]; papers = info["fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)
folds = split["fold"].reindex(labels.index)
ranked = pd.read_csv(EXP / "shortlist/results/all_genes_ranked.csv", index_col="gene_id")
band = ranked["fame_band"].reindex(labels.index)
say("genes", len(labels)); say(labels.value_counts().to_dict())

# ---------- every scored model
def col(path, c):
    d = pd.read_csv(EXP / path, index_col="gene_id"); return d[c]
base = pd.read_csv(EXP / "exp_0_baseline/results/baseline_scores.csv", index_col="gene_id")["score"]
models = {
 "Cousin rule (no learning)": base,
 "Paper count only": papers,
 "Random forest (untuned)": col("exp_1_Random_Forest/results/rf_clean_out_of_fold_scores.csv", "score_trained_on_absolute_yes"),
 "XGBoost (untuned)": col("exp_2d_XGB_clean_job/results/xgb_clean_job_out_of_fold_scores.csv", "score_trained_on_absolute_yes"),
 "RBF SVM (tuned)": col("exp_3_SVM/results/svm_tuned_ext_out_of_fold_scores.csv", "score_rbf_tuned"),
 "Neural network, flat (tuned)": col("exp_4_Deep_learning/results/dl_flat_out_of_fold_scores.csv", "score_flat"),
 "Neural network, branched (tuned)": col("exp_4_Deep_learning/results/dl_branched_out_of_fold_scores.csv", "score_branched"),
 "Linear SVM (tuned)": col("exp_3_SVM/results/svm_tuned_ext_out_of_fold_scores.csv", "score_linear_tuned"),
 "XGBoost (tuned)": col("exp_2e_XGB_tuning/results/xgb_tuned_out_of_fold_scores.csv", "score_xgb_tuned"),
}
leaky = {
 "Random forest, original inputs": col("exp_1_Random_Forest/results/rf_out_of_fold_scores.csv", "score_trained_on_absolute_yes"),
 "XGBoost (untuned), original job tags": col("exp_2_XGBOOST/results/xgb_out_of_fold_scores.csv", "score_trained_on_absolute_yes"),
}
for d in (models, leaky):
    for k in d: d[k] = d[k].reindex(labels.index)
# Ensembles: average of WITHIN-FOLD rank percentiles (the same rule the shortlist uses)
pX, pS, pN = (within_fold_pct(models[m], folds) for m in ["XGBoost (tuned)", "Linear SVM (tuned)", "Neural network, branched (tuned)"])
ens2 = (pX + pS) / 2; ens3 = (pX + pS + pN) / 3
models["Ensemble: XGBoost + linear SVM"] = ens2
models["Ensemble: XGBoost + linear SVM + branched network"] = ens3
# for reference: percentiles over all genes (used in the old reports 13/14)
allp = lambda m: models[m].rank(pct=True)
ens2_all = (allp("XGBoost (tuned)") + allp("Linear SVM (tuned)")) / 2
ens3_all = (allp("XGBoost (tuned)") + allp("Linear SVM (tuned)") + allp("Neural network, branched (tuned)")) / 3

rows = []; perfold = {}
rnd = fold_metrics(papers, labels, folds)  # just for the random level
rows.append(dict(model="Random ordering", ap_mean=rnd.rand.mean(), ap_sd=np.nan, top20=None, rec5=0.05, no_rank=0.5, spearman_papers=np.nan))
for name, s in list(models.items()) + list(leaky.items()):
    m = fold_metrics(s, labels, folds); perfold[name] = m.ap.values
    rows.append(dict(model=name, ap_mean=m.ap.mean(), ap_sd=m.ap.std(), top20=m.top20.mean(), rec5=m.rec5.mean(),
                     no_rank=no_rank(s, labels), spearman_papers=spearmanr(s, papers, nan_policy="omit")[0] if name != "Paper count only" else 1.0,
                     group="before leak removal" if name in leaky else "clean"))
main = pd.DataFrame(rows)
main.to_csv(T / "Table3_model_performance.csv", index=False)
say("\nMAIN TABLE\n" + main.round(4).to_string(index=False))
say("expected random top20 per fold:", round(float((20 * (labels == 'absolute_yes').groupby(folds).mean()).mean()), 2))
for nm, s in [("ens2 all-gene pct", ens2_all), ("ens3 all-gene pct", ens3_all)]:
    m = fold_metrics(s, labels, folds); say(nm, round(m.ap.mean(), 4), round(m.ap.std(), 4))
pd.DataFrame(perfold, index=[f"fold_{k}" for k in sorted(folds.unique())]).T.to_csv(T / "per_fold_AP.csv")

# ---------- correlations between the three tuned models
tri = pd.DataFrame({"XGB": models["XGBoost (tuned)"], "SVM": models["Linear SVM (tuned)"], "NN": models["Neural network, branched (tuned)"]})
say("\nSpearman among tuned models\n" + tri.corr("spearman").round(3).to_string())

# ---------- fame bands (pooled out-of-fold scores)
brows = []
for b in sorted(band.dropna().unique()):
    g = band == b; y = labels[g] == "absolute_yes"
    r = dict(band=int(b), genes=int(g.sum()), strong_pos=int(y.sum()), papers_min=int(papers[g].min()), papers_max=int(papers[g].max()), random=y.mean())
    for nm, s in [("paper_count", papers), ("xgb_tuned", models["XGBoost (tuned)"]), ("linear_svm_tuned", models["Linear SVM (tuned)"]),
                  ("branched_nn", models["Neural network, branched (tuned)"]), ("ensemble3", ens3)]:
        r[nm] = average_precision_score(y, s[g])
    brows.append(r)
bands = pd.DataFrame(brows); bands.to_csv(T / "Table4_fame_bands.csv", index=False)
say("\nFAME BANDS\n" + bands.round(3).to_string(index=False))

# ---------- bootstrap CIs (genes resampled within fold x label strata)
rng = np.random.default_rng(42)
strata = pd.Series(list(zip(folds, labels == "absolute_yes")), index=labels.index)
groups = [np.where(strata.values == np.array([s], dtype=object)[0])[0] for s in []]
idx_by = {s: np.flatnonzero((folds.values == s[0]) & ((labels.values == "absolute_yes") == s[1])) for s in set(strata)}
yv = (labels == "absolute_yes").values; fv = folds.values
def ap_folds(score, ix):
    return np.mean([average_precision_score(yv[ix][fv[ix] == k], score[ix][fv[ix] == k]) for k in sorted(set(fv))])
def boot(a, b, mask=None, n=1000, per_fold=True):
    a, b = a.values, b.values; d = []
    for _ in range(n):
        ix = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx_by.values()])
        if mask is not None: ix = ix[mask[ix]]
        if per_fold: d.append(ap_folds(a, ix) - ap_folds(b, ix))
        else: d.append(average_precision_score(yv[ix], a[ix]) - average_precision_score(yv[ix], b[ix]))
    return np.percentile(d, [2.5, 97.5])
ci = []
for nm in ["Ensemble: XGBoost + linear SVM + branched network", "XGBoost (tuned)", "Linear SVM (tuned)", "Neural network, branched (tuned)"]:
    lo, hi = boot(models[nm], papers); ci.append(dict(comparison=f"{nm} minus paper count", lo=lo, hi=hi))
for b in [3, 4, 5]:
    lo, hi = boot(ens3, papers, mask=(band == b).values, per_fold=False); ci.append(dict(comparison=f"Ensemble minus paper count, band {b}", lo=lo, hi=hi))
# CI of the ensemble AP itself
e = []
for _ in range(1000):
    ix = np.concatenate([rng.choice(v, len(v), replace=True) for v in idx_by.values()]); e.append(ap_folds(ens3.values, ix))
ci.append(dict(comparison="Ensemble AP", lo=np.percentile(e, 2.5), hi=np.percentile(e, 97.5)))
ci = pd.DataFrame(ci); ci.to_csv(T / "bootstrap_CIs.csv", index=False); say("\nBOOTSTRAP 95% CI\n" + ci.round(3).to_string(index=False))

# ---------- 3D shape descriptors (exp_5): like-for-like on genes with all 16 values
srows = []; sh = {}
for nm, f in [("Linear SVM, tuned", "svm"), ("XGBoost, tuned", "xgb"), ("Branched network, tuned", "dl")]:
    d = pd.read_csv(EXP / f"exp_5_3D_shape/results/{f}_tuned_shape_out_of_fold_scores.csv", index_col="gene_id"); sh[f] = d
    a, b = fold_metrics(d.without_shape, d.label, d.fold), fold_metrics(d.with_shape, d.label, d.fold)
    srows.append(dict(model=nm, ap_without=a.ap.mean(), sd_without=a.ap.std(), ap_with=b.ap.mean(), sd_with=b.ap.std(),
                      top20_without=a.top20.mean(), top20_with=b.top20.mean(), folds_improved=int((b.ap.values > a.ap.values).sum())))
d0 = sh["svm"]; g = d0.index
for w in ["without_shape", "with_shape"]:
    pass
ens_wo = sum(within_fold_pct(sh[f].without_shape.reindex(g), d0.fold) for f in sh) / 3
ens_wi = sum(within_fold_pct(sh[f].with_shape.reindex(g), d0.fold) for f in sh) / 3
a, b = fold_metrics(ens_wo, d0.label, d0.fold), fold_metrics(ens_wi, d0.label, d0.fold)
srows.append(dict(model="Average of the three rankings", ap_without=a.ap.mean(), sd_without=a.ap.std(), ap_with=b.ap.mean(), sd_with=b.ap.std(),
                  top20_without=a.top20.mean(), top20_with=b.top20.mean(), folds_improved=int((b.ap.values > a.ap.values).sum())))
pc = fold_metrics(papers.reindex(g), d0.label, d0.fold)
shape = pd.DataFrame(srows); shape.to_csv(T / "Table5_shape_descriptors.csv", index=False)
say(f"\nSHAPE (n={len(g)}, strong pos={int((d0.label=='absolute_yes').sum())}, random {pc.rand.mean():.4f}, paper count {pc.ap.mean():.4f})\n" + shape.round(4).to_string(index=False))

# ---------- Nov3D depth-map experiments
n3 = pd.read_csv(NOV / "exp_03_three_resnets_513/results/3resnet_out_of_fold_scores.csv", index_col="gene_id")
m3 = fold_metrics(n3.score_3resnet, n3.label, n3.fold)
n4 = pd.read_csv(NOV / "exp_04_enzyme_sanity_513/results/enzyme_out_of_fold_scores.csv", index_col="gene_id")
idx = pd.read_csv(ROOT / "Nov3D/depth_maps_513/data/index.csv").drop_duplicates("gene_id").set_index("gene_id")
lencol = [c for c in idx.columns if "amino" in c.lower()][0]
auc = [roc_auc_score(n4.enzyme[n4.fold == k], n4.score_enzyme[n4.fold == k]) for k in sorted(n4.fold.unique())]
apz = [average_precision_score(n4.enzyme[n4.fold == k], n4.score_enzyme[n4.fold == k]) for k in sorted(n4.fold.unique())]
L = idx[lencol].reindex(n4.index)
auc_len = [roc_auc_score(n4.enzyme[n4.fold == k], L[n4.fold == k]) for k in sorted(n4.fold.unique())]
nrows = [dict(experiment="3-ResNet on depth maps (513), ageing", genes=len(n3), positives=int((n3.label == "absolute_yes").sum()),
              metric="AP", value=m3.ap.mean(), sd=m3.ap.std(), reference=m3.rand.mean(), top20=m3.top20.mean()),
         dict(experiment="3-ResNet on depth maps (513), enzyme", genes=len(n4), positives=int(n4.enzyme.sum()),
              metric="ROC AUC", value=np.mean(auc), sd=np.std(auc, ddof=1), reference=0.5, top20=np.nan),
         dict(experiment="3-ResNet on depth maps (513), enzyme", genes=len(n4), positives=int(n4.enzyme.sum()),
              metric="AP", value=np.mean(apz), sd=np.std(apz, ddof=1), reference=n4.enzyme.groupby(n4.fold).mean().mean(), top20=np.nan),
         dict(experiment="Protein length alone, enzyme", genes=len(n4), positives=int(n4.enzyme.sum()),
              metric="ROC AUC", value=np.mean(auc_len), sd=np.std(auc_len, ddof=1), reference=0.5, top20=np.nan)]
f5 = NOV / "exp_05_net_features_into_xgb/results/xgb_with_without_net_out_of_fold_scores.csv"
if f5.exists():
    n5 = pd.read_csv(f5, index_col="gene_id"); say("exp05 columns", list(n5.columns))
    for c in [c for c in n5.columns if c not in ("label", "fold")]:
        m = fold_metrics(n5[c], n5.label, n5.fold)
        nrows.append(dict(experiment=f"Tuned XGBoost, {c}", genes=len(n5), positives=int((n5.label == "absolute_yes").sum()),
                          metric="AP", value=m.ap.mean(), sd=m.ap.std(), reference=m.rand.mean(), top20=m.top20.mean(), per_fold=list(np.round(m.ap.values, 4))))
nov = pd.DataFrame(nrows); nov.to_csv(T / "Table6_depth_map_experiments.csv", index=False)
say("\nNOV3D\n" + nov.round(4).to_string(index=False)); say("enzyme per-fold AUC", np.round(auc, 3), "length", np.round(auc_len, 3))

(LOG / "01_recompute_numbers_log.txt").write_text("\n".join(log), encoding="utf-8")
print("\nSaved tables to", T)
