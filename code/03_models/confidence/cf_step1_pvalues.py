"""
CONFIDENCE, STEP 1: conformal p-values for every gene (the "how sure are we" number from Augie's proposal).

The question we can answer honestly:
    "Does this gene score like a real longevity gene?"
For each gene, p_hit = share of known longevity genes (absolute_yes) that score NO HIGHER than this gene.
    p_hit = (1 + number of known hits with score <= gene's score) / (number of known hits + 1)
  - p_hit near 1  -> the gene scores higher than almost every real hit
  - p_hit 0.10    -> only 10% of real hits score this low
The guarantee (conformal prediction): if a gene really IS a longevity gene like the known ones,
its p_hit falls below 0.10 at most 10% of the time. So at 90% confidence, a gene with p_hit <= 0.10
is "not hit-like"; a gene with p_hit > 0.10 cannot be ruled out.
What it does NOT say: the probability that the gene is a hit. With no reliable negatives, nobody can give that.

Scores = the combined ranking from shortlist step 1 (avg_pct, out-of-fold).
Two versions:
  - overall: compare with all 482 known hits
  - by fame band ("Mondrian"): compare only with known hits of similar fame. Fairer, because scores rise with fame.
The script first CHECKS the guarantee: each fold's known hits are scored against the hits of the other
folds, and the share with p_hit <= 0.10 should come out at about 0.10 or less.

Run in Jupyter (after shortlist steps 1 and 2):
    %run "F:/Fly Longevity Gene Prediction/Experiments/confidence/code/cf_step1_pvalues.py"
"""
from pathlib import Path
import numpy as np
import pandas as pd

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments"
RANKED  = EXPERIMENTS / "shortlist" / "results" / "all_genes_ranked.csv"
RESULTS = EXPERIMENTS / "confidence" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def p_values(scores, calibration):
    """p = (1 + #calibration <= score) / (n + 1), for each score."""
    cal = np.sort(np.asarray(calibration))
    return (1 + np.searchsorted(cal, np.asarray(scores), side="right")) / (len(cal) + 1)


g = pd.read_csv(RANKED, index_col=0)
hit = g["label"] == "absolute_yes"
print(f"Genes: {len(g):,}   known hits (absolute_yes): {hit.sum()}")

# 1. Check the guarantee on the known hits themselves (each fold against the other folds)
print("\n=== Check: share of known hits with p_hit <= alpha (should be about alpha or less) ===")
rows = []
for alpha in [0.05, 0.10, 0.20]:
    r = {"alpha": alpha}
    for version in ["overall", "by_band"]:
        fails = []
        for k in sorted(g["fold"].unique()):
            test = hit & (g["fold"] == k)
            cal  = hit & (g["fold"] != k)
            if version == "overall":
                p = p_values(g.loc[test, "avg_pct"], g.loc[cal, "avg_pct"])
            else:
                p = np.concatenate([p_values(g.loc[test & (g.fame_band == b), "avg_pct"],
                                             g.loc[cal & (g.fame_band == b), "avg_pct"])
                                    for b in range(1, 6)])
            fails.append(p <= alpha)
        r[version] = round(float(np.concatenate(fails).mean()), 3)
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

# 2. p-values for every gene, calibrated on ALL known hits
g["p_hit"] = p_values(g["avg_pct"], g.loc[hit, "avg_pct"])
g["p_hit_band"] = np.nan
for b in range(1, 6):
    m = g.fame_band == b
    g.loc[m, "p_hit_band"] = p_values(g.loc[m, "avg_pct"], g.loc[m & hit, "avg_pct"])
    print(f"band {b}: {int((m & hit).sum())} known hits used for calibration")
# for known hits, use the fold-out version so they are not compared with themselves
for k in sorted(g["fold"].unique()):
    test, cal = hit & (g["fold"] == k), hit & (g["fold"] != k)
    g.loc[test, "p_hit"] = p_values(g.loc[test, "avg_pct"], g.loc[cal, "avg_pct"])
    for b in range(1, 6):
        t, c = test & (g.fame_band == b), cal & (g.fame_band == b)
        g.loc[t, "p_hit_band"] = p_values(g.loc[t, "avg_pct"], g.loc[c, "avg_pct"])

g["hit_like_at_90pct"] = g["p_hit_band"] > 0.10
out = g[["gene_symbol", "label", "fame_band", "papers", "avg_pct", "p_hit", "p_hit_band", "hit_like_at_90pct"]]
out.to_csv(RESULTS / "conformal_p_values_all_genes.csv")

unk = g["label"] == "unknown"
print(f"\nUnknown genes that stay 'hit-like' at 90% confidence (by band): {int((unk & g.hit_like_at_90pct).sum()):,} of {int(unk.sum()):,}")
print(out[unk].groupby("fame_band")["hit_like_at_90pct"].agg(["sum", "count"]).rename(
    columns={"sum": "hit_like", "count": "unknown_genes"}).to_string())
print("\nSaved results\\conformal_p_values_all_genes.csv")
