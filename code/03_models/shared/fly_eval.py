"""
Shared scoring rules. Every experiment calls these, so all results are comparable.

A "score" = one number per gene, higher = more likely a longevity gene.
We only judge the ORDER of genes (who is near the top), never accuracy.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction\Experiments")
RESULTS_TABLE = EXPERIMENTS / "results_table.csv"

# Two ways to say what counts as a "hit":
TARGETS = {
    "absolute_yes": ["absolute_yes"],               # strongest evidence only
    "any_yes":      ["absolute_yes", "yes"],        # strong + "only shortened"
}


def rank_genes(scores, seed=0):
    """Order genes best-first. Ties are broken randomly (fixed seed) so ties can't flatter a model."""
    tiebreak = np.random.default_rng(seed).random(len(scores))
    order = np.lexsort((tiebreak, -scores.values))
    return scores.index[order]


def score_one_fold(scores, labels, hit_labels, top_n=20, top_pct=0.05):
    """scores, labels: pandas Series for the genes of ONE test fold."""
    is_hit = labels.isin(hit_labels)
    ranked = rank_genes(scores)
    top_k = int(round(top_pct * len(ranked)))
    return {
        "avg_precision":      average_precision_score(is_hit, scores),
        "avg_precision_random": is_hit.mean(),          # what a coin toss would get
        "hits_in_top20":      is_hit[ranked[:top_n]].sum(),
        "recall_top5pct":     is_hit[ranked[:top_k]].sum() / is_hit.sum(),
    }


def evaluate(scores, labels, folds, experiment, trained_on, notes=""):
    """Score every test fold, print a summary, append to results_table.csv.
    scores, labels, folds: Series indexed by gene_id (scores = out-of-fold scores)."""
    rows = []
    for target, hit_labels in TARGETS.items():
        per_fold = pd.DataFrame([
            score_one_fold(scores[folds == k], labels[folds == k], hit_labels)
            for k in sorted(folds.unique())
        ])
        # Where do the 13 "no effect" genes land? Percentile rank: 0 = top, 1 = bottom, 0.5 = random.
        pct = pd.Series(np.arange(len(scores)) / (len(scores) - 1), index=rank_genes(scores))
        rows.append({
            "experiment": experiment,
            "trained_on": trained_on,
            "judged_on": target,
            "avg_precision": round(float(per_fold.avg_precision.mean()), 4),
            "avg_precision_sd": round(float(per_fold.avg_precision.std()), 4),
            "avg_precision_random": round(float(per_fold.avg_precision_random.mean()), 4),
            "hits_in_top20_per_fold": round(float(per_fold.hits_in_top20.mean()), 1),
            "recall_top5pct": round(float(per_fold.recall_top5pct.mean()), 3),
            "no_genes_avg_rank_pct": round(float(pct[labels[labels == "no"].index].mean()), 3),
            "notes": notes,
            "data_version": "clean",   # X from shared step 1 after the job-tag cleanup (2026-11-28)
        })
    out = pd.DataFrame(rows)
    print(out.drop(columns=["notes"]).to_string(index=False))

    out.to_csv(RESULTS_TABLE, mode="a", index=False, header=not RESULTS_TABLE.exists())
    print("\nAppended", len(out), "rows to", RESULTS_TABLE)
    return out
