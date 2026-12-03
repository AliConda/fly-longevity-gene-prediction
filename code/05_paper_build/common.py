"""Shared helpers for the publication scripts.
ROOT = project folder. Default is Amir's F: path; pass another path as the first argument to run elsewhere."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else Path(r"F:\Fly Longevity Gene Prediction")
EXP = ROOT / "Experiments"
NOV = ROOT / "Nov3D" / "TEST_Python"
PUB = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "publication"


def rank_genes(scores, seed=0):
    """Same tie rule as Experiments/shared/code/fly_eval.py."""
    tiebreak = np.random.default_rng(seed).random(len(scores))
    order = np.lexsort((tiebreak, -scores.values))
    return scores.index[order]


def fold_metrics(scores, labels, folds, hit=("absolute_yes",)):
    """Per-fold AP, hits in top 20, recall top 5%, as in fly_eval.score_one_fold."""
    out = []
    for k in sorted(folds.unique()):
        s, l = scores[folds == k], labels[folds == k]
        y = l.isin(hit)
        r = rank_genes(s)
        top_k = int(round(0.05 * len(r)))
        out.append(dict(fold=k, ap=average_precision_score(y, s), rand=y.mean(),
                        top20=int(y[r[:20]].sum()), rec5=y[r[:top_k]].sum() / y.sum()))
    return pd.DataFrame(out)


def no_rank(scores, labels):
    pct = pd.Series(np.arange(len(scores)) / (len(scores) - 1), index=rank_genes(scores))
    return float(pct[labels[labels == "no"].index].mean())


def within_fold_pct(scores, folds):
    """Percentile of each score within its own test fold (1 = top)."""
    return scores.groupby(folds).rank(pct=True)
