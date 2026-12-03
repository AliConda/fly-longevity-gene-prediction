"""
Shared helpers for exp_4 deep learning (loaded by steps 3, 4 and 5). Not run on its own.
Data loading, feature groups, preprocessing (fitted on training genes only), the settings grid,
and the nested family-fold cross-validation loop.
"""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import average_precision_score

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments"
DATA    = EXPERIMENTS / "shared" / "data"
RESULTS = EXPERIMENTS / "exp_4_Deep_learning" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Settings tried inside the training folds (8 combinations)
GRID = [{"dropout": d, "l2": l2, "width": w}
        for d in (0.3, 0.5) for l2 in (1e-4, 1e-3) for w in (32, 64)]
N_SEEDS    = 5      # final model = average of 5 networks with different random starts
MAX_EPOCHS = 200
PATIENCE   = 15     # stop when validation PR-AUC has not improved for 15 epochs
BATCH      = 256
LR         = 1e-3
VAL_SHARE  = 0.15   # share of training FAMILIES held out for early stopping


def load():
    X      = pd.read_parquet(DATA / "X.parquet")                       # clean X
    labels = pd.read_parquet(DATA / "y.parquet")["label"].reindex(X.index)
    split  = pd.read_csv(DATA / "split.csv", index_col="gene_id").reindex(X.index)
    papers = pd.read_parquet(DATA / "gene_info.parquet").reindex(X.index)[
        "fame_BIAS_CHECK_ONLY__papers_mentioning_gene"].astype(float)
    return X, labels, split["fold"], split["family_id"], papers


def feature_groups(columns):
    """Column positions for the three branches."""
    cols = pd.Index(columns)
    protein = np.where(cols.str.startswith("protein_ai__"))[0]
    job     = np.where(cols.str.startswith("job__"))[0]
    other   = np.setdiff1d(np.arange(len(cols)), np.concatenate([protein, job]))
    return {"protein_ai": protein, "job": job, "other": other}


class Prep:
    """Median fill + scaling, learned from training genes only. Job tags stay 0/1."""
    def __init__(self, groups):
        self.groups = groups
    def fit(self, A):
        self.med = np.nanmedian(A, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        B = np.where(np.isnan(A), self.med, A)
        self.mu, self.sd = B.mean(axis=0), B.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        self.mu[self.groups["job"]], self.sd[self.groups["job"]] = 0.0, 1.0
        return self
    def transform(self, A):
        B = (np.where(np.isnan(A), self.med, A) - self.mu) / self.sd
        B = B.astype(np.float32)
        return {g: B[:, idx] for g, idx in self.groups.items()}


def load_fly_eval():
    spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _fit_once(fit_predict, arch, params, A, y, fam, tr, pred_sets, groups, seed):
    """Hold out 15% of the training families for early stopping, then train one network."""
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_SHARE, random_state=seed)
    a, b = next(gss.split(tr, groups=fam[tr]))
    fit_idx, val_idx = tr[a], tr[b]
    prep = Prep(groups).fit(A[fit_idx])
    return fit_predict(arch, params,
                       prep.transform(A[fit_idx]), y[fit_idx],
                       prep.transform(A[val_idx]), y[val_idx],
                       [prep.transform(A[p]) for p in pred_sets], seed)


def nested_cv(fit_predict, arch, X, labels, folds, family):
    A   = X.to_numpy(dtype=np.float64)
    y   = (labels == "absolute_yes").to_numpy().astype(np.float32)
    fam = family.to_numpy()
    keep = (labels != "yes").to_numpy()                  # absolute_yes vs unknown + no
    fold = folds.to_numpy()
    groups = feature_groups(X.columns)
    scores = np.full(len(A), np.nan)
    chosen = []
    for k in range(5):
        train = np.where(keep & (fold != k))[0]
        test  = np.where(fold == k)[0]
        # inner tuning: 3 family folds inside the training genes
        inner = list(GroupKFold(n_splits=3).split(train, groups=fam[train]))
        results = []
        for params in GRID:
            aps = []
            for i, (a, b) in enumerate(inner):
                (p,), _ = _fit_once(fit_predict, arch, params, A, y, fam, train[a], [train[b]], groups, seed=i)
                aps.append(average_precision_score(y[train[b]], p))
            results.append((float(np.mean(aps)), params))
            print(f"  fold {k}  {params}  inner AP {np.mean(aps):.3f}")
        best_ap, best = max(results, key=lambda r: r[0])
        # final: refit best setting on all training folds, 5 random starts, average
        preds, epochs = [], []
        for s in range(N_SEEDS):
            (p,), ep = _fit_once(fit_predict, arch, best, A, y, fam, train, [test], groups, seed=100 + s)
            preds.append(p); epochs.append(ep)
        scores[test] = np.mean(preds, axis=0)
        chosen.append({"outer_fold": k, **best, "inner_AP": round(best_ap, 4),
                       "epochs_used": "/".join(map(str, epochs))})
        print(f"outer fold {k}: best {best}  inner AP {best_ap:.3f}  epochs {epochs}")
    return pd.Series(scores, index=X.index), pd.DataFrame(chosen)
