"""
e2_train_score.py  (TEST_Python, exp_02 sanity check)  - SAME network, SAME 128 images, SAME family folds as exp_01,
only the question changes: "is it an enzyme?" instead of "is it an ageing gene?".

Reuses exp_01 code unchanged: t2_model.py (the 3 ResNets) and the training loop in t3_train_score.py
(early stopping on 15% of training families, class weighting, best epoch kept).
Genes: main-project genes with depth maps AND a known molecular function (e1).
Each fold saved when done (re-run safe).

Run (GPU):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_02_enzyme_sanity/code/e2_train_score.py"
Quick smoke test (600 genes, 1 fold, 2 epochs -> results/quick_test):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_02_enzyme_sanity/code/e2_train_score.py" quick
"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_02_enzyme_sanity\code")   # copy in publication\python_code: points at the original folder
EXP01 = HERE.parents[1] / "exp_01_three_resnets" / "code"
spec = importlib.util.spec_from_file_location("t3", EXP01 / "t3_train_score.py")
t3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t3)       # brings t2 model + training loop
QUICK = "quick" in sys.argv[1:]
RESULTS = HERE.parent / "results" / ("quick_test" if QUICK else "")
RESULTS.mkdir(parents=True, exist_ok=True)


def load_data():
    split = pd.read_csv(t3.ROOT / "Experiments" / "shared" / "data" / "split.csv", index_col="gene_id")
    enz = pd.read_csv(HERE.parent / "results" / "enzyme_labels.csv", index_col="gene_id")["enzyme"]
    genes = pd.read_csv(t3.IMAGES / "genes.csv")
    n_maps = genes.gene_id.isin(split.index).sum()
    genes = genes[genes.gene_id.isin(enz.index)].reset_index(drop=True)
    print(f"Main-project genes with maps: {n_maps:,}. Of those with a known function (used): {len(genes):,}")
    X = np.zeros((len(genes), 6, t3.IMG, t3.IMG), dtype=np.int16)
    for f, part in genes.groupby("image_file"):
        X[part.index.values] = np.load(t3.IMAGES / f, mmap_mode="r")[part.position.values]
    y = enz.reindex(genes.gene_id).values.astype(np.float32)
    print(f"Enzymes: {int(y.sum()):,} ({100 * y.mean():.0f}%)   not enzymes: {int((y == 0).sum()):,}")
    return (genes.gene_id.values, X, y, split.fold.reindex(genes.gene_id).values,
            split.family_id.reindex(genes.gene_id).values)


def main():
    gene_ids, X, y, fold, fam = load_data()
    folds, max_epochs = [0, 1, 2, 3, 4], t3.MAX_EPOCHS
    if QUICK:
        keep = np.random.default_rng(0).permutation(len(y))[:600]
        gene_ids, X, y, fold, fam = gene_ids[keep], X[keep], y[keep], fold[keep], fam[keep]
        folds, max_epochs = [0], 2
        print(f"QUICK TEST: {len(y)} genes, 1 fold, {max_epochs} epochs")
    t0 = time.time()
    for k in folds:
        out = RESULTS / f"fold_{k}_scores.csv"
        if out.exists():
            print(f"fold {k} already done, skipped"); continue
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        scores, log, _ = t3.train_one_fold(X, y, fam, tr, te, k, max_epochs)
        pd.DataFrame(log).to_csv(RESULTS / f"fold_{k}_training_log.csv", index=False)
        pd.DataFrame({"gene_id": gene_ids[te], "score_enzyme": scores, "enzyme": y[te].astype(int), "fold": k}).to_csv(out, index=False)
        print(f"fold {k} done: test AP {average_precision_score(y[te], scores):.3f} (random {y[te].mean():.3f}), "
              f"ROC AUC {roc_auc_score(y[te], scores):.3f} (random 0.5), {time.time() - t0:.0f} s so far")
    done = sorted(RESULTS.glob("fold_*_scores.csv"))
    if len(done) == len(folds):
        pd.concat([pd.read_csv(p) for p in done]).to_csv(RESULTS / "enzyme_out_of_fold_scores.csv", index=False)
        print(f"\nAll folds done -> now run e3_judge.py")


if __name__ == "__main__":
    main()
