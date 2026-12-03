"""
g1_train_score.py  (TEST_Python, exp_04)  - EXACT repeat of exp_02 (enzyme sanity check) at FULL size 513 x 513.

Same as exp_02: enzyme labels (exp_02 results/enzyme_labels.csv), network, training loop, family folds, genes.
Only change: original 513 x 513 maps (exp_03 f0 rebuilds them batch by batch). BATCH 64 = same as before.

Run (GPU):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_04_enzyme_sanity_513/code/g1_train_score.py" quick
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_04_enzyme_sanity_513/code/g1_train_score.py"
"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_04_enzyme_sanity_513\code")   # copy in publication\python_code: points at the original folder
TP = HERE.parents[1]
spec = importlib.util.spec_from_file_location("f1", TP / "exp_03_three_resnets_513" / "code" / "f1_train_score.py")
f1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f1)    # same 513 setup: t3 loop, BATCH, small predict
t3, f0 = f1.t3, f1.f0
QUICK = "quick" in sys.argv[1:]
RESULTS = HERE.parent / "results" / ("quick_test" if QUICK else "")
RESULTS.mkdir(parents=True, exist_ok=True)


def main():
    split = pd.read_csv(t3.ROOT / "Experiments" / "shared" / "data" / "split.csv", index_col="gene_id")
    enz = pd.read_csv(TP / "exp_02_enzyme_sanity" / "results" / "enzyme_labels.csv", index_col="gene_id")["enzyme"]
    idx = pd.read_csv(f0.MAPS / "index.csv")
    idx = idx[(idx.status == "ok") & idx.gene_id.isin(split.index)].drop_duplicates("gene_id")
    n_maps = len(idx)
    idx = idx[idx.gene_id.isin(enz.index)]
    print(f"Main-project genes with maps: {n_maps:,}. Of those with a known function (used): {len(idx):,}")
    folds, max_epochs = [0, 1, 2, 3, 4], t3.MAX_EPOCHS
    if QUICK:
        pool = idx[idx.chunk_file <= "chunk_0005.npz"]
        idx = pool.sample(min(600, len(pool)), random_state=0)
        folds, max_epochs = [0], 2
    gene_ids = idx.gene_id.values
    X = f0.FullSizeMaps(gene_ids)
    f0.check_exact(X, gene_ids)
    y = enz.reindex(gene_ids).values.astype(np.float32)
    fold = split.fold.reindex(gene_ids).values
    fam = split.family_id.reindex(gene_ids).values
    print(f"Enzymes: {int(y.sum()):,} ({100 * y.mean():.0f}%). Image size 513, batch {f1.BATCH}"
          + (f".  QUICK TEST: {len(y)} genes, 1 fold, {max_epochs} epochs" if QUICK else ""))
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
        print("\nAll folds done -> now run g2_judge.py")


if __name__ == "__main__":
    main()
