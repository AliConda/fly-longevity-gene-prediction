"""
f1_train_score.py  (TEST_Python, exp_03)  - EXACT repeat of exp_01 (ageing, 3 ResNets) at FULL size 513 x 513.

Same: network design (exp_01 t2_model.py), training loop (exp_01 t3_train_score.py: Adam 0.001, hit weighting,
up to 40 epochs, stop after 6 without better AP on 15% of training families), family folds, labels, genes.
Only change: images are the original 513 x 513 maps (no shrinking), rebuilt batch by batch (f0).
BATCH below: 32 (exp_01 used 64, which does not fit the 16 GB GPU at 513; Amir approved 32). The only difference besides image size.
Each fold saved when done (re-run safe).

Run (GPU):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_03_three_resnets_513/code/f1_train_score.py" quick
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_03_three_resnets_513/code/f1_train_score.py"
"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

BATCH = 32                 # exp_01 used 64; 64 needs ~20 GB at 513, too big for the 16 GB GPU. 32 approved by Amir 2026-12-01
PREDICT_BATCH = 16         # scoring only (no learning), small so 513 images fit; does not change results

HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_03_three_resnets_513\code")   # copy in publication\python_code: points at the original folder
TP = HERE.parents[1]                                       # TEST_Python
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
t3 = _load("t3", TP / "exp_01_three_resnets" / "code" / "t3_train_score.py")   # brings t2 model + training loop
f0 = _load("f0", HERE / "f0_full_size_data.py")
t3.IMG, t3.BATCH = 513, BATCH                              # the only setting changed in the reused loop


def predict_small(model, X, idx):
    out = [model.predict_on_batch(t3.t2.to_inputs(X[idx[s:s + PREDICT_BATCH]])) for s in range(0, len(idx), PREDICT_BATCH)]
    return np.concatenate(out).ravel() if out else np.array([])
t3.predict = predict_small

QUICK = "quick" in sys.argv[1:]
RESULTS = HERE.parent / "results" / ("quick_test" if QUICK else "")
RESULTS.mkdir(parents=True, exist_ok=True)


def main():
    split = pd.read_csv(t3.ROOT / "Experiments" / "shared" / "data" / "split.csv", index_col="gene_id")
    labels = pd.read_csv(t3.ROOT / "data" / "processed" / "fly_gene_labels.csv", index_col="gene_id")["label"]
    idx = pd.read_csv(f0.MAPS / "index.csv")
    idx = idx[(idx.status == "ok") & idx.gene_id.isin(split.index)].drop_duplicates("gene_id")
    print(f"Main-project genes: {len(split):,}. With depth maps: {len(idx):,}. "
          f"Dropped (no AlphaFold structure): {len(split) - len(idx):,}")
    folds, max_epochs = [0, 1, 2, 3, 4], t3.MAX_EPOCHS
    if QUICK:                                              # 600 genes from the first 6 chunks only (fast to load)
        pool = idx[idx.chunk_file <= "chunk_0005.npz"]
        idx = pool.sample(min(600, len(pool)), random_state=0)
        folds, max_epochs = [0], 2
    gene_ids = idx.gene_id.values
    X = f0.FullSizeMaps(gene_ids)
    f0.check_exact(X, gene_ids)
    lab = labels.reindex(gene_ids).values
    y = (lab == "absolute_yes").astype(np.float32)
    fold = split.fold.reindex(gene_ids).values
    fam = split.family_id.reindex(gene_ids).values
    print(f"Hits (absolute_yes): {int(y.sum())}. Image size 513, batch {BATCH}"
          + (f".  QUICK TEST: {len(y)} genes, 1 fold, {max_epochs} epochs" if QUICK else ""))
    t0 = time.time()
    for k in folds:
        out = RESULTS / f"fold_{k}_scores.csv"
        if out.exists():
            print(f"fold {k} already done, skipped"); continue
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        scores, log, _ = t3.train_one_fold(X, y, fam, tr, te, k, max_epochs)
        pd.DataFrame(log).to_csv(RESULTS / f"fold_{k}_training_log.csv", index=False)
        pd.DataFrame({"gene_id": gene_ids[te], "score_3resnet": scores, "label": lab[te], "fold": k}).to_csv(out, index=False)
        ap = average_precision_score(y[te], scores) if y[te].sum() else float("nan")
        print(f"fold {k} done: test AP {ap:.3f} (random {y[te].mean():.3f}), {time.time() - t0:.0f} s so far")
    done = sorted(RESULTS.glob("fold_*_scores.csv"))
    if len(done) == len(folds):
        pd.concat([pd.read_csv(p) for p in done]).to_csv(RESULTS / "3resnet_out_of_fold_scores.csv", index=False)
        print("\nAll folds done -> now run f2_judge.py")


if __name__ == "__main__":
    main()
