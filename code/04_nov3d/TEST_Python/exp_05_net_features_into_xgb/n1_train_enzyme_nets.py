"""
n1_train_enzyme_nets.py  (TEST_Python, exp_05)  - retrain the exp_04 ENZYME network once per family fold and SAVE it.

Why retrain: exp_04 never saved its trained networks (only the scores), so the weights are gone.
This is exp_04 again, unchanged: same enzyme labels (8,960 genes with maps and a known function), same network
(exp_01 t2_model.py), same training loop (exp_01 t3_train_score.py), 513 maps, batch 32, same 5 family folds.
Network k is trained on folds other than k, so it NEVER sees any gene of fold k (nor its family).
The only new thing: after training, the best epoch's weights are saved to results/nets/enzyme_net_fold_k.weights.h5.

Check: each fold prints its enzyme ROC AUC. exp_04 got 0.77 on average; it should land close (GPU training is not
bit-for-bit repeatable, so small differences are normal).
Each fold is saved when done, so it is safe to stop and re-run (finished folds are skipped).
Time: about 3.5 hours (exp_04 took 16:22 -> 19:53).

Run (GPU):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_05_net_features_into_xgb/code/n1_train_enzyme_nets.py" quick
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_05_net_features_into_xgb/code/n1_train_enzyme_nets.py"
quick = 600 genes from the first 6 chunks, fold 0 only, 2 epochs, saved in results/quick_test (a few minutes).
"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_05_net_features_into_xgb\code")   # copy in publication\python_code: points at the original folder
TP = HERE.parents[1]                                       # TEST_Python
spec = importlib.util.spec_from_file_location("f1", TP / "exp_03_three_resnets_513" / "code" / "f1_train_score.py")
f1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f1)    # the 513 setup used by exp_03 and exp_04
t3, f0 = f1.t3, f1.f0

QUICK = "quick" in sys.argv[1:]
RESULTS = HERE.parent / "results" / ("quick_test" if QUICK else "")
NETS = RESULTS / "nets"
NETS.mkdir(parents=True, exist_ok=True)

# keep hold of the network the (unchanged) training loop builds, so we can save it afterwards
_built, _orig_build = [], t3.t2.build_model
def _build_and_keep(img=t3.IMG):
    m = _orig_build(img); _built.append(m); return m
t3.t2.build_model = _build_and_keep


def main():
    split = pd.read_csv(t3.ROOT / "Experiments" / "shared" / "data" / "split.csv", index_col="gene_id")
    enz = pd.read_csv(TP / "exp_02_enzyme_sanity" / "results" / "enzyme_labels.csv", index_col="gene_id")["enzyme"]
    idx = pd.read_csv(f0.MAPS / "index.csv")
    idx = idx[(idx.status == "ok") & idx.gene_id.isin(split.index)].drop_duplicates("gene_id")
    idx = idx[idx.gene_id.isin(enz.index)]
    folds, max_epochs = [0, 1, 2, 3, 4], t3.MAX_EPOCHS
    if QUICK:                                              # identical to exp_04 quick
        pool = idx[idx.chunk_file <= "chunk_0005.npz"]
        idx = pool.sample(min(600, len(pool)), random_state=0)
        folds, max_epochs = [0], 2
    gene_ids = idx.gene_id.values
    print(f"Genes with maps and a known function (used for training): {len(gene_ids):,}")
    X = f0.FullSizeMaps(gene_ids)
    f0.check_exact(X, gene_ids)
    y = enz.reindex(gene_ids).values.astype(np.float32)
    fold = split.fold.reindex(gene_ids).values
    fam = split.family_id.reindex(gene_ids).values
    print(f"Enzymes: {int(y.sum()):,} ({100 * y.mean():.0f}%). Image 513, batch {f1.BATCH}"
          + (f".  QUICK TEST: {len(y)} genes, 1 fold, {max_epochs} epochs" if QUICK else ""))
    t0 = time.time()
    for k in folds:
        w_file = NETS / f"enzyme_net_fold_{k}.weights.h5"
        if w_file.exists():
            print(f"fold {k} network already saved, skipped"); continue
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        scores, log, _ = t3.train_one_fold(X, y, fam, tr, te, k, max_epochs)
        _built[-1].save_weights(str(w_file))               # best epoch's weights (the loop restores them before scoring)
        pd.DataFrame(log).to_csv(NETS / f"fold_{k}_training_log.csv", index=False)
        pd.DataFrame({"gene_id": gene_ids[te], "score_enzyme": scores, "enzyme": y[te].astype(int), "fold": k}).to_csv(
            NETS / f"fold_{k}_enzyme_scores.csv", index=False)
        auc = roc_auc_score(y[te], scores) if 0 < y[te].sum() < len(te) else float("nan")
        print(f"fold {k} done and saved: enzyme ROC AUC {auc:.3f} (exp_04 average 0.77), {time.time() - t0:.0f} s so far")
    print("\nNetworks in", NETS, "->", sorted(p.name for p in NETS.glob("*.weights.h5")))
    print("Next: n2_extract_features.py" + (" quick" if QUICK else ""))


if __name__ == "__main__":
    main()
