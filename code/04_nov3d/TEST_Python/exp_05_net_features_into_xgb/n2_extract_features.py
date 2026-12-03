"""
n2_extract_features.py  (TEST_Python, exp_05)  - turn each protein's depth maps into 384 "shape numbers".

For each fold k: load enzyme network k (from n1), cut it at the merge layer (the 3 x 128 = 384 numbers the three
ResNets hand to the classifier, BEFORE dropout and the 64 layer), and run ALL 13,591 genes with maps through it.
That gives one table per fold: results/net_features/shape_features_fold_k.parquet (13,591 genes x 384 numbers).

Why one table per fold and not one table overall: the 384 numbers of two different networks mean different things
(network 1's number 7 is not network 2's number 7). So in n3, XGBoost's outer fold k uses ONLY network k's table,
for its training genes and its test genes alike. Network k never saw fold k, so the test genes are clean.

Check at start of each fold: the saved network is re-scored on 32 of its test genes and compared with n1's scores.
Time: roughly 5-10 min per fold (CPU rebuilds the 513 images). Each fold saved when done; re-run safe.

Run (GPU):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_05_net_features_into_xgb/code/n2_extract_features.py" quick
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_05_net_features_into_xgb/code/n2_extract_features.py"
"""
import sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

HERE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_05_net_features_into_xgb\code")   # copy in publication\python_code: points at the original folder
TP = HERE.parents[1]
spec = importlib.util.spec_from_file_location("f1", TP / "exp_03_three_resnets_513" / "code" / "f1_train_score.py")
f1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f1)
t3, f0, t2 = f1.t3, f1.f0, f1.t3.t2
PREDICT_BATCH = f1.PREDICT_BATCH

QUICK = "quick" in sys.argv[1:]
RESULTS = HERE.parent / "results" / ("quick_test" if QUICK else "")
NETS, FEATS = RESULTS / "nets", RESULTS / "net_features"
FEATS.mkdir(parents=True, exist_ok=True)


def run(model, X, rows):
    out = [model.predict_on_batch(t2.to_inputs(X[rows[s:s + PREDICT_BATCH]])) for s in range(0, len(rows), PREDICT_BATCH)]
    return np.concatenate(out)


def main():
    split = pd.read_csv(t3.ROOT / "Experiments" / "shared" / "data" / "split.csv", index_col="gene_id")
    idx = pd.read_csv(f0.MAPS / "index.csv")
    idx = idx[(idx.status == "ok") & idx.gene_id.isin(split.index)].drop_duplicates("gene_id")
    folds = [0, 1, 2, 3, 4]
    if QUICK:                                              # same pool as n1 quick (first 6 chunks), but ALL genes, not only enzyme-labelled
        pool = idx[idx.chunk_file <= "chunk_0005.npz"]     # holds fewer than 600 genes, so n1 quick used all of its enzyme genes
        idx = pool.sample(min(600, len(pool)), random_state=0)
        folds = [0]
    gene_ids = idx.gene_id.values
    print(f"Genes to describe (all main-project genes with maps): {len(gene_ids):,}")
    X = f0.FullSizeMaps(gene_ids)
    f0.check_exact(X, gene_ids)
    row_of = pd.Series(np.arange(len(gene_ids)), index=gene_ids)
    t0 = time.time()
    for k in folds:
        out = FEATS / f"shape_features_fold_{k}.parquet"
        if out.exists():
            print(f"fold {k} features already saved, skipped"); continue
        net = t2.build_model(513)
        net.load_weights(str(NETS / f"enzyme_net_fold_{k}.weights.h5"))
        # check the weights loaded right: re-score 32 of network k's test genes, compare with n1
        old = pd.read_csv(NETS / f"fold_{k}_enzyme_scores.csv")
        old = old[old.gene_id.isin(row_of.index)].head(32)
        diff = np.abs(run(net, X, row_of[old.gene_id].values).ravel() - old.score_enzyme.values).max()
        assert diff < 1e-3, f"fold {k}: reloaded network gives different scores (max diff {diff:.4f})"
        print(f"fold {k}: network reloaded, matches n1 scores (max diff {diff:.1e})")
        cut = tf.keras.Model(net.inputs, net.get_layer("merge").output)          # stop at the 384 merged numbers
        E = run(cut, X, np.arange(len(gene_ids))).astype(np.float32)
        df = pd.DataFrame(E, index=pd.Index(gene_ids, name="gene_id"),
                          columns=[f"shapenet_{a}_{i:03d}" for a in "xyz" for i in range(128)])
        df.to_parquet(out)
        n_fold = int((split.fold.reindex(gene_ids) == k).sum())
        print(f"fold {k} saved: {df.shape[0]:,} genes x {df.shape[1]} numbers "
              f"({n_fold:,} of them are fold {k} = never seen by this network). {time.time() - t0:.0f} s so far")
    print("\nNext: n3_xgb_with_without.py" + (" quick" if QUICK else ""))


if __name__ == "__main__":
    main()
