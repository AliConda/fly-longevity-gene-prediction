"""
t3_train_score.py  (TEST_Python, exp_01)  - train the 3-ResNet model on the SAME 5 family folds as every
main experiment, and save one out-of-fold score per gene.

Labels: trained on absolute_yes = 1, everything else (yes, no, unknown) = 0, same as XGBoost / SVM / DL.
Genes: the main-project genes (Experiments/shared/data/split.csv) that have depth maps.
For each fold k (0-4):
  - test genes = fold k. Training genes = the other 4 folds.
  - 15% of the training FAMILIES are held back to decide when to stop (early stopping on their AP).
  - hits are weighted (misses / hits, about 28x) so the rare hits count.
  - after training, the best epoch's weights score the test fold.
Each fold is saved when done (results/fold_k_scores.csv), so you can stop and re-run: finished folds are skipped.
NOT tuned: one fixed setting (below). If it looks promising we tune it properly (nested CV) like the others.

Run (GPU):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_01_three_resnets/code/t3_train_score.py"
Quick smoke test (600 genes, 1 fold, 2 epochs, saves in results/quick_test, a minute or two):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_01_three_resnets/code/t3_train_score.py" quick
"""
import sys, csv, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score

# ---------------- settings ----------------
IMG = 128           # must match t1 (folder images_128)
BATCH = 64
LR = 1e-3
MAX_EPOCHS = 40
PATIENCE = 6        # stop when validation AP has not improved for 6 epochs
VAL_SHARE = 0.15
SEED = 42
# ------------------------------------------

ROOT = Path(r"F:\Fly Longevity Gene Prediction")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[4]
CODE = Path(r"F:\Fly Longevity Gene Prediction\Nov3D\TEST_Python\exp_01_three_resnets\code")   # copy in publication\python_code: points at the original folder
IMAGES = ROOT / "Nov3D" / "TEST_Python" / "data" / f"images_{IMG}"
QUICK = "quick" in sys.argv[1:]
RESULTS = CODE.parent / "results" / ("quick_test" if QUICK else "")
RESULTS.mkdir(parents=True, exist_ok=True)

for g in tf.config.list_physical_devices("GPU"):           # take GPU memory as needed, not all at once
    tf.config.experimental.set_memory_growth(g, True)
print("GPU:", tf.config.list_physical_devices("GPU") or "none (CPU, slow)")

spec = importlib.util.spec_from_file_location("t2_model", CODE / "t2_model.py")
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)


def load_data():
    split = pd.read_csv(ROOT / "Experiments" / "shared" / "data" / "split.csv", index_col="gene_id")
    labels = pd.read_csv(ROOT / "data" / "processed" / "fly_gene_labels.csv", index_col="gene_id")["label"]
    genes = pd.read_csv(IMAGES / "genes.csv")
    genes = genes[genes.gene_id.isin(split.index)].reset_index(drop=True)
    print(f"Main-project genes: {len(split):,}. With depth maps: {len(genes):,}. "
          f"Dropped (no AlphaFold structure): {len(split) - len(genes):,}")
    X = np.zeros((len(genes), 6, IMG, IMG), dtype=np.int16)
    for f, part in genes.groupby("image_file"):
        try:
            arr = np.load(IMAGES / f, mmap_mode="r")
        except ValueError:
            sys.exit(f"{IMAGES / f} is broken (half-written). Re-run t1_make_images.py: it redoes broken files.")
        if arr.shape[1:] != (6, IMG, IMG):
            sys.exit(f"{f} has shape {arr.shape}, expected (n, 6, {IMG}, {IMG}): IMG in t1 and t3 differ?")
        X[part.index.values] = arr[part.position.values]
    lab = labels.reindex(genes.gene_id).values
    y = (lab == "absolute_yes").astype(np.float32)
    fold = split.fold.reindex(genes.gene_id).values
    fam = split.family_id.reindex(genes.gene_id).values
    print(f"Hits (absolute_yes) with maps: {int(y.sum())} of {int((labels.reindex(split.index) == 'absolute_yes').sum())}. "
          f"Images in memory: {X.nbytes / 1e9:.1f} GB")
    return genes.gene_id.values, X, y, lab, fold, fam


def predict(model, X, idx):
    out = []
    for s in range(0, len(idx), 256):
        out.append(model.predict_on_batch(t2.to_inputs(X[idx[s:s + 256]])))
    return np.concatenate(out).ravel() if out else np.array([])


def train_one_fold(X, y, fam, tr, te, k, max_epochs):
    tf.keras.utils.set_random_seed(SEED + k)
    a, b = next(GroupShuffleSplit(1, test_size=VAL_SHARE, random_state=SEED + k).split(tr, groups=fam[tr]))
    fit, val = tr[a], tr[b]
    w_hit = (y[fit] == 0).sum() / max(y[fit].sum(), 1)
    model = t2.build_model(IMG)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="binary_crossentropy")
    rng = np.random.default_rng(SEED + k)
    best_ap, best_w, wait, log = -1, None, 0, []
    print(f"\n=== fold {k}: train {len(fit):,} ({int(y[fit].sum())} hits, weight {w_hit:.1f}), "
          f"stop-check {len(val):,} ({int(y[val].sum())} hits), test {len(te):,} ({int(y[te].sum())} hits)")
    for ep in range(max_epochs):
        t0 = time.time()
        order = rng.permutation(fit)
        losses = []
        for s in range(0, len(order), BATCH):
            bi = np.sort(order[s:s + BATCH])
            sw = np.where(y[bi] == 1, w_hit, 1.0).astype(np.float32)
            losses.append(float(model.train_on_batch(t2.to_inputs(X[bi]), y[bi], sample_weight=sw)))
        ap = average_precision_score(y[val], predict(model, X, val)) if y[val].sum() else 0.0
        log.append({"fold": k, "epoch": ep + 1, "train_loss": np.mean(losses), "val_AP": ap, "seconds": time.time() - t0})
        better = ap > best_ap
        if better: best_ap, best_w, wait = ap, model.get_weights(), 0
        else: wait += 1
        print(f"  epoch {ep + 1:2d}  loss {np.mean(losses):.4f}  val AP {ap:.3f}{'  *best' if better else ''}  "
              f"({time.time() - t0:.0f} s)")
        if wait >= PATIENCE: break
    model.set_weights(best_w)
    return predict(model, X, te), log, best_ap


def main():
    gene_ids, X, y, lab, fold, fam = load_data()
    folds = [0, 1, 2, 3, 4]
    max_epochs = MAX_EPOCHS
    if QUICK:
        keep = np.random.default_rng(0).permutation(len(y))[:600]
        keep = np.union1d(keep, np.where(y == 1)[0][:40])        # make sure some hits are in
        gene_ids, X, y, lab, fold, fam = gene_ids[keep], X[keep], y[keep], lab[keep], fold[keep], fam[keep]
        folds, max_epochs = [0], 2
        print(f"QUICK TEST: {len(y)} genes, 1 fold, {max_epochs} epochs")
    t_all = time.time()
    for k in folds:
        out = RESULTS / f"fold_{k}_scores.csv"
        if out.exists():
            print(f"fold {k} already done, skipped"); continue
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        scores, log, best = train_one_fold(X, y, fam, tr, te, k, max_epochs)
        pd.DataFrame(log).to_csv(RESULTS / f"fold_{k}_training_log.csv", index=False)
        pd.DataFrame({"gene_id": gene_ids[te], "score_3resnet": scores, "label": lab[te], "fold": k}).to_csv(out, index=False)
        ap_te = average_precision_score(y[te], scores) if y[te].sum() else float("nan")
        print(f"fold {k} done: test AP {ap_te:.3f} (random {y[te].mean():.3f}), {time.time() - t_all:.0f} s so far")
    done = sorted(RESULTS.glob("fold_*_scores.csv"))
    if len(done) == len(folds):
        allsc = pd.concat([pd.read_csv(p) for p in done])
        allsc.to_csv(RESULTS / "3resnet_out_of_fold_scores.csv", index=False)
        print(f"\nAll folds done. Saved {RESULTS / '3resnet_out_of_fold_scores.csv'}  -> now run t4_judge.py")


if __name__ == "__main__":
    main()
