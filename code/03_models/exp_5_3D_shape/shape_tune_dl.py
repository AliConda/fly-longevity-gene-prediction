r"""
EXPERIMENT 5 (3D shape): the branched neural net, FULLY TUNED with nested CV, without vs with shape.
Exactly the exp_4 set-up (TensorFlow 2.10, Keras Functional API):
  outer = our 5 family folds; inner = 3 family folds inside the training genes, the same 8 settings
  (dropout 0.3/0.5 x L2 0.0001/0.001 x width 32/64); early stopping on 15% of training families;
  final model = best setting trained 5 times with different random starts, averaged.
Run twice on the SAME genes (only those with all 3D numbers real) and SAME folds:
  A) without shape: the exp_4 branched net, 3 branches
       protein AI -> width | job tags (20% input dropout) -> width | other -> width/2 -> join -> 64 -> 1
  B) with shape: the same net plus a 4th branch
       16 shape numbers -> width/2, joined with the other three
GPU. Expect roughly 1-2 hours for both versions. Don't run at the same time as the XGBoost script.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_5_3D_shape/code/shape_tune_dl.py"
"""
import importlib.util, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, regularizers
tf.get_logger().setLevel("ERROR")

EXP = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments"
def _load(name, folder):
    spec = importlib.util.spec_from_file_location(name, EXP / folder / "code" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
common = _load("shape_common", "exp_5_3D_shape")
dl = _load("dl_common", "exp_4_Deep_learning")          # same Prep, grid, nested CV loop as exp_4
fly_eval = common.load_fly_eval()


def feature_groups(columns):
    """Column positions per branch. The shape branch only exists when 3d__ columns are present."""
    cols = pd.Index(columns)
    g = {"protein_ai": np.where(cols.str.startswith("protein_ai__"))[0],
         "job": np.where(cols.str.startswith("job__"))[0]}
    shape = np.where(cols.str.startswith("3d__"))[0]
    if len(shape):
        g["shape"] = shape
    g["other"] = np.setdiff1d(np.arange(len(cols)), np.concatenate(list(g.values())))
    return g
dl.feature_groups = feature_groups                       # the nested CV loop uses these groups


def dense(x, units, p, name):
    x = layers.Dense(units, activation="relu", kernel_regularizer=regularizers.l2(p["l2"]), name=name)(x)
    return layers.Dropout(p["dropout"], name=name + "_dropout")(x)


def build(p, sizes):
    w = p["width"]
    ins, hs = [], []
    for g in sizes:                                      # protein_ai, job, (shape), other
        inp = layers.Input(shape=(sizes[g],), name=g)
        x = layers.Dropout(0.2, name="job_input_dropout")(inp) if g == "job" else inp
        hs.append(dense(x, w if g in ("protein_ai", "job") else w // 2, p, f"{g}_branch"))
        ins.append(inp)
    h = dense(layers.Concatenate(name="join")(hs), 64, p, "joint")
    model = tf.keras.Model(ins, layers.Dense(1, activation="sigmoid", name="score")(h))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=dl.LR), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    return model


def fit_predict(arch, p, tr, y_tr, val, y_val, pred_sets, seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    order = list(tr.keys())
    model = build(p, {g: tr[g].shape[1] for g in order})
    n_hit = float(y_tr.sum())
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=dl.PATIENCE,
                                            restore_best_weights=True)
    hist = model.fit([tr[g] for g in order], y_tr, validation_data=([val[g] for g in order], y_val),
                     epochs=dl.MAX_EPOCHS, batch_size=dl.BATCH,
                     class_weight={0: 1.0, 1: (len(y_tr) - n_hit) / n_hit}, callbacks=[stop], verbose=0)
    preds = [model.predict([s[g] for g in order], batch_size=4096, verbose=0).ravel() for s in pred_sets]
    return preds, int(np.argmax(hist.history["val_pr_auc"])) + 1


X, X3, labels, folds, family = common.load()
scores, chosen = pd.DataFrame(index=X.index), []
for version, M in [("without_shape", X), ("with_shape", X3)]:
    t0 = time.time()
    print(f"\n##### {version}: branches {list(feature_groups(M.columns))} #####")
    s, c = dl.nested_cv(fit_predict, "branched", M, labels, folds, family)
    scores[version] = s
    chosen.append(c.assign(version=version))
    print(f"{version} done in {(time.time()-t0)/60:.0f} min")

scores.join(labels).join(folds).to_csv(common.RESULTS / "dl_tuned_shape_out_of_fold_scores.csv")
pd.concat(chosen).to_csv(common.RESULTS / "dl_tuned_shape_chosen_settings.csv", index=False)
for version in ["without_shape", "with_shape"]:
    print(f"\n=== branched neural net tuned, {version} ===")
    fly_eval.evaluate(scores[version], labels, folds, experiment=f"exp_5_dl_tuned_{version}",
                      trained_on="absolute_yes",
                      notes=f"genes with all 3D numbers real ({len(X):,}); nested CV as exp_4"
                            + ("; 4th branch = shape" if version == "with_shape" else ""))
print("\nCompare the two avg_precision values: same genes, same folds, same tuning.")
