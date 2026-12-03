"""
The two networks, Keras Functional API, written for TensorFlow 2.10. Loaded by steps 3 and 4.
  branched: protein AI (1,280) -> width | job tags (1,309, 20% input dropout) -> width | other (102) -> width/2
            -> join -> 64 -> 1
  flat:     all 2,691 features -> 2*width -> width/2 -> 1
Every hidden layer: ReLU, dropout, L2 weight penalty.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, regularizers
tf.get_logger().setLevel("ERROR")   # hide harmless "retracing" warnings


def dense(x, units, p, name):
    x = layers.Dense(units, activation="relu", kernel_regularizer=regularizers.l2(p["l2"]), name=name)(x)
    return layers.Dropout(p["dropout"], name=name + "_dropout")(x)


def build(arch, p, sizes):
    w = p["width"]
    if arch == "branched":
        in_prot  = layers.Input(shape=(sizes["protein_ai"],), name="protein_ai")
        in_job   = layers.Input(shape=(sizes["job"],), name="job")
        in_other = layers.Input(shape=(sizes["other"],), name="other")
        h_prot  = dense(in_prot, w, p, "protein_branch")
        h_job   = dense(layers.Dropout(0.2, name="job_input_dropout")(in_job), w, p, "job_branch")
        h_other = dense(in_other, w // 2, p, "other_branch")
        h = layers.Concatenate(name="join")([h_prot, h_job, h_other])
        h = dense(h, 64, p, "joint")
        out = layers.Dense(1, activation="sigmoid", name="score")(h)
        model = tf.keras.Model([in_prot, in_job, in_other], out, name="branched")
    else:
        inp = layers.Input(shape=(sum(sizes.values()),), name="all_features")
        h = dense(inp, 2 * w, p, "hidden1")
        h = dense(h, w // 2, p, "hidden2")
        out = layers.Dense(1, activation="sigmoid", name="score")(h)
        model = tf.keras.Model(inp, out, name="flat")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    return model


def _inputs(arch, parts):
    if arch == "branched":
        return [parts["protein_ai"], parts["job"], parts["other"]]
    return np.concatenate([parts["protein_ai"], parts["job"], parts["other"]], axis=1)


def make_fit_predict(max_epochs, patience, batch):
    def fit_predict(arch, p, tr, y_tr, val, y_val, pred_sets, seed):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        sizes = {g: v.shape[1] for g, v in tr.items()}
        model = build(arch, p, sizes)
        n_hit = float(y_tr.sum())
        weight = {0: 1.0, 1: (len(y_tr) - n_hit) / n_hit}     # ~25x weight on hits
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=patience,
                                                restore_best_weights=True)
        hist = model.fit(_inputs(arch, tr), y_tr, validation_data=(_inputs(arch, val), y_val),
                         epochs=max_epochs, batch_size=batch, class_weight=weight,
                         callbacks=[stop], verbose=0)
        best_epoch = int(np.argmax(hist.history["val_pr_auc"])) + 1
        preds = [model.predict(_inputs(arch, s), batch_size=4096, verbose=0).ravel() for s in pred_sets]
        return preds, best_epoch
    return fit_predict
