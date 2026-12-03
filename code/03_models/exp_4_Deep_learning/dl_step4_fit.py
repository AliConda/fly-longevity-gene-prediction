"""
EXPERIMENT 4, STEP 4: train with nested cross-validation (same scheme as the tuned XGBoost / SVM).

Outer loop = our usual 5 family folds (honest score).
Inner loop = 3 family folds inside the training genes: try the 8 settings, keep the best average precision.
Every single training run holds out 15% of its training FAMILIES to decide when to stop (early stopping).
Final model per outer fold = best setting, trained 5 times with different random starts, scores averaged.
Trained on absolute_yes (absolute_yes vs unknown + no), hits weighted ~25x in the loss.

Run in Jupyter, the branched network first, then the flat one:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_4_Deep_learning/code/dl_step4_fit.py" branched
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_4_Deep_learning/code/dl_step4_fit.py" flat
Each prints one line per setting tried. Expect roughly 30-60 minutes per network on the GPU.
"""
import importlib.util, sys, time
from pathlib import Path

CODE = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments" / "exp_4_Deep_learning" / "code"
def _load(name):
    spec = importlib.util.spec_from_file_location(name, CODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
common, models = _load("dl_common"), _load("dl_tf_models")

arch = sys.argv[1] if len(sys.argv) > 1 else "branched"
assert arch in ("branched", "flat"), "argument must be branched or flat"

X, labels, folds, family, papers = common.load()
t0 = time.time()
fit_predict = models.make_fit_predict(common.MAX_EPOCHS, common.PATIENCE, common.BATCH)
scores, chosen = common.nested_cv(fit_predict, arch, X, labels, folds, family)

scores.rename(f"score_{arch}").to_frame().join(labels).join(folds).to_csv(
    common.RESULTS / f"dl_{arch}_out_of_fold_scores.csv")
chosen.to_csv(common.RESULTS / f"dl_{arch}_chosen_settings.csv", index=False)
print(f"\nDone in {(time.time()-t0)/60:.0f} min. Saved results\\dl_{arch}_out_of_fold_scores.csv "
      f"and dl_{arch}_chosen_settings.csv")
print(chosen.to_string(index=False))
