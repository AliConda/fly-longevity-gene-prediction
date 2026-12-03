"""
EXPERIMENT 4, STEP 3: build the two networks once and print their layers, so you can see them.
Nothing is trained here.

Run in Jupyter:
    %run "F:/Fly Longevity Gene Prediction/Experiments/exp_4_Deep_learning/code/dl_step3_model.py"
"""
import importlib.util
from pathlib import Path
import tensorflow as tf

CODE = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments" / "exp_4_Deep_learning" / "code"
def _load(name):
    spec = importlib.util.spec_from_file_location(name, CODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
common, models = _load("dl_common"), _load("dl_tf_models")

X, labels, folds, family, papers = common.load()
groups = common.feature_groups(X.columns)
sizes = {g: len(i) for g, i in groups.items()}
print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
print("Inputs per branch:", sizes, "\n")

example = {"dropout": 0.5, "l2": 1e-4, "width": 64}
for arch in ["branched", "flat"]:
    m = models.build(arch, example, sizes)
    m.summary()
    print()
print("Settings to be tried in step 4 (8):")
for p in common.GRID:
    print("  ", p)
