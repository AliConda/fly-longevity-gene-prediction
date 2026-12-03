r"""
Shared loader for exp_5 (3D shape) tuned runs. Not run on its own.
Keeps ONLY genes where every 3D shape number is real (no made-up values, Amir's rule 2026-11-29).
Gives two feature tables on exactly the same genes and the same family folds:
    X   = clean X as in every earlier experiment (2,691 features)
    X3  = clean X + the 16 shape numbers
"""
from pathlib import Path
import importlib.util
import pandas as pd

ROOT        = Path(r"F:\Fly Longevity Gene Prediction")
EXPERIMENTS = ROOT / "Experiments"
DATA        = EXPERIMENTS / "shared" / "data"
RESULTS     = EXPERIMENTS / "exp_5_3D_shape" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def load_fly_eval():
    spec = importlib.util.spec_from_file_location("fly_eval", EXPERIMENTS / "shared" / "code" / "fly_eval.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def load():
    X      = pd.read_parquet(DATA / "X.parquet")
    labels = pd.read_parquet(DATA / "y.parquet")["label"].reindex(X.index)
    split  = pd.read_csv(DATA / "split.csv", index_col="gene_id").reindex(X.index)
    shape  = (pd.read_csv(ROOT / "data" / "features" / "features_3d_shape.csv", index_col="gene_id")
                .drop(columns="3d__uniprot").reindex(X.index))
    genes  = shape.index[shape.notna().all(axis=1)]          # every 3D number real
    X, shape, labels, split = X.loc[genes], shape.loc[genes], labels.loc[genes], split.loc[genes]
    X3 = X.join(shape)
    print(f"Genes used: {len(genes):,} (all 16 shape numbers real)   "
          f"known hits (absolute_yes): {(labels == 'absolute_yes').sum()}   "
          f"features without / with shape: {X.shape[1]:,} / {X3.shape[1]:,}")
    return X, X3, labels, split["fold"], split["family_id"]
