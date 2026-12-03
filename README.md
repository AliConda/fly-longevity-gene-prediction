# Fly Longevity Gene Prediction

Code and results for the paper on predicting *Drosophila melanogaster* lifespan genes with machine learning
(submitted to *GeroScience*).

## What is here

| Folder | What is in it |
|---|---|
| `code/01_data/` | Download the public raw data and build the gene labels (start with `00_download_raw_data.py`) |
| `code/02_features/` | The seven feature groups, the merged feature table, and the 3D protein shape features |
| `code/03_models/` | Train/test split by gene family, every model (baseline, random forest, XGBoost, SVM, deep nets, 3D shape), shortlist and conformal confidence |
| `code/04_nov3d/` | Protein depth maps from AlphaFold structures and the ResNet tests |
| `code/05_paper_build/` | Scripts that recompute every number, table and figure in the paper |
| `figures/` | Paper figures (PDF and PNG) |
| `tables/` | Paper tables as CSV |
| `results/` | Summary of all experiments (`results_table.csv`), every gene ranked, the candidate shortlist and its confidence values |

Each `code/` folder has its own README listing the scripts in run order, what each reads and writes.

## Data

Raw data is **not** stored here. It is all public and is downloaded by:

```
python code/01_data/00_download_raw_data.py "<project folder>"
python code/01_data/00_download_raw_data.py "<project folder>" check   # verify checksums
```

The scripts then rebuild the processed data byte for byte. Large derived files (protein language model
features, the merged feature table, AlphaFold depth maps, trained networks) are too big for GitHub and will be
archived on Zenodo: DOI to be added.

Paths in the scripts default to the authors' project folder; pass your own folder or edit `ROOT` at the top of a script.

## Environment

Python 3 with pandas, numpy, scikit-learn, xgboost, tensorflow/pytorch (deep nets and depth maps),
transformers (protein language model features), matplotlib, pyarrow, openpyxl, python-docx.

## Licence

Code is released under the MIT licence (see `LICENSE`).

## Citation

Please cite the paper (details to be added on publication).
