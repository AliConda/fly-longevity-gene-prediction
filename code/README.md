# python_code: all the code behind the paper

Five folders, in the order the work was done. Each has its own README listing every script in run order, what it reads, what it writes, and which manuscript section it supports.

| Folder | What | Copy or working? |
|---|---|---|
| `01_data\` | Download and clean the lifespan data, build the gene labels (from `data\scripts\`) | copies |
| `02_features\` | The seven feature groups, Big_dady, the 3D shape numbers (from `data\scripts\`) | copies |
| `03_models\` | Shared X/y and family split, every experiment (baseline, forest, XGBoost, SVM, deep nets, 3D shape), shortlist and confidence (from `Experiments\*\code\`) | copies |
| `04_nov3d\` | Protein depth maps and the ResNet tests (from `Nov3D\*\code\` and `Nov3D\TEST_Python\*\code\`) | copies |
| `05_paper_build\` | Rebuild every number, table, figure, the manuscript, supplement and cover letter | the working scripts |

Copies were made on 2 Dec 2026. Your originals are untouched. Every script here runs from python_code on the F: drive and reads/writes the real `data\`, `Experiments\` and `Nov3D\` folders. Copies were changed only where needed to run from here (paths, old file names); each folder's README lists the changes. No data or results were copied.
Checked: `01_data` scripts 02-09 rebuild every file in `data\processed\` that they make, byte for byte, and `00_download_raw_data.py check` finds all 53 raw files identical to the checksums.

Rebuild the paper (Jupyter, env Nvidia_CUDML):
```
%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/01_recompute_numbers.py"
%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/02_make_data_tables.py"
%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/03_make_figures.py"
%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/03b_make_fig1.py"
%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/05_shortlist_table.py"
%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/06_build_manuscript.py"
%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/07_make_online_resources.py"
%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/08_tables_word.py"
```
Step 04 (`04_check_references.py`) checks every DOI on Crossref and needs internet.

Font note: figures ask for Arial; where Arial is missing, Liberation Sans (same letter widths) is used. The copies
delivered on 2 Dec 2026 were made in the cloud with Liberation Sans; re-running step 03 on Windows uses real Arial.

## Still done by hand
- Results read off paper figures/tables (Durham 2014, Murali 2024, Tsou 2012, Paik 2012, Copeland 2009, Ren 2009) are typed into scripts `04b`, `04c`, `05`.
- Paywalled papers/supplements in `data\raw\Amir_downloads\` were downloaded by hand.
- STRING and Alliance links in `00_download_raw_data.py` could not be tested from the cloud machine.

## Note for this public copy
The manuscript text (`manuscript_text.py`) and cover letter script are left out while the paper is under review, so steps 06 and 07 of `05_paper_build` will not run from this copy. All other steps do.
