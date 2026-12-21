# 05_paper_build: scripts that make the paper

> **WARNING (2 Dec 2026): `publication\manuscript\Manuscript_GeroScience.docx` is now hand-edited by Amir. Do NOT run `06_build_manuscript.py` again: it would overwrite his edits. `manuscript_text.py` is now out of date compared with the Word file.**

These are the working paper scripts (moved here from `python_code\` on 2 Dec 2026). They read the saved results in `Experiments\`, `Nov3D\` and `data\` (read only) and write into `publication\`. Nothing is retrained.

Run in Jupyter (env Nvidia_CUDML; needs python-docx, matplotlib, openpyxl, pyarrow):
`%run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/<script>"`
Optional arguments: project folder, then publication folder (defaults: `F:\Fly Longevity Gene Prediction` and its `publication`).

| # | Script | Reads | Writes | Manuscript section |
|---|---|---|---|---|
| - | `common.py` | - | - (paths + shared scoring rules, same as `fly_eval.py`) | - |
| 1 | `01_recompute_numbers.py` | out-of-fold score files in `Experiments\` and `Nov3D\` | `tables\Table3-6*.csv`, `per_fold_AP.csv`, `bootstrap_CIs.csv`, `experiments\01_recompute_numbers_log.txt` | all Results numbers |
| 2 | `02_make_data_tables.py` | `data\processed\`, `data\features\` | `tables\Table1*`, `Table2*`, `label_counts.csv` | Methods: Lifespan records, Gene labels, Features |
| 3 | `03_make_figures.py` | `tables\`, `Experiments\` results | `images\Fig3-6.*` | Results figures |
| 4 | `03b_make_fig1.py` | numbers from `tables\` | `images\Fig1.*` | Figure 1 (overview) |
| 4b | `10_make_image_x_data_sources.py` | `data\processed\`, `data\features\` | `images\Fig2.*` | Figure 2 (public data sources, Methods) |
| 5 | `04_check_references.py` (needs internet) | `references_list.py`, Crossref | `manuscript\references_checked.csv` | References |
| 6 | `05_shortlist_table.py` | `Experiments\confidence\`, `Experiments\shortlist\`, `data\raw\alliance\` | `tables\Table7_shortlist.csv`, `conformal_calibration_check.csv` | Results: Twenty untested candidates... |
| 7 | `06_build_manuscript.py` | `manuscript_text.py`, `references_list.py`, `tables\`, `images\` | `manuscript\Manuscript_GeroScience.docx` | whole article |
| 8 | `07_make_online_resources.py` | `manuscript_text.py`, `Experiments\`, `Nov3D\` | `supplement\ESM_1.pdf`, `ESM_2.xlsx` | Online Resources |
| 9 | `08_tables_word.py` (after 06) | `tables\` | `tables\Tables_1-7.docx` | Tables |
| 10 | `09_cover_letter.py` | `manuscript_text.py` | `manuscript\Cover_letter.docx` | Cover letter |
| - | `manuscript_text.py` | - | - (the article text) | whole article |
| - | `references_list.py` | - | - (the 59 checked references) | References |

Only change made when moving: the `Run:` line at the top of scripts 01-09 now points to this folder. The scripts import `common`, `manuscript_text` and `references_list` from their own folder, so they still work as long as all 13 files stay together.

Figures are numbered by first mention in the text. The data-sources figure became Fig. 2 on 3 Dec 2026, so the old Figs. 2-5 are now Figs. 3-6.
