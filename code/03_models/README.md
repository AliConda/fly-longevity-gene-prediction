# 03_models: training, testing and the shortlist

Copies of the `code\` folders in `Experiments\` (copied 2 Dec 2026). One subfolder per experiment, same names as in `Experiments\`. Your originals are untouched.
Results are NOT copied. Every copy reads and writes the real `Experiments\` folders on F:, so running a copy from here is the same as running the original.
Only change: `shared\step1_load_X_y.py` and `shared\step2_family_split.py` used to find the project from their own location; they now point at `F:\Fly Longevity Gene Prediction` (line marked "copy in publication\python_code").

Left out on purpose: `Experiments\shared\code\old\evaluate_OLD_unused.py` and `exp_5_3D_shape\code\not_used\shape_step2_compare.py` (never used for results).

## Run order

| # | Folder / script | Reads | Writes | Manuscript section |
|---|---|---|---|---|
| 1 | `shared\step1_load_X_y.py` (calls `clean_job_tags.py`) | `data\processed\Big_dady.parquet`, FlyBase GO file, `all_experiments_plus_new_papers.csv` | `Experiments\shared\data\X.parquet`, `X_clean_job.parquet`, `y.parquet`, `gene_info.parquet` | Methods: Features; Leakage controls |
| 2 | `shared\step2_family_split.py` | `raw\flybase\dmel_paralogs_fb_2026_03.tsv.gz`, `y.parquet` | `shared\data\split.csv` (5 family folds) | Methods: Protein-family-grouped cross-validation |
| - | `shared\fly_eval.py` | (used by every experiment) | adds rows to `Experiments\results_table.csv` | Methods: Statistics |
| 3 | `exp_0_baseline\baseline.py` | X, y, split | `baseline_scores.csv` | Results: Paper count alone sets a high bar |
| 4 | `exp_1_Random_Forest\rf_step3_model.py` -> `rf_step4_fit.py` -> `rf_step5_judge.py`; later `rf_rerun_clean.py` | X (later clean X), y, split | `rf_out_of_fold_scores.csv`, `rf_feature_importance.csv`, `rf_clean_*` | Methods: Models and tuning |
| 5 | `exp_1b_fame_check\fame_step1_fame_alone.py` -> `fame_step2_within_fame_bands.py` | forest scores, `gene_info.parquet` (paper counts) | `forest_within_fame_bands.csv` | Results: Paper count alone sets a high bar; The signal survives within bands... |
| 6 | `exp_2_XGBOOST\xgb_step3_model.py` -> `xgb_step4_fit.py` -> `xgb_step5_judge.py` | X, y, split | `xgb_out_of_fold_scores.csv`, `xgb_feature_importance.csv`, `xgb_within_fame_bands.csv` | Results: Two leaks inflated early results |
| 7 | `exp_2b_drop_one_group\drop_one_group.py` | X, y, split | `drop_one_group.csv` | Results: Function annotations carry the signal... |
| 8 | `exp_2c_job_leak_check\job_leak_check.py` | FlyBase GO file, lifespan paper list, XGBoost importances | `job_tags_from_lifespan_papers.csv`, `shared\data\X_clean_job.parquet` | Methods: Leakage controls; Results: Two leaks inflated early results |
| 9 | `exp_2d_XGB_clean_job\xgb_clean_job.py` | clean X, y, split | `xgb_clean_job_*` | Results: Two leaks inflated early results |
| 10 | `exp_2e_XGB_tuning\xgb_tune.py` | X, y, split | `xgb_tuned_out_of_fold_scores.csv`, `xgb_tuned_chosen_settings.csv` | Methods: Models and tuning; Results: Tuned models tie... |
| 11 | `exp_3_SVM\svm_step3_model.py` -> `svm_step4_fit.py` -> `svm_step5_judge.py` -> `svm_tune.py` -> `svm_tune_extend.py` -> `svm_rbf_followup.py` | X, y, split | `svm_*_out_of_fold_scores.csv`, `svm_*_chosen_settings.csv` | Methods: Models and tuning; Results: Tuned models tie... |
| 12 | `exp_4_Deep_learning\dl_step3_model.py` -> `dl_step4_fit.py` -> `dl_step5_judge.py` (helpers `dl_common.py`, `dl_tf_models.py`) | X, y, split | `dl_branched_*`, `dl_flat_*` | Methods: Models and tuning; Results: Tuned models tie... |
| 13 | `exp_5_3D_shape\shape_step1_check.py` -> `shape_tune_xgb.py`, `shape_tune_svm.py`, `shape_tune_dl.py` (helper `shape_common.py`) | X, y, split, `data\features\features_3d_shape.csv` | `*_tuned_shape_*` | Results: Protein structure adds nothing in either form |
| 14 | `shortlist\sl_step1_rank.py` -> `sl_step2_pick.py` -> `sl_step3_fly_lines.py` | tuned XGBoost, linear SVM and branched net scores; `shortlist\data\known_from_literature.csv`; FlyBase stock lists | `all_genes_ranked.csv`, `unknown_genes_ranked.csv`, `shortlist_for_augie.csv`, `fly_lines.csv` | Methods: Shortlist, conformal p-values and fly stocks; Results: Twenty untested candidates... |
| 15 | `confidence\cf_step1_pvalues.py` -> `cf_step2_shortlist.py` | `all_genes_ranked.csv`, shortlist, `shortlist\data\literature_check.csv` | `conformal_p_values_all_genes.csv`, `shortlist_with_confidence.csv` | Methods: Shortlist, conformal p-values...; Results: Twenty untested candidates... |

The "tested negatives" and "known gene recovered" results come from the scoring in `fly_eval.py` and the ranked list in step 14.
