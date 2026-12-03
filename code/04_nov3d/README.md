# 04_nov3d: protein shape as depth-map images (Nov3D)

Copies of the `code\` folders in `Nov3D\` (copied 2 Dec 2026). Same folder names as in `Nov3D\`. Your originals are untouched.
Data (depth maps, images) and results are NOT copied; they stay in `Nov3D\`, and the copies read and write there.
Only change: 13 copies found their folder from their own location (TEST_Python exp_01-05 and `test_lab\02`). That one line now names the original folder in `Nov3D\` (marked "copy in publication\python_code"), so results land in the same place as before and the scripts still find each other.

All of this supports Methods: Protein structure, and Results: Protein structure adds nothing in either form.

## Run order

| # | Script | Reads | Writes |
|---|---|---|---|
| 1 | `test_lab\01_rotate_one_protein.py` | `data\raw\alphafold\` tar, `data\features\features_3d_shape.csv` (gene to protein) | `Nov3D\test_lab\results\<id>\` rotated protein (PCA, one protein) |
| 2 | `test_lab\02_depth_maps_one_protein.py` | step 1 output (`rotated.pdb`) | voxels and 6 depth maps for that one protein (`.npy`) |
| 3 | `size_scan\03_scan_protein_sizes.py` | AlphaFold tar | `Nov3D\size_scan\results\protein_sizes.csv` (chose the 513 cube) |
| 4 | `depth_maps_513\04_build_depth_maps_513.py` | AlphaFold tar, `features_3d_shape.csv` | `Nov3D\depth_maps_513\data\chunk_*.npz` + `index.csv` (13,601 genes, 6 maps each) |
| 5 | `TEST_Python\exp_01_three_resnets\t1_make_images.py` -> `t3_train_score.py` -> `t4_judge.py` (model in `t2_model.py`) | depth maps, `Experiments\shared\data\split.csv`, `fly_gene_labels.csv` | 128 px images in `TEST_Python\data\`, `3resnet_out_of_fold_scores.csv`, row in `Nov3D\TEST_Python\results_table.csv` (ageing AP 0.041) |
| 6 | `TEST_Python\exp_02_enzyme_sanity\e1_make_enzyme_labels.py` -> `e2_train_score.py` -> `e3_judge.py` | images, FlyBase GO tags, split | `enzyme_labels.csv`, `enzyme_out_of_fold_scores.csv` (enzyme ROC AUC 0.73) |
| 7 | `TEST_Python\exp_03_three_resnets_513\f0_full_size_data.py` (helper) -> `f1_train_score.py` -> `f2_judge.py` | full 513 maps, split, labels | ageing at full size (AP 0.047) |
| 8 | `TEST_Python\exp_04_enzyme_sanity_513\g1_train_score.py` -> `g2_judge.py` | full 513 maps, enzyme labels | enzyme at full size (ROC AUC 0.77) |
| 9 | `TEST_Python\exp_05_net_features_into_xgb\n1_train_enzyme_nets.py` -> `n2_extract_features.py` -> `n3_xgb_with_without.py` | full maps, enzyme labels, `Experiments\shared\data\X.parquet`, `y.parquet`, split | saved nets, 384 shape numbers per gene, tuned XGBoost with vs without (AP 0.1795 vs 0.1803) |

Report for exp_05: `Nov3D\docs\N05_Nov3D_Exp05_network_shape_features_into_XGBoost.docx`.
