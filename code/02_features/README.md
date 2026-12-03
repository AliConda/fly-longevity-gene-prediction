# 02_features: describing every gene (the seven feature groups + Big_dady)

Copies of `data\scripts\` (copied 2 Dec 2026). Your originals in `data\scripts\` are untouched. Every script here runs from this folder with no arguments.
Paths below are inside `F:\Fly Longevity Gene Prediction\data\`. Run after `01_data`. One row per gene, keyed by `gene_id` (FlyBase FBgn).

## Run order

| # | Script | Reads | Writes | Manuscript section |
|---|---|---|---|---|
| 1 | `10_make_protein_ai_features.py` | UniProt fly proteome (downloads it into `raw\uniprot\` once), ESM-2 650M model (GPU) | `features\features_protein_ai.csv` (group 1: 1,280 numbers per gene) | Methods: Features; Results: Function annotations carry the signal; protein embeddings do not add to it |
| 2 | `12_build_features.py` | `processed\fly_gene_labels.csv`; `raw\flybase\` (GO tags + go-basic.obo, interactions, papers, alleles, expression, orthologues, paralogues); `raw\uniprot\` pages; `raw\string\`; `raw\ncbi\`; `raw\alliance\`; `processed\all_experiments_plus_new_papers.csv` (for cousins) | groups 2-7: `features\features_job_tags.csv.gz` + `features_job_tags_column_key.csv`, `features_location.csv`, `features_friends.csv` + `friends_edge_list.csv`, `features_fame.csv` (bias checks only), `features_body_map.csv`, `features_cousins.csv` | Methods: Features |
| 3 | `13_build_big_dady.py` | `processed\fly_gene_labels.csv` + the 7 feature files | `processed\Big_dady.parquet` (13,986 genes x 2,721 columns) | Methods: Features |
| 4 | `15_make_3d_shape_features.py` | `raw\alphafold\` tar, UniProt proteome, `raw\flybase\fbgn_NAseq_Uniprot_fb_2026_03.tsv.gz` | `features\features_3d_shape.csv` (16 shape numbers) | Methods: Protein structure; Results: Protein structure adds nothing in either form |

## Notes
- Changed in the copies (2 Dec 2026), paths only: `13_build_big_dady.py` used to find the data folder from its own location; `10` and `12` defaulted to the current folder. All three now default to the F: project.
- The 3D shape file is not part of Big_dady; `03_models\exp_5_3D_shape` adds it.
