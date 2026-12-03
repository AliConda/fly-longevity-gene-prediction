# 01_data: getting and cleaning the lifespan data

Copies of `data\scripts\` (copied 2 Dec 2026) plus four scripts written on 2 Dec 2026 to fill gaps. Your originals in `data\scripts\` are untouched.
Every script here runs from this folder on the F: drive with no arguments (defaults point at `F:\Fly Longevity Gene Prediction`).
Paths below are inside `F:\Fly Longevity Gene Prediction\data\`.

**Checked 2 Dec 2026:** scripts 02 to 09 were run in order on your raw files, and every file they make came out byte-for-byte identical to the one in `data\processed\` (all_experiments.csv, fly_genes_one_row_each.csv, the 3 new_negatives/landis files, the 2 Parker, 2 Paik/Copeland/Ren, 2 Magwire, Durham/Murali and Tsou files, all_experiments_plus_new_papers.csv, both merge_* files, and fly_gene_labels.csv). Script 00 in `check` mode: all 53 raw files match.

## Run order

| # | Script | Reads | Writes | Manuscript section |
|---|---|---|---|---|
| 0 | `00_download_raw_data.py` (NEW) | internet: FlyBase FB2026_03, GenAge build 21, SynergyAge, STRING v12, Alliance, NCBI, Europe PMC, PLoS | `raw\flybase\`, `raw\genage\`, `raw\synergyage\`, `raw\string\`, `raw\alliance\`, `raw\ncbi\`, `raw\screens\`; prints SAME / DIFFERENT for each file against the checksums of your copies. `check` = check only, download nothing. Never overwrites. | Methods: Lifespan records, Features (data sources) |
| 1 | `01_scrape_genage_fly.py` | `raw\genage\genage_models.csv`; GenAge web pages (internet) | `raw\genage\fly_detail_pages\*.html`, `raw\genage\genage_fly_details.csv` | Methods: Lifespan records |
| 2 | `02_build_table.py` (fixed) | `raw\genage\`, `raw\synergyage\models.json`, `raw\flybase\` | `processed\all_experiments.csv`, `processed\fly_genes_one_row_each.csv` | Methods: Lifespan records |
| 3 | `03_negatives_from_papers.py` | `processed\all_experiments.csv`, FlyBase IDs; Landis 2003 `.doc` and Nakayama 2014 `.xls` supplements converted first (see below) | `processed\new_negatives_from_papers.csv`, `new_negatives_gene_calls.csv`, `landis2003_all_lines_unmapped.csv` | Methods: Lifespan records |
| 4a | `04a_parker2020_rnai_screen.py` (NEW) | `raw\Amir_downloads\RNAi manuscript supplementary data_G3.xlsx` (Tables S4, S8, S13), `processed\all_experiments.csv` | `processed\parker2020_rnai_lifespan_results.csv`, `parker2020_gene_verdicts.csv` | Methods: Lifespan records |
| 4b | `04b_durham2014_murali2024.py` (NEW) | results typed in from the Durham 2014 paper (Fig 2a) and Murali 2024 thesis; FlyBase; `processed\fly_genes_one_row_each.csv` | `processed\durham2014_murali2024_gene_verdicts.csv` | Methods: Lifespan records |
| 4c | `04c_tsou2012_dub_rnai.py` (NEW) | results typed in from Tsou 2012 (PLoS One); FlyBase; `processed\fly_genes_one_row_each.csv` | `processed\tsou2012_dub_rnai_gene_verdicts.csv` | Methods: Lifespan records |
| 5 | `05_negatives_paik_copeland_ren.py` (fixed) | values typed from Paik 2012, Copeland 2009, Ren 2009; `processed\new_negatives_from_papers.csv`, `processed\all_experiments.csv`, FlyBase synonyms | `processed\paik_copeland_ren_lifespan_results.csv`, `paik_copeland_ren_gene_verdicts.csv` | Methods: Lifespan records |
| 6 | `06_magwire2010_lines.py` (fixed; needs `pip install xlrd`) | `raw\screens\PMC2912381\pgen.1001037.s005.xls` (cell colours), FlyBase IDs | `processed\magwire2010_mutant_screen_all_lines.csv` | Methods: Lifespan records |
| 7 | `07_magwire2010_genes.py` (fixed) | `processed\magwire2010_mutant_screen_all_lines.csv`, `processed\fly_genes_one_row_each.csv` | `processed\magwire2010_mutant_screen_gene_verdicts.csv` | Methods: Lifespan records |
| 8 | `08_merge_new_papers.py` | `processed\all_experiments.csv` + every per-paper file from steps 3-7 + FlyBase | `processed\all_experiments_plus_new_papers.csv`, `merge_new_papers_skipped_duplicates.csv`, `merge_new_papers_unmatched_genes.csv` | Methods: Lifespan records |
| 9 | `09_build_gene_labels.py` | `processed\all_experiments_plus_new_papers.csv`, FlyBase gene list | `processed\fly_gene_labels.csv` (absolute_yes / yes / no / unknown) | Methods: Gene labels; Results: Labels are sparse... |
| 10 | `11_download_uniprot_pages.py` | EBI Proteins API (internet) | `raw\uniprot\ebi_proteins_api_pages\*.json.gz` | Methods: Features |
| 11 | `14_download_alphafold.py` | EBI AlphaFold (internet) | `raw\alphafold\UP000000803_7227_DROME_v6.tar` | Methods: Protein structure |
| - | `flybase_lookup.py` (NEW) | helper for 4b and 4c: gene name / CG number -> FBgn + current FlyBase symbol | - | - |
| - | `xmltables.py` | a paper's full-text XML | prints its tables (helper used while hand-reading papers) | - |

Script 03 needs the two supplements as text/csv first (LibreOffice, once):
```
soffice --headless --convert-to txt gb-2003-4-2-r8-s1.doc      (in raw\screens\PMC151307)
soffice --headless --convert-to csv 1471-2156-15-46-S1.xls     (in raw\screens\PMC4021436)
%run ".../01_data/03_negatives_from_papers.py" "F:/Fly Longevity Gene Prediction/data" "<path>/gb-2003-4-2-r8-s1.txt" "<path>/1471-2156-15-46-S1.csv"
```

## What changed in the copies (2 Dec 2026)
- `02`: wrote `longevity_interventions.csv`, now writes `all_experiments.csv` (the name it was renamed to by hand).
- `05`, `06`, `07`: had cloud-machine paths written in (`/mnt/project-files/...`, `/tmp/...`); now read and write in `data\`. `06`/`07` now use the current names `magwire2010_mutant_screen_all_lines.csv` / `..._gene_verdicts.csv`.
- `01`, `08`, `09`, `11`: default folder is now the F: project (08 used to default to the cloud path).
- `01`, `03`, `08`, `09`: files are read as UTF-8, so Windows does not choke on special characters in FlyBase names.
- All other code is unchanged. Your originals in `data\scripts\` still have the old names and paths.

## Still done by hand
- Durham 2014, Murali 2024, Tsou 2012, Paik 2012, Copeland 2009, Ren 2009: the results were read from the papers' figures/tables and are typed into scripts 04b, 04c and 05. The scripts redo everything else (gene matching, "already in our data").
- Publisher PDFs/supplements that are not open access are in `raw\Amir_downloads\` (downloaded by hand).
- STRING and Alliance download links could not be tested from here (blocked network); FlyBase, GenAge, SynergyAge, NCBI, Europe PMC were tested and give identical files. NCBI files are rebuilt daily, so a new download will differ from yours.
