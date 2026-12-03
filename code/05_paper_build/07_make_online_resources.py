"""Step 7. Electronic supplementary material, named as GeroScience asks ("Online Resource N"):
  ESM_1.pdf  (Online Resource 1): supplementary tables S1-S6 with notes (made as .docx, then converted to PDF)
  ESM_2.xlsx (Online Resource 2): data tables (ranked list of all 13,986 genes, shortlist with reserves, all metrics)
Each file starts with the article title, journal, author, affiliation and e-mail, as the journal requires.
PDF conversion uses LibreOffice (soffice) if it is installed; otherwise open ESM_1.docx in Word and Save as PDF.
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/07_make_online_resources.py"
"""
import shutil, subprocess
import pandas as pd
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Cm, Pt
from common import EXP, NOV, PUB
import manuscript_text as M

S = PUB / "supplement"; S.mkdir(parents=True, exist_ok=True); T = PUB / "tables"
HEADER = [("Article", M.TITLE.replace("*", "")), ("Journal", "GeroScience"), ("Author", "{{Author full name}}"),
          ("Affiliation", "London South Bank University, London, UK; Consultensor Ltd, UK"), ("E-mail", "{{name@lsbu.ac.uk}}")]

# ============================================================ ESM_1 (tables S1-S6)
doc = Document()
for s in doc.sections: s.left_margin = s.right_margin = Cm(2.0); s.top_margin = s.bottom_margin = Cm(2.0)
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
def P(text, bold=False, size=None, after=4):
    p = doc.add_paragraph(); parts = text.split("{{")
    for i, part in enumerate(parts):
        if i and "}}" in part:
            ph, rest = part.split("}}", 1); r = p.add_run(ph); r.font.highlight_color = WD_COLOR_INDEX.YELLOW; r.bold = bold
            if size: r.font.size = Pt(size)
            part = rest
        r = p.add_run(part); r.bold = bold
        if size: r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after); return p
def TAB(df, title, note=None, size=8):
    P(title, bold=True, after=2)
    t = doc.add_table(rows=len(df) + 1, cols=len(df.columns)); t.style = "Table Grid"
    for j, c in enumerate(df.columns):
        cell = t.cell(0, j); cell.text = str(c); cell.paragraphs[0].runs[0].bold = True
    for i, row in enumerate(df.itertuples(index=False), 1):
        for j, v in enumerate(row): t.cell(i, j).text = "" if pd.isna(v) else str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs: r.font.size = Pt(size)
    if note: P(note, size=8, after=10)
    else: P("", after=8)

P("Online Resource 1", bold=True, size=13)
for k, v in HEADER: P(f"{k}: {v}", size=9, after=0)
P("", after=6)
P("Supplementary tables S1–S6. All values were recomputed from the saved out-of-fold scores by the scripts in the "
  "publication/python_code folder of the code repository.", after=10)

# S1 hyperparameters
xgb = pd.read_csv(EXP / "exp_2e_XGB_tuning/results/xgb_tuned_chosen_settings.csv")
svm = pd.read_csv(EXP / "exp_3_SVM/results/svm_tuned_ext_chosen_settings.csv")
br = pd.read_csv(EXP / "exp_4_Deep_learning/results/dl_branched_chosen_settings.csv")
fl = pd.read_csv(EXP / "exp_4_Deep_learning/results/dl_flat_chosen_settings.csv")
def chosen(df, cols): return "; ".join(f"fold {int(r.outer_fold)}: " + ", ".join(f"{c} {getattr(r, c)}" for c in cols) for r in df.itertuples())
s1 = pd.DataFrame([
    ["XGBoost", "max_depth {3,4,6,8}; learning_rate {0.02,0.05,0.1}; n_estimators {300,600,1000}; colsample_bytree {0.1,0.3,0.5}; "
                "subsample {0.6,0.8,1.0}; min_child_weight {1,5,20}; reg_lambda {1,5,20}; 25 random settings of 2,916",
     chosen(xgb, ["max_depth", "learning_rate", "n_estimators", "colsample_bytree", "subsample", "min_child_weight", "reg_lambda"])],
    ["Linear SVM", "C {1e-6, 3e-6, 1e-5, 3e-5, 1e-4} (after a first grid 1e-4 to 1e-2)", chosen(svm[svm.svm == "linear"], ["svm__C"])],
    ["Radial SVM", "PCA components {50,100} × C {0.003,0.01,0.03,0.1} × gamma {1e-4,2e-4,4e-4}",
     chosen(svm[svm.svm == "rbf"], ["pca__n_components", "svm__C", "svm__gamma"])],
    ["Branched network", "dropout {0.3,0.5} × L2 {1e-4,1e-3} × width {32,64}; early stopping; 5 random starts", chosen(br, ["dropout", "l2", "width"])],
    ["Flat network", "as for the branched network", chosen(fl, ["dropout", "l2", "width"])],
], columns=["Model", "Search space (inner 3-fold family-grouped CV, scored by average precision)", "Chosen settings per outer fold"])
TAB(s1, "Table S1. Hyperparameters searched and chosen by nested cross-validation",
    "Inner-fold average precision (about 0.19 to 0.23) exceeds the outer values, as expected; only outer values are reported "
    "in the article. Several choices lie on grid edges (XGBoost depth and number of trees; radial SVM C and gamma; network dropout).")

# S2 per-fold AP
pf = pd.read_csv(T / "per_fold_AP.csv", index_col=0).round(3).reset_index().rename(columns={"index": "Model"})
TAB(pf, "Table S2. Average precision for strong positives in each of the five protein-family folds")

# S3 leak: top tags
lk = pd.read_csv(EXP / "exp_2c_job_leak_check/results/job_tags_from_lifespan_papers.csv").head(20)
lk.columns = ["GO tag", "Strong positives with tag (before)", "Strong positives losing tag", "Unknown genes with tag (before)", "Unknown genes losing tag", "Share of strong positives losing tag"]
lk["GO tag"] = lk["GO tag"].str.replace("takes_part_in_", "").str.replace("_", " ")
TAB(lk, "Table S3. The 20 Gene Ontology tags most affected by removing annotations that cite a fly lifespan paper",
    "1,173 fly lifespan papers; 2,406 of 129,040 Gene Ontology annotations on the 13,986 genes cited one of them.")

# S4 shortlist literature notes and stocks
sl = pd.read_csv(T / "Table7_shortlist.csv")
TAB(sl[["gene_symbol", "gene_id", "human_orthologue", "prior_evidence", "note"]].rename(columns={
    "gene_symbol": "Gene", "gene_id": "FlyBase ID", "human_orthologue": "Human orthologue (algorithms agreeing / total)",
    "prior_evidence": "Prior evidence", "note": "Literature note"}),
    "Table S4. Shortlisted genes: identifiers, human orthologues and literature notes", size=7.5)

# S5 conformal calibration and bootstrap intervals
cal = pd.read_csv(T / "conformal_calibration_check.csv").round(3)
cal.columns = ["Nominal level alpha", "Observed share of known strong positives with p ≤ alpha"]
TAB(cal, "Table S5a. Validity of within-band conformal p-values on known strong positives (each fold against the other folds)")
ci = pd.read_csv(T / "bootstrap_CIs.csv").round(3); ci.columns = ["Quantity", "Lower 95% limit", "Upper 95% limit"]
TAB(ci, "Table S5b. Bootstrap 95% confidence intervals (1,000 resamples of genes, stratified by fold and label)")

# S6 depth-map details
f5 = pd.read_csv(NOV / "exp_05_net_features_into_xgb/results/xgb_with_without_net_chosen_settings.csv")
TAB(f5, "Table S6. Tuned XGBoost without and with the 384 depth-map network values: settings and test average precision per outer fold", size=7)
P("Depth-map construction: atoms centred and rotated onto principal axes (signs fixed by the skew of the atom distribution; "
  "third axis = cross product of the first two, determinant +1, all interatomic distances preserved); cube of 513 voxels of 1 Å "
  "per side; atom radii C 1.7, N 1.55, O 1.52, S 1.8 Å; depth = number of empty voxels before the first filled voxel along "
  "each ray, −1 for a miss; network input = depth/512 for hits and −1 for misses. 13,601 genes (13,444 proteins) have maps; "
  "395 of the 13,986 genes have no AlphaFold model (21 of them strong positives).", size=9)
d1 = S / "ESM_1.docx"; doc.save(d1)
soffice = shutil.which("soffice") or shutil.which("soffice.exe")
if soffice:
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(S), str(d1)], check=True, capture_output=True)
    print("saved", S / "ESM_1.pdf")
else:
    print("LibreOffice not found: open", d1, "in Word and Save as PDF (ESM_1.pdf)")

# ============================================================ ESM_2 (data tables)
r = pd.read_csv(EXP / "shortlist/results/all_genes_ranked.csv")
c = pd.read_csv(EXP / "confidence/results/conformal_p_values_all_genes.csv")[["gene_id", "p_hit", "p_hit_band"]]
r = r.merge(c, on="gene_id", how="left").sort_values("avg_pct", ascending=False)
short = pd.read_csv(EXP / "confidence/results/shortlist_with_confidence.csv")
readme = pd.DataFrame({"Online Resource 2": [f"{k}: {v.replace('{{', '').replace('}}', '')}" for k, v in HEADER] + [
    "", "Sheets:",
    "all_genes_ranked: every protein-coding gene with its label, fold, paralogue family, papers, study-intensity band, within-fold "
    "percentiles of tuned XGBoost (pct_xgb), tuned linear SVM (pct_svm) and branched network (pct_network), their average (avg_pct) "
    "and minimum (min_pct), and conformal p-values (overall p_hit; within band p_hit_band). Scores are out-of-fold.",
    "shortlist_and_reserves: the 20 candidates and 15 reserves with conformal p-values and literature status.",
    "shortlist_details: the 20 candidates with human orthologues and public fly stocks (RNAi / overexpression lines).",
    "lifespan_sources, feature_groups, model_performance, fame_bands, shape_descriptors, depth_maps, per_fold_AP, bootstrap_CIs: "
    "the data behind Tables 1-6 and Online Resource 1."]})
with pd.ExcelWriter(S / "ESM_2.xlsx") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    r.to_excel(xw, sheet_name="all_genes_ranked", index=False)
    short.to_excel(xw, sheet_name="shortlist_and_reserves", index=False)
    sl.to_excel(xw, sheet_name="shortlist_details", index=False)
    for name, f in [("lifespan_sources", "Table1_lifespan_sources.csv"), ("feature_groups", "Table2_feature_groups.csv"),
                    ("model_performance", "Table3_model_performance.csv"), ("fame_bands", "Table4_fame_bands.csv"),
                    ("shape_descriptors", "Table5_shape_descriptors.csv"), ("depth_maps", "Table6_depth_map_experiments.csv"),
                    ("per_fold_AP", "per_fold_AP.csv"), ("bootstrap_CIs", "bootstrap_CIs.csv")]:
        pd.read_csv(T / f).to_excel(xw, sheet_name=name, index=False)
print("saved", S / "ESM_2.xlsx", "| genes:", len(r))
