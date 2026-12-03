"""Step 6. Build the GeroScience manuscript (Word) from manuscript_text.py, references_list.py and the tables/figures
made by steps 1-5.
Format (GeroScience instructions): Times 10 pt; pages numbered except the title page; line numbers; at most 3 heading
levels; order = title page, abstract + keywords, Introduction, Methods (with Statistics), Results, Discussion,
Acknowledgments, Statements and Declarations, References, Figure legends, Tables, Figures. Numbered references [1] in order
of first mention. Figure legends start with bold "Fig. N" and have no end punctuation. Tables are embedded as Word tables.
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/05_paper_build/06_build_manuscript.py"
"""
import re
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from common import PUB
import manuscript_text as M
from references_list import REFS

T = PUB / "tables"; IMG = PUB / "images"
OUT = PUB / "manuscript" / "Manuscript_GeroScience.docx"

# ---------------------------------------------------------------- citation numbering (order of first mention)
order = []
def cite_text(text):
    def rep(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        nums = []
        for k in keys:
            if k not in REFS: raise KeyError(f"reference {k} not in references_list.py")
            if k not in order: order.append(k)
            nums.append(order.index(k) + 1)
        nums = sorted(set(nums)); parts = []; i = 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
            parts.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ", ".join(str(n) for n in nums[i:j + 1]))
            i = j + 1
        return "[" + ", ".join(parts) + "]"
    return re.sub(r"\[(@[^\]]+)\]", rep, text)

# ---------------------------------------------------------------- document and styles
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for s in doc.sections: s.top_margin = s.bottom_margin = Cm(2.5); s.left_margin = s.right_margin = Cm(2.5)
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 2.0; st.paragraph_format.space_after = Pt(0)
for name, size, bold, italic in [("Heading 1", 12, True, False), ("Heading 2", 10, True, False), ("Heading 3", 10, False, True)]:
    h = doc.styles[name]; h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.bold = bold; h.font.italic = italic
    h.font.color.rgb = RGBColor(0, 0, 0); h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    rf = h.element.rPr.rFonts; rf.set(qn("w:ascii"), "Times New Roman"); rf.set(qn("w:hAnsi"), "Times New Roman"); rf.set(qn("w:cs"), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    h.paragraph_format.space_before = Pt(12); h.paragraph_format.space_after = Pt(4); h.paragraph_format.line_spacing = 2.0

# page numbers in the footer, none on the title page; continuous line numbers
sp = sec._sectPr
tp = OxmlElement("w:titlePg"); sp.append(tp)
ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "283"); sp.append(ln)
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for kind, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
    r = fp.add_run()
    if kind:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind); r._r.append(e)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
sec.different_first_page_header_footer = True

TOKEN = re.compile(r"(\{\{.*?\}\}|\*\*.*?\*\*|\*[^*]+?\*|\^[^^]+?\^)")
def runs(p, text, size=None, bold=False, italic=False):
    for part in TOKEN.split(text):
        if not part: continue
        b, i, sup, hl = bold, italic, False, False
        if part.startswith("{{"): part, hl = part[2:-2], True
        elif part.startswith("**"): part, b = part[2:-2], True
        elif part.startswith("*"): part, i = part[1:-1], True
        elif part.startswith("^"): part, sup = part[1:-1], True
        # nested italics inside placeholders / bold
        for k, sub in enumerate(part.split("*")):
            if not sub: continue
            r = p.add_run(sub); r.bold = b; r.italic = i or (k % 2 == 1); r.font.superscript = sup
            if size: r.font.size = Pt(size)
            if hl: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p
def para(text, size=None, bold=False, italic=False, align=None, after=0, spacing=None, cite=True):
    p = doc.add_paragraph()
    runs(p, cite_text(text) if cite else text, size, bold, italic)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if align == "j": p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(after)
    if spacing: p.paragraph_format.line_spacing = spacing
    return p
def heading(text, level): doc.add_heading(text, level=level)
def page_break(): doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
def no_line_numbers(p):
    pPr = p._p.get_or_add_pPr(); s = OxmlElement("w:suppressLineNumbers"); pPr.append(s)

# ---------------------------------------------------------------- title page
for p in [para(M.TITLE, size=14, bold=True, after=12, spacing=1.5),
          para(M.AUTHORS, size=11, after=8, spacing=1.5)] + \
         [para(a, size=10, after=2, spacing=1.5) for a in M.AFFILIATIONS] + \
         [para(M.CORRESPONDING, size=10, after=2, spacing=1.5), para(M.ORCID, size=10, after=2, spacing=1.5),
          para("Running title: " + M.RUNNING_TITLE, size=10, after=2, spacing=1.5),
          para("Article type: Research Article", size=10, after=2, spacing=1.5)]:
    pass
page_break()

# ---------------------------------------------------------------- abstract and keywords
heading("Abstract", 1)
para(M.ABSTRACT)
p = para(""); runs(p, "**Keywords** " + " · ".join(M.KEYWORDS))
page_break()

# ---------------------------------------------------------------- body
for item in M.BODY:
    if item[0] == "p": para(item[1])
    else: heading(item[1], item[0])

heading("Acknowledgments", 1); para(M.ACK)
heading("Statements and Declarations", 1)
for h, t in M.DECLARATIONS:
    heading(h, 2); para(t)

# ---------------------------------------------------------------- tables (citations inside captions count in order)
def fmt(v, nd=3):
    return "–" if pd.isna(v) else f"{v:.{nd}f}"
src = pd.read_csv(T / "Table1_lifespan_sources.csv")
feat = pd.read_csv(T / "Table2_feature_groups.csv")
perf = pd.read_csv(T / "Table3_model_performance.csv")
band = pd.read_csv(T / "Table4_fame_bands.csv")
shape = pd.read_csv(T / "Table5_shape_descriptors.csv")
nov = pd.read_csv(T / "Table6_depth_map_experiments.csv")
sl = pd.read_csv(T / "Table7_shortlist.csv")

cite_of = {"Parker2020_G3": "Parker2020", "Marques2026_eLife": "Marques2026", "Huang2020_Mackay": "Huang2020", "Shen2009_Tower": "Shen2009",
           "Copeland2009_CurrBiol": "Copeland2009", "Tsou2012_PLoSOne": "Tsou2012", "Nakayama2014_Aigaki": "Nakayama2014", "Paik2012_MAD": "Paik2012",
           "Durham2014_NatCommun": "Durham2014", "Murali2024_LancasterPhD": "Murali2024", "Ren2009_ExpGerontol": "Ren2009",
           "Magwire2010_PLoSGenet": "Magwire2010", "GenAge_build21": "Tacutu2018", "SynergyAge_2020": "Bunu2020", "FlyBase_FB2026_03": "Ozturk2024"}
notes1 = {"Marques2026_eLife": "values read from a published figure", "Shen2009_Tower": "RU486 GeneSwitch; 52 records are baculovirus transgenes",
          "Huang2020_Mackay": "per sex and temperature", "Copeland2009_CurrBiol": "lines not backcrossed", "Tsou2012_PLoSOne": "sexes pooled, no statistics",
          "Magwire2010_PLoSGenet": "P-element lines, about 10 flies per sex", "Nakayama2014_Aigaki": "toxicity screen; cannot make a gene positive",
          "Durham2014_NatCommun": "mated females", "Murali2024_LancasterPhD": "PhD thesis", "SynergyAge_2020": "mostly worm records",
          "GenAge_build21": "202 fly genes", "FlyBase_FB2026_03": "allele lifespan phenotypes"}
name1 = {"FlyBase_FB2026_03": "FlyBase FB2026_03", "SynergyAge_2020": "SynergyAge", "GenAge_build21": "GenAge, Build 21"}
rows1 = [["Source", "Evidence tier", "Records (all species)", "Fly records", "Fly genes", "Fly genes not in databases", "Notes"]]
for r in src.itertuples():
    nm = name1.get(r.source_code, r.source.replace("Murali 2024 (PhD thesis)", "Murali 2025"))
    rows1.append([f"{nm} [@{cite_of[r.source_code]}]", r.tier, f"{r.records_all_species:,}", f"{r.fly_records:,}", f"{r.fly_genes:,}",
                  "–" if pd.isna(r.fly_genes_not_in_databases) else f"{int(r.fly_genes_not_in_databases):,}", notes1.get(r.source_code, "")])
rows1.append(["Landis et al. [@Landis2003]", "–", "0", "0", "0", "–", "all mappable rows already in FlyBase"])
rows1.append(["Total", "", f"{src.records_all_species.sum():,}", f"{src.fly_records.sum():,}", "2,298", "", "1,173 fly lifespan papers"])
gsrc = {"job": "FlyBase GO annotations; UniProt keywords", "protein_ai": "UniProt; ESM-2", "body_map": "FlyAtlas2; modENCODE; Fly Cell Atlas",
        "location": "GO cellular component; UniProt", "cousins": "Alliance; DIOPT via FlyBase; lifespan records", "friends": "FlyBase; STRING v12"}
rows2 = [["Feature group", "Columns", "Genes with any non-zero value", "Sources"]]
for r in feat.itertuples():
    rows2.append([r.group, f"{r.columns:,}", f"{r.genes_with_data:,}", gsrc.get(r.code, "") if isinstance(r.code, str) else ""])
rows2.append(["Study intensity (bias checks only, never an input)", "8", "13,986", "FlyBase; UniProt"])
lab3 = {"Cousin rule (no learning)": "Orthologue rule (no learning)", "Ensemble: XGBoost + linear SVM": "Average: XGBoost + linear SVM",
        "Ensemble: XGBoost + linear SVM + branched network": "Average: three tuned models",
        "RBF SVM (tuned)": "Radial SVM (tuned)", "Random forest, original inputs": "Random forest, original inputs",
        "XGBoost (untuned), original job tags": "XGBoost (untuned), annotations not yet cleaned"}
rows3 = [["Ranking or model", "Average precision (mean ± SD)", "Strong positives in top 20", "Recall in top 5%", "Mean rank of tested negatives", "Spearman with paper count"]]
for r in perf.itertuples():
    if r.model == "Random forest, original inputs": rows3.append(["Before leak removal", "", "", "", "", ""])
    rows3.append([lab3.get(r.model, r.model).replace("SVM", "SVM"), fmt(r.ap_mean) + ("" if pd.isna(r.ap_sd) else f" ± {r.ap_sd:.3f}"),
                  "0.7" if r.model == "Random ordering" else f"{r.top20:.1f}", f"{r.rec5:.3f}", f"{r.no_rank:.3f}",
                  "–" if pd.isna(r.spearman_papers) else f"{r.spearman_papers:.2f}"])
rows4 = [["Band", "Papers per gene", "Genes", "Strong positives", "Chance", "Paper count", "XGBoost (tuned)", "Linear SVM (tuned)", "Branched network", "Average of three"]]
for r in band.itertuples():
    rows4.append([str(r.band), f"{r.papers_min}–{r.papers_max:,}", f"{r.genes:,}", str(r.strong_pos), fmt(r.random), fmt(r.paper_count),
                  fmt(r.xgb_tuned), fmt(r.linear_svm_tuned), fmt(r.branched_nn), fmt(r.ensemble3)])
rows5 = [["Model (13,139 genes, 460 strong positives)", "Without shape", "With shape", "Top 20, without / with", "Folds improved"]]
for r in shape.itertuples():
    rows5.append([r.model.replace("Average of the three rankings", "Average of the three"), f"{r.ap_without:.3f} ± {r.sd_without:.3f}",
                  f"{r.ap_with:.3f} ± {r.sd_with:.3f}", f"{r.top20_without:.1f} / {r.top20_with:.1f}", f"{r.folds_improved} of 5"])
rows6 = [["Task and model", "Genes", "Positives", "Measure", "Value (mean ± SD)", "Chance"]]
lab6 = {"3-ResNet on depth maps (513), ageing": "Lifespan: depth-map network", "3-ResNet on depth maps (513), enzyme": "Enzyme: depth-map network",
        "Protein length alone, enzyme": "Enzyme: protein length alone", "Tuned XGBoost, without_net": "Lifespan: tuned XGBoost",
        "Tuned XGBoost, with_net": "Lifespan: tuned XGBoost + 384 network values"}
for r in nov.itertuples():
    rows6.append([lab6[r.experiment], f"{r.genes:,}", f"{r.positives:,}", "ROC AUC" if r.metric == "ROC AUC" else "Average precision",
                  f"{r.value:.3f} ± {r.sd:.3f}" if r.metric != "ROC AUC" or True else "", fmt(r.reference)])
rows7 = [["Gene", "Human orthologue", "Band", "Papers", "Rank among unknown genes", "Within-band conformal p", "Prior lifespan evidence", "RNAi / UAS lines"]]
for r in sl.itertuples():
    hum = r.human_orthologue
    hum = "none" if hum == "none" else ", ".join(re.sub(r" \(.*?\)", "", x) for x in hum.split(", "))
    hum = hum if hum == "none" else ", ".join(f"*{x}*" for x in hum.split(", "))
    rows7.append([f"*{r.gene_symbol}*", hum, str(r.fame_band), f"{int(r.papers)}", str(r.rank_among_unknown), f"{r.p_hit_band:.3f}",
                  r.prior_evidence, f"{int(r.RNAi_lines)} / {int(r.overexpression_lines)}"])

TABLES = [
("Table 1", "Sources of lifespan records. Databases first, then published screens mined for per-gene results, including null "
            "results, ordered by evidence tier. 'Fly genes not in databases' counts genes that the screen added beyond GenAge, "
            "SynergyAge and FlyBase", rows1, [3.6, 1.7, 1.7, 1.3, 1.2, 1.7, 4.2]),
("Table 2", "Feature groups in the leak-controlled model input (13,986 genes × 2,691 features). Study-intensity columns were "
            "kept apart and used only to measure study bias", rows2, [6.2, 1.6, 2.6, 4.6]),
("Table 3", "Performance in protein-family-grouped five-fold cross-validation, judged on the 482 strong positives (13,986 "
            "genes). Mean rank of tested negatives: mean percentile rank of the 13 tested-negative genes (0 = top, 0.5 = "
            "random). Averages combine within-fold rank percentiles of the tuned models with equal weights; they were chosen "
            "after the individual results were seen. SVM, support vector machine; SD, standard deviation across folds", rows3,
            [5.0, 2.6, 1.8, 1.6, 1.9, 2.0]),
("Table 4", "Average precision within five equal-sized bands of study intensity (genes ordered by number of FlyBase papers), "
            "computed on pooled out-of-fold scores. SVM, support vector machine", rows4, [0.9, 1.7, 1.1, 1.3, 1.1, 1.3, 1.6, 1.6, 1.6, 1.6]),
("Table 5", "Like-for-like test of 16 AlphaFold shape descriptors on the 13,139 genes with all 16 values (chance 0.035; paper "
            "count 0.142 on these genes). Values are average precision, mean ± standard deviation over five folds. The "
            "average of the three uses within-fold rank percentiles", rows5, [5.4, 2.4, 2.4, 2.6, 2.0]),
("Table 6", "Depth-map experiments. The network is the untuned three-branch residual network trained on full-size "
            "513 × 513 maps; the enzyme task checks that the maps carry learnable shape information. The XGBoost rows use the "
            "13,591 genes that have maps, with the same folds and nested tuning as the main analysis. Values are mean ± "
            "standard deviation over five protein-family folds", rows6, [5.8, 1.4, 1.5, 2.6, 2.4, 1.3]),
("Table 7", "Twenty untested candidate genes, selected within study-intensity bands 3 to 5 from the average of three tuned "
            "models (all three in their top 10%; at most one gene per paralogue family). Rank among the 12,282 unknown genes. "
            "Conformal p is computed against known strong positives of the same band. Human orthologues are the "
            "best-scoring pairs in the Alliance of Genome Resources. Prior lifespan evidence from a targeted literature "
            "search. Stocks from FlyBase FB2026_03. Reserves: band 5 *Gtpx*, *hpo*, *dco*, *Jra*, *Desat1*; band 4 *AdipoR*, "
            "*CAH1*, *ND-B14*, *Edem2*, *COX8*; band 3 *PXo*, *Wdr24*, *tzn*, *Ttd14*, *UQCR-11* (not checked against the "
            "literature)", rows7, [1.9, 3.2, 1.1, 1.3, 1.9, 1.9, 2.8, 1.7]),
]
# resolve citations in table cells now (they come after the text, so numbering continues in order)
for t in TABLES:
    for row in t[2]:
        for j, c in enumerate(row): row[j] = cite_text(c)

# ---------------------------------------------------------------- references
heading("References", 1)
for n, k in enumerate(order, 1):
    p = doc.add_paragraph(); runs(p, f"{n}.\t{REFS[k]}")
    p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.8))
unused = sorted(set(REFS) - set(order))
if unused: print("WARNING: references never cited:", unused)

# ---------------------------------------------------------------- figure legends
heading("Figure legends", 1)
for lab, text in M.FIG_LEGENDS:
    p = doc.add_paragraph(); r = p.add_run(lab); r.bold = True; p.add_run(" "); runs(p, text)
    p.paragraph_format.space_after = Pt(6)
    assert not text.rstrip().endswith((".", ";", ":")), lab

# ---------------------------------------------------------------- tables
def borders(tbl):
    tblPr = tbl._tbl.tblPr; b = OxmlElement("w:tblBorders")
    for edge, val in [("top", "single"), ("bottom", "single"), ("insideH", "nil"), ("insideV", "nil"), ("left", "nil"), ("right", "nil")]:
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), val); e.set(qn("w:sz"), "6"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); b.append(e)
    tblPr.append(b)
def cell_bottom(cell):
    tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
    e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000"); b.append(e); tcPr.append(b)
for lab, cap, rows, widths in TABLES:
    page_break()
    p = doc.add_paragraph(); r = p.add_run(lab); r.bold = True; p.add_run(" "); runs(p, cite_text(cap))
    p.paragraph_format.space_after = Pt(6); p.paragraph_format.line_spacing = 1.15
    tbl = doc.add_table(rows=len(rows), cols=len(rows[0])); tbl.alignment = WD_TABLE_ALIGNMENT.CENTER; borders(tbl)
    tbl.autofit = False
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = tbl.cell(i, j); c.text = ""; cp = c.paragraphs[0]; cp.paragraph_format.line_spacing = 1.0
            runs(cp, str(v), size=8, bold=(i == 0) or (str(v) in ("Before leak removal", "Total")))
            if j > 0 and i > 0 and lab not in ("Table 2",) and not (lab == "Table 1" and j in (1, 6)) and not (lab == "Table 7" and j in (1, 6)):
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if i == 0: cell_bottom(c)
            c.width = Cm(widths[j])
    for gc, w in zip(tbl._tbl.tblGrid.findall(qn("w:gridCol")), widths): gc.set(qn("w:w"), str(int(w * 567)))

# ---------------------------------------------------------------- figures (also supplied as separate TIFF/PDF files)
for k in range(1, 6):
    page_break()
    doc.add_picture(str(IMG / f"Fig{k}_preview_600dpi.png"), width=Cm(16.0))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(); r = p.add_run(f"Fig. {k}"); r.bold = True
    p.add_run("  (high-resolution file supplied separately as Fig" + str(k) + ".tif)").italic = True

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
words = len(re.sub(r"\[[^\]]*\]", "", " ".join(t for k, t in M.BODY if k == "p")).split())
print("saved", OUT, "| references cited:", len(order), "| main-text words:", words,
      "| abstract words:", len(M.ABSTRACT.replace("*", "").split()))
