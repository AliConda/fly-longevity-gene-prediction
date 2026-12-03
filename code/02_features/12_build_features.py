"""
Stage 4: build feature groups 2-7 (group 1, the protein AI numbers, is 10_make_protein_ai_features.py).

One CSV per group in data/features/, one row per gene for every gene in
data/processed/fly_gene_labels.csv, keyed by gene_id (FlyBase FBgn).

Usage: python 12_build_features.py <project root>
Reads only from data/raw (never edits it). Sources are listed in data/features/README.md.
"""
import sys, gzip, json, re, glob
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else r"F:\Fly Longevity Gene Prediction")
RAW = ROOT / "data" / "raw"
FB = RAW / "flybase"
OUT = ROOT / "data" / "features"
OUT.mkdir(parents=True, exist_ok=True)

labels = pd.read_csv(ROOT / "data" / "processed" / "fly_gene_labels.csv")
labels = labels[labels["protein_coding"] == True].reset_index(drop=True)   # 13,986 protein-coding genes
GENES = labels["gene_id"].tolist()
GENESET = set(GENES)
base = labels[["gene_id", "gene_symbol"]].copy()


def save(df, name):
    df = base.merge(df, on="gene_id", how="left")
    assert len(df) == len(GENES)
    df.to_csv(OUT / name, index=False)
    print(f"{name}: {df.shape[1] - 2} columns")
    return df


def clean(s):
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(s).lower()).strip("_")
    return s[:60]


def fb_table(path, header_prefix="#"):
    """Read a FlyBase precomputed tsv.gz; header is the last line starting with '#'."""
    header, rows = None, []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                if not line.startswith("## Finished"):
                    header = line.lstrip("#").rstrip("\n").split("\t")
                continue
            if line.strip():
                rows.append(line.rstrip("\n").split("\t"))
    n = len(header)
    rows = [r[:n] + [""] * (n - len(r)) for r in rows]
    return pd.DataFrame(rows, columns=header)


# ------------------------------------------------------------------ GO ontology
def read_obo(path):
    terms, cur = {}, None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "[Term]":
                cur = {"parents": set(), "obsolete": False}
            elif line.startswith("[") and line.endswith("]"):
                cur = None
            elif cur is not None and ":" in line:
                k, v = line.split(":", 1)
                v = v.strip()
                if k == "id":
                    terms[v] = cur; cur["id"] = v
                elif k == "name":
                    cur["name"] = v
                elif k == "namespace":
                    cur["ns"] = v
                elif k == "is_a":
                    cur["parents"].add(v.split()[0])
                elif k == "relationship" and v.startswith("part_of"):
                    cur["parents"].add(v.split()[1])
                elif k == "is_obsolete" and v == "true":
                    cur["obsolete"] = True
    return terms


GO = read_obo(FB / "go-basic.obo.gz")
_anc = {}
def ancestors(t):
    if t in _anc:
        return _anc[t]
    out = {t}
    for p in GO.get(t, {}).get("parents", ()):
        out |= ancestors(p)
    _anc[t] = out
    return out

sys.setrecursionlimit(10000)

gaf = pd.read_csv(FB / "gene_association.fb.gz", sep="\t", comment="!", header=None,
                  dtype=str, usecols=[1, 3, 4, 6, 8])
gaf.columns = ["gene_id", "qualifier", "go_id", "evidence", "aspect"]
gaf = gaf[gaf["gene_id"].isin(GENESET) & (gaf["evidence"] != "ND")]
gaf = gaf[~gaf["qualifier"].fillna("").str.contains("NOT")]
EXPERIMENTAL = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP"}

gene_go = defaultdict(set)              # propagated
for g, t in zip(gaf["gene_id"], gaf["go_id"]):
    gene_go[g] |= ancestors(t)

# ------------------------------------------------------------------ UniProt (EBI Proteins API pages)
up_kw = defaultdict(set)
up_loc = defaultdict(set)
up_reviewed = defaultdict(int)
up_n = defaultdict(int)
for p in sorted(glob.glob(str(RAW / "uniprot" / "ebi_proteins_api_pages" / "*.json.gz"))):
    for e in json.loads(gzip.decompress(Path(p).read_bytes())):
        fbs = {x["id"] for x in e.get("dbReferences", []) if x.get("type") == "FlyBase"}
        fbs &= GENESET
        if not fbs:
            continue
        kws = {k["value"] for k in e.get("keywords", [])}
        locs = set()
        for c in e.get("comments", []):
            if c.get("type") == "SUBCELLULAR_LOCATION":
                for l in c.get("locations", []):
                    if "location" in l:
                        locs.add(l["location"]["value"])
        rev = e.get("info", {}).get("type") == "Swiss-Prot"
        for g in fbs:
            up_kw[g] |= kws; up_loc[g] |= locs
            up_reviewed[g] |= int(rev); up_n[g] += 1
print(f"UniProt: {len(up_n):,} label-file genes have at least one UniProt entry")

# ================================================================== GROUP 2: job tags
TECH_KW = {"Reference proteome", "Proteomics identification", "3D-structure", "Alternative splicing",
           "Direct protein sequencing", "Signal", "Transmembrane", "Transmembrane helix", "Membrane",
           "Cytoplasm", "Nucleus", "Mitochondrion", "Secreted", "Cell membrane", "Endoplasmic reticulum",
           "Golgi apparatus", "Lysosome", "Peroxisome", "Cytoskeleton", "Chromosome", "Ribosome",
           "Synapse", "Cell projection", "Cilium", "Endosome", "Lipid droplet", "Mitochondrion inner membrane",
           "Mitochondrion outer membrane", "Cytoplasmic vesicle", "Extracellular matrix", "Disulfide bond",
           "Phosphoprotein", "Glycoprotein", "Acetylation", "Isopeptide bond", "Ubl conjugation",
           "Coiled coil", "Repeat", "Polymorphism", "Reference proteome", "Allergen", "Pharmaceutical"}
kw_count = defaultdict(int)
for g in GENES:
    for k in up_kw.get(g, ()):
        if k not in TECH_KW:
            kw_count[k] += 1
KW_KEEP = sorted(k for k, n in kw_count.items() if n >= 30)

go_count = defaultdict(int)
for g in GENES:
    for t in gene_go.get(g, ()):
        if GO.get(t, {}).get("ns") in ("biological_process", "molecular_function"):
            go_count[t] += 1
# keep informative terms: used by 50..1500 genes; drop terms with the same gene set as a kept child
cand = [t for t, n in go_count.items() if 50 <= n <= 1500 and not GO[t]["obsolete"]]
sets = {t: frozenset(g for g in GENES if t in gene_go.get(g, ())) for t in cand}
seen, GO_KEEP = {}, []
for t in sorted(cand, key=lambda t: (len(sets[t]), t)):
    if sets[t] in seen:
        continue
    seen[sets[t]] = t
    GO_KEEP.append(t)

cols = {"gene_id": GENES,
        "has_any_job_info": [int(bool(up_kw.get(g, set()) - TECH_KW) or any(
            GO.get(t, {}).get("ns") in ("biological_process", "molecular_function") and t not in
            ("GO:0008150", "GO:0003674") for t in gene_go.get(g, ()))) for g in GENES]}
key = []
for k in KW_KEEP:
    c = f"uniprot_tag_{clean(k)}"
    cols[c] = [int(k in up_kw.get(g, ())) for g in GENES]
    key.append((c, "UniProt keyword", k))
for t in sorted(GO_KEEP, key=lambda t: (GO[t]["ns"], GO[t]["name"])):
    pre = "does_" if GO[t]["ns"] == "molecular_function" else "takes_part_in_"
    c = f"{pre}{clean(GO[t]['name'])}"
    if c in cols:
        c = f"{c}_{t.replace(':', '')}"
    cols[c] = [int(t in gene_go.get(g, ())) for g in GENES]
    key.append((c, t, GO[t]["name"]))
save(pd.DataFrame(cols), "features_job_tags.csv.gz")
pd.DataFrame(key, columns=["column", "source_id", "full_name"]).to_csv(
    OUT / "features_job_tags_column_key.csv", index=False)

# ================================================================== GROUP 3: where it lives
LOC = {  # plain name: (GO cellular component ids, UniProt location words)
    "nucleus": (["GO:0005634"], ["nucleus"]),
    "chromosome": (["GO:0005694"], ["chromosome"]),
    "cytoplasm": (["GO:0005737"], ["cytoplasm", "cytosol"]),
    "mitochondria": (["GO:0005739"], ["mitochondri"]),
    "endoplasmic_reticulum": (["GO:0005783"], ["endoplasmic reticulum"]),
    "golgi": (["GO:0005794"], ["golgi"]),
    "lysosome": (["GO:0005764", "GO:0000323"], ["lysosome", "vacuole"]),
    "peroxisome": (["GO:0005777"], ["peroxisome"]),
    "endosome": (["GO:0005768"], ["endosome"]),
    "cell_surface_membrane": (["GO:0005886"], ["cell membrane", "plasma membrane"]),
    "any_membrane": (["GO:0016020"], ["membrane"]),
    "outside_the_cell": (["GO:0005576"], ["secreted", "extracellular"]),
    "cytoskeleton": (["GO:0005856"], ["cytoskeleton"]),
    "ribosome": (["GO:0005840"], ["ribosome"]),
    "synapse": (["GO:0045202"], ["synapse"]),
    "cilium": (["GO:0005929"], ["cilium", "flagellum"]),
    "lipid_droplet": (["GO:0005811"], ["lipid droplet"]),
}
cols = {"gene_id": GENES}
any_loc = np.zeros(len(GENES), int)
for name, (goids, words) in LOC.items():
    v = []
    for g in GENES:
        hit = any(t in gene_go.get(g, ()) for t in goids) or \
              any(w in l.lower() for l in up_loc.get(g, ()) for w in words)
        v.append(int(hit))
    cols[f"lives_in_{name}"] = v
    any_loc |= np.array(v)
cols["location_known"] = any_loc
loc = pd.DataFrame(cols).copy()
loc["number_of_places"] = loc[[c for c in loc.columns if c.startswith("lives_in_") and c != "lives_in_any_membrane"]].sum(1)
save(loc, "features_location.csv")

# ================================================================== GROUP 4: friends (interaction partners)
pi = pd.read_csv(FB / "physical_interactions_mitab_fb_2026_03.tsv.gz", sep="\t", dtype=str,
                 usecols=[0, 1, 8], comment=None)
pi.columns = ["a", "b", "pubs"]
pi = pi[pi["a"].str.startswith("flybase:FBgn") & pi["b"].str.startswith("flybase:FBgn")]
pi["a"] = pi["a"].str.replace("flybase:", ""); pi["b"] = pi["b"].str.replace("flybase:", "")
pi["paper"] = pi["pubs"].str.extract(r"flybase:(FBrf\d+)")
pi = pi[pi["a"] != pi["b"]]
pi[["gene_a", "gene_b"]] = np.sort(pi[["a", "b"]].values, axis=1)
phys = pi.groupby(["gene_a", "gene_b"])["paper"].nunique().reset_index(name="n_papers")
phys["kind"] = "physical"

gi = fb_table(FB / "gene_genetic_interactions_fb_2026_03.tsv.gz")
gi = gi.iloc[:, [1, 3, 5]]; gi.columns = ["a", "b", "paper"]
gi = gi[gi["a"].str.startswith("FBgn") & gi["b"].str.startswith("FBgn") & (gi["a"] != gi["b"])]
gi[["gene_a", "gene_b"]] = np.sort(gi[["a", "b"]].values, axis=1)
gen = gi.groupby(["gene_a", "gene_b"])["paper"].nunique().reset_index(name="n_papers")
gen["kind"] = "genetic"
# STRING v12: predicted + known links, score 0-1000. Kept 400+ (STRING's "medium confidence").
al = pd.read_csv(RAW / "string" / "7227.protein.aliases.v12.0.txt.gz", sep="\t", dtype=str)
al.columns = ["prot", "alias", "source"]
p2g = dict(al.loc[al["source"] == "Ensembl_flybase_gene_id", ["prot", "alias"]].values)
# Text-mining (genes named in the same papers) is dropped: it favours famous genes and can leak lifespan papers.
# Score is rebuilt from the other 6 channels with STRING's own formula (prior 0.041); with all 7 channels
# this reproduces STRING's combined_score exactly (checked: median difference 0).
st = pd.read_csv(RAW / "string" / "7227.protein.links.detailed.v12.0.txt.gz", sep=" ")
PRIOR = 0.041
keep = ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database"]
miss = np.ones(len(st))
for c in keep:
    miss *= 1 - ((st[c] / 1000 - PRIOR) / (1 - PRIOR)).clip(lower=0)
sc = 1 - miss
st["combined_score"] = np.where(st[keep].sum(axis=1) > 0, ((sc + PRIOR * (1 - sc)) * 1000).round(), 0)
st = st[st["combined_score"] >= 400]
st["a"] = st["protein1"].map(p2g); st["b"] = st["protein2"].map(p2g)
st = st.dropna(subset=["a", "b"]); st = st[st["a"] != st["b"]]
st[["gene_a", "gene_b"]] = np.sort(st[["a", "b"]].values, axis=1)
string = st.groupby(["gene_a", "gene_b"])["combined_score"].max().reset_index(name="string_score")
string["kind"] = "string"
string_hi = string[string["string_score"] >= 700]
edges = pd.concat([phys, gen, string], ignore_index=True)
edges.to_csv(OUT / "friends_edge_list.csv", index=False)
print(f"friends_edge_list.csv: {len(edges):,} gene pairs")

lab = dict(zip(labels["gene_id"], labels["label"]))
def partner_table(e, kind):
    both = pd.concat([e[["gene_a", "gene_b"]].set_axis(["g", "p"], axis=1),
                      e[["gene_b", "gene_a"]].set_axis(["g", "p"], axis=1)]).drop_duplicates()
    both["plab"] = both["p"].map(lab)
    out = both.groupby("g").agg(n=("p", "nunique"))
    for L in ("absolute_yes", "yes"):
        out[L] = both[both["plab"] == L].groupby("g")["p"].nunique()
    out = out.fillna(0).astype(int)
    out.columns = [f"{kind}_partners", f"{kind}_partners_labelled_absolute_yes", f"{kind}_partners_labelled_yes"]
    return out
fr = (partner_table(phys, "physical").join(partner_table(gen, "genetic"), how="outer")
      .join(partner_table(string_hi, "string_high_confidence"), how="outer")
      .join(partner_table(string, "string_medium_confidence")[["string_medium_confidence_partners"]], how="outer")
      .fillna(0).astype(int))
fr = fr.reset_index().rename(columns={"g": "gene_id"})
fr = base[["gene_id"]].merge(fr, on="gene_id", how="left").fillna(0)
for c in fr.columns[1:]:
    fr[c] = fr[c].astype(int)
save(fr, "features_friends.csv")

# ================================================================== GROUP 5: fame counters (bias checks only)
ep = fb_table(FB / "entity_publication_fb_2026_03.tsv.gz")
ep.columns = ["entity_id", "entity_name", "fbrf", "pmid"]
ep = ep[ep["entity_id"].isin(GENESET)]
fame = ep.groupby("entity_id").agg(papers_mentioning_gene=("fbrf", "nunique"),
                                   pubmed_papers_mentioning_gene=("pmid", "nunique")).reset_index()
fame = fame.rename(columns={"entity_id": "gene_id"})
go_n = gaf.groupby("gene_id").agg(go_annotations=("go_id", "size"))
go_exp = gaf[gaf["evidence"].isin(EXPERIMENTAL)].groupby("gene_id").size().rename("go_annotations_from_experiments")
alle = fb_table(FB / "dmel_classical_and_insertion_allele_descriptions_fb_2026_03.tsv.gz")
alleles = alle.groupby(alle.columns[3])[alle.columns[1]].nunique().rename("alleles_made")
fame = (base[["gene_id", "gene_symbol"]].merge(fame, on="gene_id", how="left")
        .merge(go_n, left_on="gene_id", right_index=True, how="left")
        .merge(go_exp, left_on="gene_id", right_index=True, how="left")
        .merge(alleles, left_on="gene_id", right_index=True, how="left"))
fame["interaction_papers"] = fame["gene_id"].map(
    pd.concat([pi[["a", "paper"]].set_axis(["g", "p"], axis=1), pi[["b", "paper"]].set_axis(["g", "p"], axis=1)])
    .groupby("g")["p"].nunique())
fame["has_real_name"] = (~fame["gene_symbol"].str.match(r"^(CG|CR)\d+$")).astype(int)
fame["has_reviewed_uniprot_entry"] = fame["gene_id"].map(lambda g: up_reviewed.get(g, 0))
fame = fame.drop(columns="gene_symbol").fillna(0)
for c in fame.columns[1:]:
    fame[c] = fame[c].astype(int)
save(fame, "features_fame.csv")

# ================================================================== GROUP 6: body map
ht = fb_table(FB / "high-throughput_gene_expression_fb_2026_03.tsv.gz")
ht.columns = ["section", "ds_id", "ds_name", "sample_id", "sample", "gene_id", "sym", "unit", "value"]
fa = ht[(ht["section"] == "FlyAtlas2 Anatomy RNA-Seq") & ht["sample"].str.contains("_Adult_")
        & ht["gene_id"].isin(GENESET)].copy()
fa["value"] = pd.to_numeric(fa["value"], errors="coerce")
fa["col"] = fa["sample"].str.replace("RNA-Seq_Profile_FlyAtlas2_Adult_", "").map(clean)
fam = fa.pivot_table(index="gene_id", columns="col", values="value", aggfunc="mean")
tissue_cols = [c for c in fam.columns if not c.endswith("_whole")]
logv = np.log2(fam[tissue_cols] + 1)
mx = logv.max(1)
tau = ((1 - logv.div(mx.replace(0, np.nan), axis=0)).sum(1) / (len(tissue_cols) - 1))
body = np.log2(fam + 1).round(3)
body.columns = [f"activity_{c}" for c in body.columns]
body["tissue_specificity"] = tau.round(3)
body["busiest_tissue"] = logv.idxmax(1).where(mx > 0)
body["tissues_where_active"] = (fam[tissue_cols] >= 2).sum(1)

rp = fb_table(FB / "gene_rpkm_matrix_fb_2026_03.tsv.gz").set_index("gene_primary_id")
rp = rp[rp.index.isin(GENESET)]
def col(name):
    return pd.to_numeric(rp[[c for c in rp.columns if c.startswith(name + "_(")][0]], errors="coerce")
AGE = {
    "age_change_whole_female_day1_to_day30": ("mE_mRNA_AdF_Ecl_1days", "mE_mRNA_AdF_Ecl_30days"),
    "age_change_whole_male_day1_to_day30": ("mE_mRNA_AdM_Ecl_1days", "mE_mRNA_AdM_Ecl_30days"),
    "age_change_head_mated_female_day4_to_day20": ("mE_mRNA_A_MateF_4d_head", "mE_mRNA_A_MateF_20d_head"),
    "age_change_head_virgin_female_day4_to_day20": ("mE_mRNA_A_VirF_4d_head", "mE_mRNA_A_VirF_20d_head"),
    "age_change_head_male_day4_to_day20": ("mE_mRNA_A_MateM_4d_head", "mE_mRNA_A_MateM_20d_head"),
    "age_change_gut_day1_to_day20": ("mE_mRNA_A_1d_dig_sys", "mE_mRNA_A_20d_dig_sys"),
    "age_change_body_wall_day1_to_day20": ("mE_mRNA_A_1d_carcass", "mE_mRNA_A_20d_carcass"),
}
age = pd.DataFrame(index=rp.index)
for k, (young, old) in AGE.items():
    age[k] = (np.log2(col(old) + 1) - np.log2(col(young) + 1)).round(3)

fca = fb_table(FB / "FlyCellAtlas_slimmed_gene_expression_fb_2026_03.tsv.gz").set_index("gene_id")
fca = fca[fca.index.isin(GENESET)].drop(columns=["gene_Symbol"], errors="ignore")
fc = pd.DataFrame(index=fca.index)
for c in fca.columns:
    parts = fca[c].str.extract(r"^\s*([\d.]+):([\d.]+)%")
    fc[f"cell_type_{clean(c)}_percent_cells"] = pd.to_numeric(parts[1], errors="coerce")
body = body.join(age, how="outer").join(fc, how="outer")
body.index.name = "gene_id"
save(body.reset_index(), "features_body_map.csv")

# ================================================================== GROUP 7: cousins (orthologues)
hu = fb_table(FB / "dmel_human_orthologs_disease_fb_2026_03.tsv.gz")
hu = hu[hu["Dmel_gene_ID"].isin(GENESET)]
hu["DIOPT_score"] = pd.to_numeric(hu["DIOPT_score"], errors="coerce")
hinfo = pd.read_csv(RAW / "ncbi" / "Homo_sapiens.gene_info.gz", sep="\t", dtype=str)
hgnc2gid = {}
for gid, x in zip(hinfo["GeneID"], hinfo["dbXrefs"]):
    m = re.search(r"HGNC:HGNC:(\d+)", x or "")
    if m:
        hgnc2gid["HGNC:" + m.group(1)] = gid
hu["human_geneid"] = hu["Human_gene_HGNC_ID"].map(hgnc2gid)
orth = pd.read_csv(RAW / "ncbi" / "gene_orthologs.gz", sep="\t", dtype=str)
hm = orth[(orth["#tax_id"] == "9606") & (orth["Other_tax_id"] == "10090")]
h2m = dict(zip(hm["GeneID"], hm["Other_GeneID"]))
minfo = pd.read_csv(RAW / "ncbi" / "Mus_musculus.gene_info.gz", sep="\t", dtype=str)
hu["mouse_geneid"] = hu["human_geneid"].map(h2m)

exps = pd.read_csv(ROOT / "data" / "processed" / "all_experiments_plus_new_papers.csv", dtype=str)

g = hu.groupby("Dmel_gene_ID")
cous = pd.DataFrame({
    "human_cousins": g["Human_gene_HGNC_ID"].nunique(),
    "best_human_match_score": g["DIOPT_score"].max(),
    "human_cousins_linked_to_disease": g.apply(lambda d: d.loc[d["OMIM_Phenotype_IDs"].fillna("") != "",
                                                                 "Human_gene_HGNC_ID"].nunique()),
})
para = fb_table(FB / "dmel_paralogs_fb_2026_03.tsv.gz")
para = para[para.iloc[:, 0].isin(GENESET)]
cous = cous.join(para.groupby(para.columns[0])[para.columns[5]].nunique().rename("fly_paralogs"), how="outer")
cous.index.name = "gene_id"
cous = cous.reset_index()
cous = base[["gene_id"]].merge(cous, on="gene_id", how="left")
# Alliance of Genome Resources orthology (fly <-> mouse, worm, yeast), plus our lifespan table for those species
alli = pd.read_csv(RAW / "alliance" / "ORTHOLOGY-ALLIANCE_COMBINED.tsv.gz", sep="\t", comment="#", dtype=str)
fwd = alli[alli["Gene1SpeciesTaxonID"] == "NCBITaxon:7227"][["Gene1ID", "Gene2SpeciesTaxonID", "Gene2Symbol"]]
rev = alli[alli["Gene2SpeciesTaxonID"] == "NCBITaxon:7227"][["Gene2ID", "Gene1SpeciesTaxonID", "Gene1Symbol"]]
fwd.columns = rev.columns = ["fly", "taxon", "other_symbol"]
fo = pd.concat([fwd, rev]).drop_duplicates()
fo["fly"] = fo["fly"].str.replace("FB:", "")
SPECIES = {"mouse": ("NCBITaxon:10090", "Mus musculus"), "worm": ("NCBITaxon:6239", "Caenorhabditis elegans"),
           "yeast": ("NCBITaxon:559292", "Saccharomyces cerevisiae")}
for sp, (tax, name) in SPECIES.items():
    o = fo[fo["taxon"] == tax]
    rows = exps[exps["species"] == name]
    syms = set(rows["gene_symbol_source"].dropna().str.lower()) | set(rows["gene_symbol_current"].dropna().str.lower())
    changed = rows[rows["lifespan_direction"].isin(["increase", "decrease", "mixed"])]
    syms_changed = set(changed["gene_symbol_source"].dropna().str.lower()) | set(changed["gene_symbol_current"].dropna().str.lower())
    og = o.groupby("fly")["other_symbol"]
    cous[f"{sp}_cousins"] = cous["gene_id"].map(og.nunique())
    cous[f"{sp}_cousin_tested_for_lifespan"] = cous["gene_id"].map(og.apply(lambda s: int(bool(set(s.str.lower()) & syms))))
    cous[f"{sp}_cousin_changes_lifespan"] = cous["gene_id"].map(og.apply(lambda s: int(bool(set(s.str.lower()) & syms_changed))))
for c in [c for c in cous.columns if c not in ("gene_id", "best_human_match_score")]:
    cous[c] = cous[c].fillna(0).astype(int)
cous["has_human_cousin"] = (cous["human_cousins"] > 0).astype(int)
save(cous, "features_cousins.csv")
print("done")
