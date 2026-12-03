"""Build one row per fly gene with a lifespan label.

Input : processed/all_experiments_plus_new_papers.csv (fly rows only)
        raw/flybase/fbgn_annotation_ID_fb_2026_03.tsv.gz (gene list)
Output: processed/fly_gene_labels.csv

Labels
  absolute_yes : at least one significant lifespan INCREASE
  yes          : significant DECREASE(s) only
  no           : no-effect in both sexes in a strong two-sex paper, and never a significant effect anywhere
  unknown      : everything else (untested, or only weak / one-sex / unclear results)

What counts as a significant effect: lifespan_direction is increase/decrease AND
'significant' starts with 'yes'. Not counted: borderline, not reported (SynergyAge),
inconsistent, one driver only, RU486 confounded, missing.
Rows that never make a gene yes:
  - evidence_strength == weak (Magwire 2010 screen, 10 flies/sex)
  - Nakayama 2014 (5-day survival screen of toxic lines, not a lifespan test)
"""
import gzip, sys
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else r'F:\Fly Longevity Gene Prediction\data'
d = pd.read_csv(f"{root}/processed/all_experiments_plus_new_papers.csv", low_memory=False)
f = d[(d.species == "Drosophila melanogaster") & d.fbgn.notna()].copy()

# ---- full gene list from FlyBase
rows = []
with gzip.open(f"{root}/raw/flybase/fbgn_annotation_ID_fb_2026_03.tsv.gz", "rt", encoding='utf-8') as fh:
    for line in fh:
        if line.startswith("#") or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        if p[1] != "Dmel":
            continue
        rows.append((p[2], p[0], p[4], p[3]))
genes = pd.DataFrame(rows, columns=["gene_id", "gene_symbol", "annotation_id", "old_ids"])
genes["protein_coding"] = genes.annotation_id.str.startswith("CG")

# map old (secondary) FBgn ids in experiments to current ones
sec = {}
for g, s in zip(genes.gene_id, genes.old_ids):
    for x in str(s).split(","):
        if x.startswith("FBgn"):
            sec[x] = g
f["gene_id"] = f.fbgn.map(lambda x: x if x in set(genes.gene_id) else sec.get(x, x))

sig = f.significant.fillna("").str.startswith("yes")
eff = f.lifespan_direction.isin(["increase", "decrease"]) & sig
f["effect"] = eff
f["counts_for_yes"] = eff & (f.evidence_strength != "weak") & (f.source != "Nakayama2014_Aigaki")

# strong two-sex negatives: within one strong paper, only no-change, seen in males and females
neg = set()
for (g, s), x in f[f.evidence_strength == "strong"].groupby(["gene_id", "source"]):
    if set(x.lifespan_direction) == {"no_change"} and {"male", "female"} <= set(x.sex):
        neg.add(g)

OFF = {"RNAi_knockdown", "loss_of_function", "mutation_unspecified", "dominant_negative", "chromosomal_aberration"}
ON = {"overexpression", "gain_of_function"}
def how(types):
    t = set(types)
    on, off = bool(t & ON), bool(t & OFF)
    return "both" if on and off else "switch on" if on else "switch off" if off else ""

RANK = ["strong", "database", "medium", "one_sex_only", "weak"]
def best(s):
    s = set(s.dropna())
    return next((r for r in RANK if r in s), "")

out = []
for g, x in f.groupby("gene_id"):
    y = x[x.counts_for_yes]
    inc, dec = y[y.lifespan_direction == "increase"], y[y.lifespan_direction == "decrease"]
    if len(inc):
        label = "absolute_yes"
    elif len(dec):
        label = "yes"
    elif g in neg:
        label = "no"
    else:
        label = "unknown"
    direction = "both" if len(inc) and len(dec) else "extends" if len(inc) else "shortens" if len(dec) else ""
    support = y if len(y) else x
    weak_eff = x[x.effect & ~x.counts_for_yes]
    out.append(dict(
        gene_id=g,
        label=label,
        direction=direction,
        n_experiments=len(x),
        n_significant_effect=len(y),
        n_no_change=int((x.lifespan_direction == "no_change").sum()),
        evidence_strength=best(support.evidence_strength),
        extended_by=how(inc.intervention_type),
        shortened_by=how(dec.intervention_type),
        strong_negative_but_effect_elsewhere=(g in neg and label in ("yes", "absolute_yes")),
        effect_only_in_excluded_screens=(label in ("unknown", "no") and len(weak_eff) > 0),
        sources=";".join(sorted(set(x.source))),
        _sym=x.gene_symbol_current.dropna().iloc[0] if x.gene_symbol_current.notna().any() else "",
    ))
lab = pd.DataFrame(out)

t = genes[["gene_id", "gene_symbol", "protein_coding"]].merge(lab, on="gene_id", how="outer")
t["gene_symbol"] = t.gene_symbol.fillna(t._sym)
t = t.drop(columns="_sym")
t["tested"] = t.label.notna()
t["label"] = t.label.fillna("unknown")
for c in ["n_experiments", "n_significant_effect", "n_no_change"]:
    t[c] = t[c].fillna(0).astype(int)
for c in ["strong_negative_but_effect_elsewhere", "effect_only_in_excluded_screens"]:
    t[c] = t[c].fillna(False).astype(bool)
t["protein_coding"] = t.protein_coding.fillna(False).astype(bool)
# keep: all protein-coding genes + any tested gene
t = t[t.protein_coding | t.tested]
order = {"absolute_yes": 0, "yes": 1, "no": 2, "unknown": 3}
t = t.sort_values(["label", "n_significant_effect"], key=lambda s: s.map(order) if s.name == "label" else -s)
cols = ["gene_id", "gene_symbol", "label", "direction", "n_experiments", "n_significant_effect", "n_no_change",
        "evidence_strength", "extended_by", "shortened_by", "tested", "protein_coding",
        "strong_negative_but_effect_elsewhere", "effect_only_in_excluded_screens", "sources"]
t[cols].to_csv(f"{root}/processed/fly_gene_labels.csv", index=False)

# ---- report
print("strong negative candidates:", len(neg))
print(t.label.value_counts())
print(pd.crosstab(t.label, t.protein_coding))
print("tested genes:", t.tested.sum(), " not in FlyBase list:", (~t.gene_id.isin(genes.gene_id)).sum())
print("conflicts:", t[t.strong_negative_but_effect_elsewhere].gene_symbol.tolist())
print("no:", t[t.label == "no"].gene_symbol.tolist())
print("effect only in weak/Nakayama:", t.effect_only_in_excluded_screens.sum())
print(t[t.label.isin(["absolute_yes", "yes"])].direction.value_counts())
print(t[t.label == "absolute_yes"].extended_by.value_counts())
print(t[t.tested & (t.label == "unknown")].sources.str.contains("Magwire").sum(), "tested-unknown touch Magwire")
