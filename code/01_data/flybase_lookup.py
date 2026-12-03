"""Helper for the 04a-04c paper scripts: FlyBase gene name -> (FBgn, current symbol), release FB2026_03.

Lookup order: current symbol, then annotation ID (CG number), then synonym. Not run on its own.
"""
import gzip
from pathlib import Path


def load(root: Path):
    fb = root / "data" / "raw" / "flybase"
    cur, cg, syn, symbol_of = {}, {}, {}, {}
    for line in gzip.open(fb / "fbgn_annotation_ID_fb_2026_03.tsv.gz", "rt", encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        if p[1] != "Dmel":
            continue
        symbol_of[p[2]] = p[0]                     # FBgn -> current symbol
        for a in [p[4]] + [x for x in p[5].split(",") if x]:
            cg.setdefault(a, p[2])                 # CG number -> FBgn
    for line in gzip.open(fb / "fb_synonym_fb_2026_03.tsv.gz", "rt", encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        x = line.rstrip("\n").split("\t")
        if len(x) < 6 or x[1] != "Dmel" or not x[0].startswith("FBgn"):
            continue
        cur[x[2]] = (x[0], x[2])
        for s in x[5].split("|"):
            if s:
                syn.setdefault(s, (x[0], x[2]))

    def find(name):
        if name in cur:
            return cur[name]
        if name in cg:
            return cg[name], symbol_of[cg[name]]
        if name in syn:
            return syn[name]
        return "", ""
    return find


def what_we_had(root: Path):
    """FBgn -> ('yes', status) if the gene is already in fly_genes_one_row_each.csv, else ('no', '')."""
    import pandas as pd
    t = pd.read_csv(root / "data" / "processed" / "fly_genes_one_row_each.csv", dtype=str, keep_default_na=False)
    status = dict(zip(t.fbgn, t.status))
    return lambda fbgn: ("yes", status[fbgn]) if fbgn in status else ("no", "")
