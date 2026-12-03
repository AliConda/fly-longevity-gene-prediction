"""
Group 1 features: protein AI summary (ESM-2 embeddings) for every fly protein-coding gene.

Run on the Dell (from a terminal, any folder):
    python "F:\\Fly Longevity Gene Prediction\\data\\scripts\\10_make_protein_ai_features.py" "F:\\Fly Longevity Gene Prediction"

What it does:
  1. Downloads all fly proteins from UniProt (once) into data\\raw\\uniprot\\
  2. Picks one protein per gene (reviewed entry first, then the longest)
  3. Runs each through ESM-2 (650M model) on the GPU, averages to 1,280 numbers per gene
  4. Writes data\\features\\features_protein_ai.csv  (one row per gene, keyed by gene_id = FBgn)

Needs:  pip install torch transformers pandas requests tqdm
        (torch with CUDA: see https://pytorch.org/get-started/locally/)
Time:   roughly 30-90 min on a laptop RTX GPU. Safe to stop and re-run: it resumes.
"""
import sys, os, io, gzip, json, glob
from pathlib import Path

import pandas as pd
import requests
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else r"F:\Fly Longevity Gene Prediction")
RAW = ROOT / "data" / "raw" / "uniprot"
FEAT = ROOT / "data" / "features"
RAW.mkdir(parents=True, exist_ok=True)
FEAT.mkdir(parents=True, exist_ok=True)

PROTEOME_TSV = RAW / "fly_proteome_UP000000803.tsv"
OUT = FEAT / "features_protein_ai.csv"
PARTIAL = FEAT / "features_protein_ai.partial.csv"
MODEL = "facebook/esm2_t33_650M_UR50D"
MAX_LEN = 1022   # ESM-2 limit; longer proteins are cut into windows and averaged

# ---- 1. download fly proteome from UniProt (once) ----
if not PROTEOME_TSV.exists():
    print("Downloading fly proteins from UniProt...")
    url = ("https://rest.uniprot.org/uniprotkb/stream?format=tsv"
           "&query=proteome:UP000000803"
           "&fields=accession,reviewed,xref_flybase,gene_primary,length,sequence")
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    PROTEOME_TSV.write_text(r.text, encoding="utf-8")
df = pd.read_csv(PROTEOME_TSV, sep="\t")
df.columns = ["accession", "reviewed", "flybase", "gene_symbol", "length", "sequence"]

# ---- 2. one protein per gene ----
df = df.dropna(subset=["flybase", "sequence"])
df["gene_id"] = df["flybase"].str.split(";")          # a protein can list several genes: keep them all
df = df.explode("gene_id")
df["gene_id"] = df["gene_id"].str.strip()
df = df[df["gene_id"].str.startswith("FBgn", na=False)]
# top-up: genes with no protein in the reference proteome file, taken from the full UniProt
# download in data\raw\uniprot\ebi_proteins_api_pages (made by 11_download_uniprot_pages.py)
have = set(df["gene_id"])
extra = []
for p in sorted(glob.glob(str(RAW / "ebi_proteins_api_pages" / "*.json.gz"))):
    for e in json.loads(gzip.decompress(Path(p).read_bytes())):
        seq = e.get("sequence", {}).get("sequence")
        if not seq:
            continue
        rev = "reviewed" if e.get("info", {}).get("type") == "Swiss-Prot" else "unreviewed"
        for x in e.get("dbReferences", []):
            if x.get("type") == "FlyBase" and x["id"] not in have:
                extra.append({"accession": e["accession"], "reviewed": rev, "gene_id": x["id"],
                              "length": len(seq), "sequence": seq})
if extra:
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    print(f"Top-up: {len({r['gene_id'] for r in extra}):,} extra genes from the full UniProt download")
df["is_reviewed"] = (df["reviewed"] == "reviewed").astype(int)
df = (df.sort_values(["gene_id", "is_reviewed", "length"], ascending=[True, False, False])
        .drop_duplicates("gene_id"))
print(f"{len(df):,} genes with a protein sequence")

done = set()
if OUT.exists() and not PARTIAL.exists():          # finished before: carry on from the finished file
    os.replace(OUT, PARTIAL)
if PARTIAL.exists():
    done = set(pd.read_csv(PARTIAL, usecols=["gene_id"])["gene_id"])
    print(f"Resuming: {len(done):,} already done")
todo = df[~df["gene_id"].isin(done)]

# ---- 3. ESM-2 embeddings ----
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no GPU found, this will be very slow.")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL).to(device).eval()
if device == "cuda":
    model = model.half()

@torch.no_grad()
def embed(seq):
    windows = [seq[i:i + MAX_LEN] for i in range(0, len(seq), MAX_LEN)]
    vecs, weights = [], []
    for w in windows:
        t = tok(w, return_tensors="pt").to(device)
        h = model(**t).last_hidden_state[0, 1:-1]        # drop start/end tokens
        vecs.append(h.float().mean(0).cpu())
        weights.append(len(w))
    weights = torch.tensor(weights, dtype=torch.float32)
    return (torch.stack(vecs) * weights[:, None]).sum(0) / weights.sum()

buf = []
write_header = not PARTIAL.exists()
for gid, seq in tqdm(zip(todo["gene_id"], todo["sequence"]), total=len(todo)):
    v = embed(seq).numpy()
    buf.append([gid] + v.tolist())
    if len(buf) >= 200:
        pd.DataFrame(buf, columns=["gene_id"] + [f"protein_ai_{i+1}" for i in range(len(v))]) \
          .to_csv(PARTIAL, mode="a", header=write_header, index=False)
        write_header, buf = False, []
if buf:
    pd.DataFrame(buf, columns=["gene_id"] + [f"protein_ai_{i+1}" for i in range(len(buf[0]) - 1)]) \
      .to_csv(PARTIAL, mode="a", header=write_header, index=False)

# ---- 4. final file ----
if PARTIAL.exists():
    os.replace(PARTIAL, OUT)
print(f"Done: {OUT}")
