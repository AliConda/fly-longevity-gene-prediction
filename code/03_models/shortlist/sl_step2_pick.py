"""
SHORTLIST, STEP 2: pick about 20 candidates for Augie's lab, WITHIN fame bands.

Why within bands: every model leans towards well-studied genes. Picking the top of each band
gives a mix of well-known and less-known genes, and uses the part of the score that beats fame.
Bands 1-2 are left out: no model beats chance there (only 20 known hits in those bands).

Rules, in order:
  - unknown genes only
  - all three models must rank the gene in the top 10% of its fold (min_pct >= 0.90)
  - at most one gene per protein family (relatives would test the same idea twice)
  - take the best avg_pct per band: band 5 -> 8 genes, band 4 -> 8, band 3 -> 4
  - also list the next 5 per band as reserves
Warning flags are printed, not used to drop genes: we look at them together.
Genes in shortlist\\data\\known_from_literature.csv are left out (already shown to change fly lifespan).

Run in Jupyter after step 1:
    %run "F:/Fly Longevity Gene Prediction/Experiments/shortlist/code/sl_step2_pick.py"
"""
from pathlib import Path
import pandas as pd

EXPERIMENTS = Path(r"F:\Fly Longevity Gene Prediction") / "Experiments"
RESULTS = EXPERIMENTS / "shortlist" / "results"

PICKS   = {5: 8, 4: 8, 3: 4}     # genes per fame band
RESERVE = 5
MIN_EACH = 0.90                   # every model must put the gene in its top 10%

u = pd.read_csv(RESULTS / "unknown_genes_ranked.csv", index_col=0)
# genes the literature check found are ALREADY known lifespan genes (our labels missed them)
known = pd.read_csv(EXPERIMENTS / "shortlist" / "data" / "known_from_literature.csv")
print("Left out, already known from the literature:", ", ".join(known.gene_symbol))
u = u[~u.index.isin(known.gene_id)]
print(f"Unknown genes: {len(u):,}.  Ranked top 10% by all three models: {(u.min_pct >= MIN_EACH).sum():,}")

used_families = set()
rows = []
for band, n in PICKS.items():
    pool = u[(u.fame_band == band) & (u.min_pct >= MIN_EACH)]
    taken = 0
    for gene_id, r in pool.iterrows():
        if r.family_id in used_families:
            continue
        status = "shortlist" if taken < n else "reserve"
        rows.append({"gene_id": gene_id, "status": status, **r.to_dict()})
        used_families.add(r.family_id)
        taken += 1
        if taken >= n + RESERVE:
            break
    print(f"band {band}: {len(pool):,} genes pass the top-10% rule; took {min(taken, n)} + {max(taken - n, 0)} reserves")

pick = pd.DataFrame(rows).set_index("gene_id")
flags = ["in_a_screen_without_clear_effect", "worm_cousin_changes_lifespan",
         "yeast_cousin_changes_lifespan", "mouse_cousin_changes_lifespan", "human_cousin_linked_to_disease"]
show = ["status", "fame_band", "gene_symbol", "papers", "rank_among_unknown", "avg_pct", "min_pct", "family_size"] + flags
pick[show].to_csv(RESULTS / "shortlist_for_augie.csv")

pd.set_option("display.width", 250)
for st in ["shortlist", "reserve"]:
    print(f"\n=== {st.upper()} ===")
    print(pick[pick.status == st][show[1:]].round(3).to_string())
print("\nSaved results\\shortlist_for_augie.csv")
print("Next: check each shortlisted gene against the literature (already tested in flies? fly lines available?).")
