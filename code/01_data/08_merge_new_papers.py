"""Merge the hand-read screen papers into the all_experiments.csv layout.

Reads  processed/all_experiments.csv (NOT modified) + the per-paper files.
Writes processed/all_experiments_plus_new_papers.csv
       processed/merge_new_papers_skipped_duplicates.csv
       processed/merge_new_papers_unmatched_genes.csv

Rules (agreed with Amir 2026-11-27):
* genes matched by FlyBase gene ID (FBgn), checked against FlyBase FB2026_03;
  retired IDs are moved to the current one; missing IDs looked up by symbol/synonym.
* a new row is skipped if all_experiments already has the same gene (FBgn) from the
  same paper (same PubMed ID, or same source name when the paper has no PubMed ID).
* evidence_strength: database (GenAge/SynergyAge/FlyBase rows), strong, medium, weak,
  one_sex_only (paper tested this gene in one sex only).

Usage: python3 08_merge_new_papers.py <data dir>
"""
import gzip, sys
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else r'F:\Fly Longevity Gene Prediction\data'
P = f'{D}/processed'
FB = f'{D}/raw/flybase'

# ---------- FlyBase ID tables ----------
primary, secondary, sym2fb, syn2fb = set(), {}, {}, {}
with gzip.open(f'{FB}/fbgn_annotation_ID_fb_2026_03.tsv.gz', 'rt', encoding='utf-8') as fh:
    for line in fh:
        if line.startswith('#') or not line.strip():
            continue
        c = line.rstrip('\n').split('\t')
        if c[1] != 'Dmel':
            continue
        primary.add(c[2])
        for a in filter(None, [c[4]] + c[5].split(',')):
            sym2fb.setdefault(a, set()).add(c[2])  # CG annotation IDs (current + old)
        for s in filter(None, c[3].split(',')):
            secondary.setdefault(s, set()).add(c[2])
with gzip.open(f'{FB}/fb_synonym_fb_2026_03.tsv.gz', 'rt', encoding='utf-8') as fh:
    for line in fh:
        if line.startswith('#') or not line.strip():
            continue
        c = line.rstrip('\n').split('\t')
        if not c[0].startswith('FBgn') or c[1] != 'Dmel':
            continue
        primary.add(c[0])  # every current Dmel gene ID, incl. ones without an annotation ID
        sym2fb.setdefault(c[2], set()).add(c[0])
        for s in filter(None, (c[5] if len(c) > 5 else '').split('|')):
            syn2fb.setdefault(s, set()).add(c[0])
fb2sym = {next(iter(v)): k for k, v in sym2fb.items() if len(v) == 1}


def resolve(fbgn, symbol):
    """-> (fbgn or None, how)"""
    fbgn = (fbgn or '').strip()
    if fbgn in primary:
        return fbgn, 'ok'
    if fbgn in secondary and len(secondary[fbgn]) == 1:
        return next(iter(secondary[fbgn])), 'retired_id_updated'
    symbol = (symbol or '').strip()
    for table, how in ((sym2fb, 'symbol'), (syn2fb, 'synonym')):
        hit = table.get(symbol, set()) & primary
        if len(hit) == 1:
            return next(iter(hit)), how
    return None, 'unmatched'


COLS = list(pd.read_csv(f'{P}/all_experiments.csv', nrows=0).columns)
FLY = 'Drosophila melanogaster'
new = []

# ---------- files already in the all_experiments layout ----------
for f in ['new_negatives_from_papers.csv', 'parker2020_rnai_lifespan_results.csv',
          'paik_copeland_ren_lifespan_results.csv']:
    d = pd.read_csv(f'{P}/{f}', dtype=str, keep_default_na=False)
    d['_file'] = f
    new.append(d)

PMID = {'Parker2020_G3': '31969430', 'Marques2026_eLife': '42550595',
        'Durham2014_NatCommun': '25000897', 'Tsou2012_PLoSOne': '22937016',
        'Magwire2010_PLoSGenet': '20686652', 'Murali2024_LancasterPhD': ''}
REF = {'Durham2014_NatCommun': 'Durham MF et al. (2014) Nat Commun 5:4338',
       'Murali2024_LancasterPhD': 'Murali (2024) PhD thesis, Lancaster University (eprints.lancs.ac.uk/id/eprint/227064)',
       'Tsou2012_PLoSOne': 'Tsou WL et al. (2012) PLoS One 7:e43112 (PMC3427330)',
       'Magwire2010_PLoSGenet': 'Magwire MM et al. (2010) PLoS Genet 6:e1001037 (PMC2912381)'}


def row(**k):
    r = {c: '' for c in COLS}
    r.update(species=FLY, n_genes_manipulated='1', label_class='screen_tested')
    r.update({a: ('' if b is None else str(b)) for a, b in k.items()})
    return r


# ---------- Durham 2014 + Murali 2024 (one row per gene) ----------
d = pd.read_csv(f'{P}/durham2014_murali2024_gene_verdicts.csv', dtype=str, keep_default_na=False)
DIR = {'decrease': ('decrease', 'yes'), 'no_effect': ('no_change', 'no'),
       'inconsistent': ('mixed', 'inconsistent between lines/drivers'),
       'decrease_one_driver': ('mixed', 'decrease with one driver only'),
       'unreliable': ('not_assessable', 'confounded by RU486')}
rows = []
for _, r in d.iterrows():
    direction, sig = DIR[r.verdict]
    oe = r.detail.lower().startswith('overexpression')
    rows.append(row(source=r.paper, source_record_id=f'{r.gene_in_paper}|{r.sex}',
                    gene_symbol_source=r.gene_in_paper, fbgn=r.fbgn,
                    intervention_type='overexpression' if oe else 'RNAi_knockdown',
                    intervention_detail=r.intervention, lifespan_direction=direction,
                    significant=sig, sex=r.sex.split(' ')[0],
                    tissue_or_driver='ubiquitous (tubulin-GAL4)' if r.paper.startswith('Durham') else 'ubiquitous (da-GS / Act-GS)',
                    adult_specific='no' if r.paper.startswith('Durham') else 'yes',
                    evidence_text=r.detail, pmid=PMID[r.paper], reference=REF[r.paper]))

# ---------- Tsou 2012 DUB RNAi ----------
d = pd.read_csv(f'{P}/tsou2012_dub_rnai_gene_verdicts.csv', dtype=str, keep_default_na=False)
for _, r in d.iterrows():
    ok = r.verdict == 'no_effect'
    rows.append(row(source='Tsou2012_PLoSOne', source_record_id=r.gene, gene_symbol_source=r.gene,
                    fbgn=r.fbgn, intervention_type='RNAi_knockdown',
                    intervention_detail=f'ubiquitous RNAi (sqh-GAL4); lines and qPCR knockdown: {r.rnai_lines_and_knockdown}',
                    lifespan_direction='no_change' if ok else 'not_assessable',
                    significant='no (no survival statistics)' if ok else '',
                    sex='both (not split)', tissue_or_driver='ubiquitous (sqh-GAL4)', adult_specific='no',
                    evidence_text='No lifespan phenotype over 40+ days (Fig S3 image)' if ok else 'RNAi gave no knockdown; not a valid test',
                    pmid=PMID['Tsou2012_PLoSOne'], reference=REF['Tsou2012_PLoSOne']))

# ---------- Magwire 2010 P-element lines (one row per line x sex x candidate gene) ----------
d = pd.read_csv(f'{P}/magwire2010_mutant_screen_all_lines.csv', dtype=str, keep_default_na=False)
d = d[(d.fbgn != '') | ~d.gene_name.isin(['Unknown', 'No Sequence'])]  # skip lines never mapped to a gene
for _, r in d.iterrows():
    fbs, syms, cgs = r.fbgn.split('|'), r.gene_symbol_current.split('|'), r.cg_ids.split('|')
    if r.fbgn == '':  # named in the paper but not mapped earlier: try the name / CG ID
        syms = [r.cg_ids or r.gene_name]
    syms = [s or cg for s, cg in zip(syms, cgs)]  # no FlyBase match in the earlier step: keep the CG ID
    for i, (f, s) in enumerate(zip(fbs, syms)):
        others = ';'.join(x for j, x in enumerate(syms) if j != i)
        for sex in ('male', 'female'):
            if '.' in (r[f'dev_{sex}_days'], r[f'mean_ls_{sex}']):
                continue  # this sex was not measured for this line
            call, dev, mean = r[f'call_{sex}'], float(r[f'dev_{sex}_days']), float(r[f'mean_ls_{sex}'])
            if call == 'borderline':
                direction, sig = ('increase' if dev > 0 else 'decrease'), 'borderline'
            else:
                direction, sig = call, ('no' if call == 'no_change' else 'yes')
            ctrl = mean - dev
            rows.append(row(source='Magwire2010_PLoSGenet', source_record_id=f'{r.line}|{s}|{sex}',
                            gene_symbol_source=s, fbgn=f, other_genes=others,
                            intervention_type='mutation_unspecified',
                            intervention_detail=f'homozygous P-element insertion {r.line} ({r.insertion_position}), co-isogenic Canton-S'
                                                + (f'; insertion also near {others} (unclear which gene is hit)' if others else ''),
                            lifespan_direction=direction,
                            effect_pct=round(100 * dev / ctrl, 2) if ctrl else '',
                            effect_metric='% change in mean lifespan vs screen control (line deviation / control mean)',
                            significant=sig, sex=sex, temperature_c='25', adult_specific='no',
                            evidence_text=f'Table S1; deviation {dev:.2f} days; flags {r[f"flags_{sex}"] or "none"}; only ~10 flies per sex',
                            pmid=PMID['Magwire2010_PLoSGenet'], reference=REF['Magwire2010_PLoSGenet']))
d = pd.DataFrame(rows, columns=COLS)
d['_file'] = 'verdict files'
new.append(d)
new = pd.concat(new, ignore_index=True)
for f in ['Parker2020_G3', 'Marques2026_eLife']:
    new.loc[(new.source == f) & (new.pmid == ''), 'pmid'] = PMID[f]

# ---------- resolve FBgn ----------
res = [resolve(f, s) for f, s in zip(new.fbgn, new.gene_symbol_source)]
new['_how'] = [h for _, h in res]
new['fbgn'] = [f or '' for f, _ in res]
unmatched = new[new.fbgn == ''][['source', 'gene_symbol_source', '_how']].drop_duplicates()
new = new[new.fbgn != ''].copy()
new['gene_symbol_current'] = new.fbgn.map(fb2sym).fillna(new.gene_symbol_current)
new.loc[new.fbgn_mapping == '', 'fbgn_mapping'] = 'fbgn_from_paper_file'
new.loc[new._how == 'retired_id_updated', 'fbgn_mapping'] += ' (retired ID updated to FB2026_03)'

# ---------- evidence strength ----------
TIER = {'Parker2020_G3': 'strong', 'Marques2026_eLife': 'strong', 'Copeland2009_CurrBiol': 'medium',
        'Tsou2012_PLoSOne': 'medium', 'Magwire2010_PLoSGenet': 'weak'}
sexes = new.groupby(['source', 'fbgn']).sex.agg(lambda s: set(s))


def strength(r):
    t = TIER.get(r.source)
    if t in ('weak', 'medium') and r.source != 'Copeland2009_CurrBiol':
        return t
    if not {'male', 'female'} <= sexes[(r.source, r.fbgn)]:
        return 'one_sex_only'
    return t or 'strong'


new['evidence_strength'] = new.apply(strength, axis=1)

# ---------- duplicates vs existing table ----------
old = pd.read_csv(f'{P}/all_experiments.csv', dtype=str, keep_default_na=False)
old['evidence_strength'] = old.source.map({'Shen2009_Tower': 'strong', 'Huang2020_Mackay': 'strong'}).fillna('database')
oldfly = old[old.species == FLY]
have_pmid = set(zip(oldfly.fbgn, oldfly.pmid.str.replace(r'\.0$', '', regex=True)))
have_src = set(zip(oldfly.fbgn, oldfly.source))
new['pmid'] = new.pmid.str.replace(r'\.0$', '', regex=True)
dup = new.apply(lambda r: (r.fbgn, r.pmid) in have_pmid if r.pmid else (r.fbgn, r.source) in have_src, axis=1)
skipped, keep = new[dup], new[~dup].copy()

start = pd.to_numeric(old.record_id).max() + 1
keep['record_id'] = range(int(start), int(start) + len(keep))
out = pd.concat([old, keep[COLS + ['evidence_strength']]], ignore_index=True)
out.to_csv(f'{P}/all_experiments_plus_new_papers.csv', index=False)
skipped[COLS + ['evidence_strength']].to_csv(f'{P}/merge_new_papers_skipped_duplicates.csv', index=False)
unmatched.to_csv(f'{P}/merge_new_papers_unmatched_genes.csv', index=False)

print('old rows', len(old), 'new candidate rows', len(new) + len(unmatched), 'added', len(keep),
      'skipped dup', len(skipped), 'unmatched genes', len(unmatched), 'total', len(out))
print(keep.groupby(['source', 'evidence_strength']).size().to_string())
print('skipped by source', skipped.source.value_counts().to_dict(), 'genes', skipped.fbgn.nunique())
print('retired ids updated', (new._how == 'retired_id_updated').sum(), 'by symbol/synonym', new._how.isin(['symbol', 'synonym']).sum())
print('new distinct genes added', keep.fbgn.nunique(), 'of which not in old table', len(set(keep.fbgn) - set(oldfly.fbgn)))
print(unmatched.to_string())
