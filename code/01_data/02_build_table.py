"""Build the normalised longevity-intervention table from the raw downloads.

Usage: python3 -I 02_build_table.py /path/to/data      (default: F:\Fly Longevity Gene Prediction\data)
Reads  data/raw/...   (never modified)
Writes data/processed/all_experiments.csv  (one row per reported intervention x context; this file was first
       called longevity_interventions.csv and renamed by hand. Copy fixed 2 Dec 2026 to write the current name.)
       data/processed/fly_genes_one_row_each.csv          (one row per fly gene: positive / tested-negative / mixed)

Column meanings are documented in data/README.md.
"""
import csv, gzip, html, json, os, re, sys
from collections import defaultdict

import pandas as pd

BASE = sys.argv[1] if len(sys.argv) > 1 else r'F:\Fly Longevity Gene Prediction\data'
RAW = os.path.join(BASE, 'raw')
OUT = os.path.join(BASE, 'processed'); os.makedirs(OUT, exist_ok=True)
SIG = 0.05

# ---------------------------------------------------------------- FlyBase id maps
def fb_lines(name):
    with gzip.open(os.path.join(RAW, 'flybase', name), 'rt', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            yield line.rstrip('\n').split('\t')

sym2fbgn, syn2fbgn, fbgn2sym = {}, defaultdict(set), {}
for r in fb_lines('fb_synonym_fb_2026_03.tsv.gz'):
    if len(r) < 3 or r[1] != 'Dmel' or not r[0].startswith('FBgn'):
        continue
    sym2fbgn[r[2]] = r[0]; fbgn2sym[r[0]] = r[2]
    if len(r) > 5:
        for s in r[5].split('|'):
            if s: syn2fbgn[s].add(r[0])
entrez2fbgn = {}
for r in fb_lines('fbgn_NAseq_Uniprot_fb_2026_03.tsv.gz'):
    if len(r) > 6 and r[1] == 'Dmel' and r[6]:
        entrez2fbgn.setdefault(r[6], r[2])

def to_fbgn(symbol, entrez=None):
    """Return (FBgn, how). Order: Entrez id, current symbol, unique synonym."""
    if entrez:
        e = str(entrez).split('.')[0]
        if e in entrez2fbgn: return entrez2fbgn[e], 'entrez'
    if symbol in sym2fbgn: return sym2fbgn[symbol], 'symbol'
    s = syn2fbgn.get(symbol, set())
    if len(s) == 1: return next(iter(s)), 'synonym'
    if len(s) > 1: return '', 'ambiguous_synonym'
    return '', 'unmapped'

COLS = ['record_id', 'source', 'source_record_id', 'species', 'gene_symbol_source', 'fbgn', 'gene_symbol_current',
        'fbgn_mapping', 'entrez_gene_id', 'n_genes_manipulated', 'other_genes', 'intervention_type',
        'intervention_detail', 'lifespan_direction', 'effect_pct', 'effect_metric', 'significant', 'p_value',
        'sex', 'diet', 'temperature_c', 'tissue_or_driver', 'adult_specific', 'genage_longevity_influence',
        'label_class', 'evidence_text', 'pmid', 'reference']
rows = []

def add(**kw):
    r = {c: '' for c in COLS}; r.update({k: ('' if v is None else v) for k, v in kw.items()})
    if r['species'] == 'Drosophila melanogaster' and not r['fbgn'] and r['gene_symbol_source']:
        fb, how = to_fbgn(r['gene_symbol_source'], r['entrez_gene_id'] or None)
        r['fbgn'], r['fbgn_mapping'] = fb, how
    if r['fbgn']: r['gene_symbol_current'] = fbgn2sym.get(r['fbgn'], '')
    rows.append(r)

def norm_type(s):
    s = (s or '').lower()
    if 'rna interference' in s or 'rnai' in s or 'knock-down' in s or 'knockdown' in s: return 'RNAi_knockdown'
    if 'overexpression' in s or 'misexpression' in s: return 'overexpression'
    if 'dominant negative' in s: return 'dominant_negative'
    if 'knockout' in s or 'deletion' in s: return 'loss_of_function'
    if 'mutation' in s: return 'mutation_unspecified'
    return 'other' if s else ''

def sex_from_text(t):
    t = (t or '').lower()
    f = bool(re.search(r'\bfemales?\b', t)); m = bool(re.search(r'\bmales?\b', t.replace('female', '')))
    return 'both_mentioned' if f and m else 'female' if f else 'male' if m else ''

def dir_from(effect):
    e = (effect or '').lower()
    return {'increase': 'increase', 'decrease': 'decrease', 'increase and decrease': 'mixed'}.get(e, e)

# ---------------------------------------------------------------- 1. GenAge (all organisms)
ga = pd.read_csv(os.path.join(RAW, 'genage', 'genage_models.csv'), dtype=str).fillna('')
fly_det = pd.read_csv(os.path.join(RAW, 'genage', 'genage_fly_details.csv'), dtype=str).fillna('').set_index('genage_id')
for _, g in ga.iterrows():
    d = fly_det.loc[g['GenAge ID']] if g['GenAge ID'] in fly_det.index else None
    obs = d['observations'] if d is not None else ''
    manip = d['genetic_manipulation'] if d is not None else ''
    infl = g['longevity influence']
    add(source='GenAge_build21', source_record_id=g['GenAge ID'], species=g['organism'],
        gene_symbol_source=g['symbol'], entrez_gene_id=g['entrez gene id'], n_genes_manipulated=1,
        intervention_type=norm_type(manip), intervention_detail=manip,
        lifespan_direction=dir_from(g['lifespan effect']),
        effect_pct=g['avg lifespan change (max obsv)'], effect_metric='max observed % change in average lifespan' if g['avg lifespan change (max obsv)'] else '',
        significant='yes (curated)', sex=sex_from_text(obs) and f"{sex_from_text(obs)} (parsed from text)",
        genage_longevity_influence=infl,
        label_class={'Pro-Longevity': 'positive_pro', 'Anti-Longevity': 'positive_anti',
                     'Necessary for fitness': 'fitness_only'}.get(infl, 'unclear'),
        evidence_text=obs, reference='GenAge (Tacutu et al. 2018, NAR 46:D1083)')

# ---------------------------------------------------------------- 2. SynergyAge (all organisms; rows are cohorts)
TAX = {'7227': 'Drosophila melanogaster', '6239': 'Caenorhabditis elegans', '10090': 'Mus musculus'}
models = json.load(open(os.path.join(RAW, 'synergyage', 'models.json')))
for m in models:
    genes = [x for x in (m.get('genes') or '').split(';') if x]
    uniq = sorted(set(genes))
    eff = m.get('effect')
    try: effv = float(eff)
    except (TypeError, ValueError): effv = None
    direction = '' if effv is None else 'increase' if effv > 0 else 'decrease' if effv < 0 else 'no_change'
    for gsym in [u for u in uniq if u != '-'] or ['']:
        add(source='SynergyAge_2020', source_record_id=m.get('id'), species=TAX.get(str(m.get('tax_id')), str(m.get('tax_id'))),
            gene_symbol_source=gsym, n_genes_manipulated=len(uniq), other_genes=';'.join(x for x in uniq if x != gsym),
            intervention_type='', intervention_detail=m.get('name', ''), lifespan_direction=direction,
            effect_pct='' if effv is None else round(effv, 2), effect_metric='% change in mean lifespan vs wild type (same paper)' if effv is not None else '',
            significant='not reported', diet=m.get('diet', ''), temperature_c=m.get('temp', ''),
            label_class='combination' if len(uniq) > 1 else 'single_gene_cohort',
            evidence_text=(m.get('details') or '')[:500], pmid=m.get('pmid', ''),
            reference='SynergyAge (Bunu et al. 2020, Sci Data 7:366)')

# ---------------------------------------------------------------- 3. FlyBase genotype-phenotype: lifespan terms
allele_class = {}
for r in fb_lines('dmel_classical_and_insertion_allele_descriptions_fb_2026_03.tsv.gz'):
    if len(r) > 4: allele_class[r[1]] = r[4]
fbrf2pmid = {}
for r in fb_lines('fbrf_pmid_pmcid_doi_fb_2026_03.tsv.gz'):
    if len(r) > 1 and r[1]: fbrf2pmid[r[0]] = r[1]
TOOL = re.compile(r'^(Scer\\|Hsap\\|Ecol\\|Avic\\|Mmus\\|Ggal\\|Rnor\\|Btau\\|Dsim\\|Disc\\|Zzzz\\|Hsim\\|Tni\\|Cele\\|Ncra\\|Pbac\\|Ppyr\\|Spom\\|Atha\\|Ssc\\|Lamb\\|P1\\|Hmel\\|Acal\\|Vvul\\|Bmor\\|Gmet\\|Spyo\\)|GAL4|GAL80|Switch|lexA|QF|rtTA')
RNAI = re.compile(r'(RNAi|dsRNA|\bi\b|KK\d|GD\d|HMS\d|HMJ\d|HMC\d|JF\d|GL\d|GLV\d|HM\d|TRiP|\.IR|hpRNA|shRNA|Ri\b)')
LIFE = {'long lived': 'increase', 'short lived': 'decrease', 'decreased speed of aging': 'increase',
        'increased speed of aging': 'decrease', 'abnormal aging': 'abnormal'}
n_fb = 0
for r in fb_lines('genotype_phenotype_data_fb_2026_03.tsv.gz'):
    if len(r) < 7 or r[2] not in LIFE: continue
    syms, ids = r[0].split(' '), r[1].split(' ')
    drivers = [s for s in syms if TOOL.search(s.split('[')[0]) or TOOL.search(s)]
    genes = []
    for s, a in zip(syms, ids):
        if s in drivers: continue
        gsym = s.split('[')[0]
        sup = s[len(gsym):]
        if re.match(r'^(Df|Dp|In|T|Tp)\(', s):
            itype = 'chromosomal_aberration'
        elif 'UAS' in sup or 'UAS' in s:
            itype = 'RNAi_knockdown' if RNAI.search(sup) else 'overexpression'
        elif RNAI.search(sup):
            itype = 'RNAi_knockdown'
        else:
            c = allele_class.get(a, '')
            itype = ('loss_of_function' if re.search(r'amorph|hypomorph|loss of function', c) else
                     'gain_of_function' if 'gain of function' in c or 'neomorph' in c or 'hypermorph' in c else
                     'dominant_negative' if 'antimorph' in c else 'mutation_unspecified')
        genes.append((gsym, s, itype))
    uniq = sorted(set(g[0] for g in genes))
    quals = r[4]
    sex = 'female' if re.search(r'\bfemale', quals) else 'male' if re.search(r'\bmale', quals) else ''
    for gsym, allele, itype in genes:
        n_fb += 1
        add(source='FlyBase_FB2026_03', source_record_id=f'{r[1]}|{r[6]}', species='Drosophila melanogaster',
            gene_symbol_source=gsym, n_genes_manipulated=len(uniq), other_genes=';'.join(x for x in uniq if x != gsym),
            intervention_type=itype, intervention_detail=r[0], lifespan_direction=LIFE[r[2]],
            significant='yes (curated phenotype)', sex=sex, tissue_or_driver=' '.join(drivers),
            label_class='combination' if len(uniq) > 1 else 'positive_phenotype',
            evidence_text=f'FlyBase phenotype "{r[2]}"' + (f'; qualifiers: {quals}' if quals else ''),
            pmid=fbrf2pmid.get(r[6], ''), reference=f'FlyBase {r[6]}')

# ---------------------------------------------------------------- 4. Screens with tested negatives
# 4a. Shen, Curtis, Tavare & Tower 2009, Aging 1:191 (PMC2806004): conditional (GeneSwitch, RU486) overexpression
SHEN_MAP = {'Ras act': ('Ras85D', 'overexpression', 'activated Ras85D V12'), 'Ras WT': ('Ras85D', 'overexpression', 'wild-type Ras85D'),
            'Ras DN': ('Ras85D', 'dominant_negative', 'Ras85D N17 dominant negative'), 'wga': ('wg', 'overexpression', 'UAS-wg chr2'),
            'wgb': ('wg', 'overexpression', 'UAS-wg chr3'), 'Pk61Ca': ('Pk61C', 'overexpression', 'EPgy2 EY04093'),
            'Pk61Cb': ('Pk61C', 'overexpression', 'EP3644'), 'DIAP1': ('Diap1', 'overexpression', 'UAS-DIAP1 (gene th)'),
            'nmo': ('nmo', 'overexpression', 'EPgy2 EY00935'), 'Egfr': ('Egfr', 'overexpression', 'UAS-Egfr'),
            'pnt': ('pnt', 'overexpression', 'EPgy2 EY03254'), 'Mmp2': ('Mmp2', 'overexpression', 'EPgy2 EY08942'),
            'Stat': ('Stat92E', 'overexpression', 'EPgy2 EY14209'), 'puc': ('puc', 'overexpression', 'EPgy2 EY09772'),
            'Sk2': ('scramb2', 'overexpression', 'EPgy2 EY01180 (Sk2 / scramb2)'), 'ban': ('ban', 'overexpression', 'EPgy2 EY06207 (bantam microRNA)'),
            'CG14544': ('CG14544', 'overexpression', 'XP f01091'), 'p53.259H': ('p53', 'dominant_negative', 'UAS-p53 259H point mutant'),
            'p35': (None, 'overexpression', 'baculovirus p35 (not a fly gene)')}
DRIVER = {'255B': 'ubiquitous (GS-Actin255B)', '255A': 'ubiquitous (GS-Actin255A)', 'MHC': 'muscle (MHC-GS)',
          'S106 S32': 'fat body (S1-106 + S1-32 GS)', 'S32': 'head fat body (S1-32 GS)', 'Elav': 'neurons (elav-GS)'}
xml = open(os.path.join(RAW, 'screens', 'PMC2806004', 'fulltext.xml'), encoding='utf-8').read()
cell = lambda c: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', c))).strip()
tw = re.findall(r'<table-wrap[^>]*>.*?</table-wrap>', xml, re.S)
for ti in (1, 2):
    temp = ''; geno_last = ''
    for tr in re.findall(r'<tr[^>]*>(.*?)</tr>', tw[ti], re.S):
        cs = [cell(c) for c in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', tr, re.S)]
        if len(cs) == 1:
            m = re.search(r'(\d\d)C', cs[0]); temp = m.group(1) if m else temp; continue
        if len(cs) < 9 or cs[-1].startswith('Log'): continue
        ru, geno, sex, n, mean, med, pmean, pmed, p = cs[-9:]
        if ru in ('-', '') or pmean.startswith('--') or mean == 'NA': continue
        key = None
        for k in sorted(SHEN_MAP, key=len, reverse=True):
            if re.search(r'(^|[;/ ,])' + re.escape(k) + r'([;/ ,]|$)', geno): key = k; break
        if key is None: continue  # driver-only controls
        gsym, itype, detail = SHEN_MAP[key]
        drv = next((DRIVER[d] for d in sorted(DRIVER, key=len, reverse=True) if d in geno), '')
        try: pv = float(p)
        except ValueError: pv = None
        try: pm = float(pmean)
        except ValueError: pm = None
        sig = '' if pv is None else 'yes' if pv < SIG else 'no'
        direction = 'no_change' if sig == 'no' else ('increase' if (pm or 0) > 0 else 'decrease')
        add(source='Shen2009_Tower', source_record_id=f'{geno}|RU486={ru}', species='Drosophila melanogaster' if gsym else 'Autographa californica NPV',
            gene_symbol_source=gsym or 'p35', n_genes_manipulated=1, intervention_type=itype,
            intervention_detail=f'{detail}; GeneSwitch + RU486 (dose code {ru}) vs no RU486, adult-specific',
            lifespan_direction=direction, effect_pct=pm, effect_metric='% change in mean lifespan vs same genotype without RU486',
            significant=sig, p_value=p, sex={'M': 'male', 'F': 'female'}.get(sex, sex), temperature_c=temp,
            tissue_or_driver=drv, adult_specific='yes', label_class='screen_tested',
            evidence_text='Driver-only controls in this paper also showed RU486 effects at 29C; compare before use.',
            pmid='20157509', reference='Shen J, Curtis C, Tavare S, Tower J (2009) Aging 1:191-211')

# 4b. Huang et al. 2020 PLoS Biol (Mackay lab; PMC7077879) S8 Table: ubiquitous RNAi of 15 GWAS candidates,
#     3 temperatures x 2 sexes; per-context genotype P values with arrows (direction).
x = pd.read_excel(os.path.join(RAW, 'screens', 'PMC7077879', 'pbio.3000645.s008.xlsx'), sheet_name=None)
means = x['A. RNAi Line Means'].set_index('Genotype')
summ = x['Q. P-Value Summary']
temp = None
for i, rr in summ.iterrows():
    t = str(rr['Temperature']);
    if t != 'nan': temp = t
    if rr['Source of Variation'] != 'G' or str(rr['Sex']) not in ('♀', '♂') or ',' in (temp or ''): continue
    tc = re.sub(r'\D', '', temp)
    sex = 'female' if rr['Sex'] == '♀' else 'male'
    for gsym in summ.columns[3:]:
        v = str(rr[gsym]).strip()
        if v in ('nan', ''): continue
        arrow = 'increase' if '↑' in v else 'decrease' if '↓' in v else ''
        pv = v.replace('↑', '').replace('↓', '')
        try: pnum = 0.0 if pv.startswith('<') else float(pv)
        except ValueError: pnum = None
        sig = 'yes' if arrow else ('no' if pnum is not None and pnum >= SIG else '')
        col = f"{'Females' if sex == 'female' else 'Males'}, {tc}oC (SE)"
        eff = ''
        try:
            rn = [ix for ix in means.index if str(ix).replace(' RNAi', '').replace('-', '').lower() == gsym.replace('-', '').lower()][0]
            mv = float(str(means.loc[rn, col]).split()[0]); cv = float(str(means.loc['Control', col]).split()[0])
            eff = round(100 * (mv - cv) / cv, 2)
        except Exception:
            pass
        add(source='Huang2020_Mackay', source_record_id=f'S8|{gsym}|{sex}|{tc}', species='Drosophila melanogaster',
            gene_symbol_source=gsym, n_genes_manipulated=1, intervention_type='RNAi_knockdown',
            intervention_detail='ubiquitous RNAi (whole life) vs control; see paper methods for lines',
            lifespan_direction=arrow or ('no_change' if sig == 'no' else ''), effect_pct=eff,
            effect_metric='% change in mean lifespan vs control genotype (line means, S8A)', significant=sig, p_value=pv,
            sex=sex, temperature_c=tc, tissue_or_driver='ubiquitous', adult_specific='no', label_class='screen_tested',
            pmid='32134916', reference='Huang W et al. (2020) PLoS Biol 18:e3000645, S8 Table')

# ---------------------------------------------------------------- write
df = pd.DataFrame(rows, columns=COLS)
df.insert(0, 'record_id', range(1, len(df) + 1), allow_duplicates=True) if False else None
df['record_id'] = range(1, len(df) + 1)
df.to_csv(os.path.join(OUT, 'all_experiments.csv'), index=False)

# per-gene summary for fly single-gene evidence
fly = df[(df.species == 'Drosophila melanogaster') & (df.fbgn != '')]
def gene_status(g):
    single = g[g.n_genes_manipulated.astype(str) == '1']
    pos = single[single.significant.str.startswith('yes') & single.lifespan_direction.isin(['increase', 'decrease', 'mixed', 'abnormal'])]
    neg = single[single.significant == 'no']
    status = ('positive_and_tested_null_in_some_context' if len(pos) and len(neg) else 'positive' if len(pos)
              else 'tested_null_only' if len(neg) else 'combination_or_unknown_only')
    inc = (pos.lifespan_direction == 'increase').sum(); dec = (pos.lifespan_direction == 'decrease').sum()
    return pd.Series({'gene_symbol': g.gene_symbol_current.iloc[0], 'status': status,
                      'n_records': len(g), 'n_sig_increase': inc, 'n_sig_decrease': dec, 'n_tested_null': len(neg),
                      'genage_influence': ';'.join(sorted(set(x for x in g.genage_longevity_influence if x))),
                      'sources': ';'.join(sorted(set(g.source)))})
gs = fly.groupby('fbgn').apply(gene_status).reset_index()
gs.to_csv(os.path.join(OUT, 'fly_genes_one_row_each.csv'), index=False)
print('rows', len(df)); print(df.groupby(['source', 'species']).size().to_string())
print(gs.status.value_counts().to_string())
print('fly rows without FBgn:', ((df.species == 'Drosophila melanogaster') & (df.fbgn == '')).sum())
print(df[df.species == 'Drosophila melanogaster'].fbgn_mapping.value_counts().to_string())
