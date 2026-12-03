"""Stage 1b: rows from four hand-read screen papers.

Usage: python3 03_negatives_from_papers.py <data_dir> <landis2003_supp_txt> <nakayama_S1_csv>
  <nakayama_S1_csv> = raw/screens/PMC4021436/1471-2156-15-46-S1.xls converted to csv (soffice)
  <landis2003_supp_txt> = raw/screens/PMC151307/gb-2003-4-2-r8-s1.doc converted to text
  (soffice --headless --convert-to txt gb-2003-4-2-r8-s1.doc)

Writes:
  processed/new_negatives_from_papers.csv   rows in the all_experiments.csv column layout
  processed/new_negatives_gene_calls.csv    one row per gene x sex x paper with the verdict
  processed/landis2003_all_lines_unmapped.csv  all 144 PdL insertion lines (no gene known)

Marques 2026 numbers were READ BY EYE from Figure 3D/3E (a 735-px image); the paper
gives no machine-readable table. Re-check against the eLife PDF before publication.
"""
import csv, gzip, re, sys, os
import pandas as pd

D = sys.argv[1]
SUPP = sys.argv[2]
FB = os.path.join(D, 'raw/flybase')
OUT = os.path.join(D, 'processed')
COLS = list(pd.read_csv(os.path.join(OUT, 'all_experiments.csv'), nrows=0).columns)

# ---------- FlyBase symbol / synonym / full-name -> FBgn ----------
sym2fb, name2fb = {}, {}
with gzip.open(os.path.join(FB, 'fbgn_annotation_ID_fb_2026_03.tsv.gz'), 'rt', encoding='utf-8') as f:
    for line in f:
        if line.startswith('#') or not line.strip():
            continue
        p = line.rstrip('\n').split('\t')
        if p[1] == 'Dmel':
            sym2fb[p[0]] = (p[2], p[0])
syn = {}
with gzip.open(os.path.join(FB, 'fb_synonym_fb_2026_03.tsv.gz'), 'rt', encoding='utf-8') as f:
    for line in f:
        if not line.startswith('FBgn'):
            continue
        p = line.rstrip('\n').split('\t')
        if p[1] != 'Dmel':
            continue
        fbgn, cur, full = p[0], p[2], p[3]
        syn.setdefault(cur.lower(), set()).add((fbgn, cur))
        if full:
            name2fb.setdefault(full.lower(), set()).add((fbgn, cur))
        for s in (p[4].split('|') if len(p) > 4 else []) + (p[5].split('|') if len(p) > 5 else []):
            if s:
                syn.setdefault(s.lower(), set()).add((fbgn, cur))


def mapgene(s):
    if s in sym2fb:
        return sym2fb[s] + ('symbol',)
    k = s.lower()
    if k in name2fb and len(name2fb[k]) == 1:
        return next(iter(name2fb[k])) + ('full_name',)
    if k in syn:
        if len(syn[k]) == 1:
            return next(iter(syn[k])) + ('synonym',)
        return ('', '', 'ambiguous_synonym')
    return ('', '', 'unmapped')


rows, calls = [], []


def add(**kw):
    r = {c: '' for c in COLS}
    r.update(species='Drosophila melanogaster', n_genes_manipulated=1, label_class='screen_tested')
    r.update(kw)
    if not r.get('fbgn') and r.get('gene_symbol_source'):
        fb, cur, how = mapgene(r['gene_symbol_source'])
        r.update(fbgn=fb, gene_symbol_current=cur, fbgn_mapping=how)
    rows.append(r)


def pnum(p):
    return 0.0005 if str(p).startswith('<') else float(p)


# =====================================================================
# 1. Marques MP et al. (2026) eLife 14:RP109422, PMC13436962, Fig 3D/3E
#    Pan-glial GeneSwitch (GSG3285-1), RU486 vs ethanol, 25C, adult-specific,
#    sexes housed separately. p = per-line comparison as shown in the figure.
# =====================================================================
REF_M = 'Marques MP et al. (2026) eLife 14:RP109422 (PMC13436962)'
# gene: [(line, M_change, M_p, F_change, F_p), ...]
RNAI = {
    'Ac76E':  [('VDRC 51975', -5.36, '0.91', -2.78, '0.16'), ('VDRC 106232', 0, '0.56', 36.96, '<0.001')],
    'amon':   [('BDSC 28583', 0, '0.04', 0, '0.98'), ('BDSC 41635', -6.94, '0.06', 17.39, '<0.001')],
    'apolpp': [('BDSC 28946', 0, '0.41', 2.60, '0.01'), ('VDRC 6878', 9.43, '0.004', 2.78, '0.001')],
    'Ca-Ma2d': [('BDSC 25882', -6.58, '0.001', 8.97, '<0.001'), ('VDRC 3849', -3.39, '0.29', 12.70, '<0.001')],
    'CG15537': [('BDSC 28767', 3.28, '0.06', 2.86, '<0.001'), ('VDRC 106332', -4.92, '0.67', -10.67, '0.001')],
    'CG32521': [('VDRC 43699', 3.85, '0.01', 7.81, '0.051'), ('VDRC 110002', -9.09, '<0.001', 0, '0.001')],
    'CG3662': [('BDSC 43249', 0, '0.26', 7.81, '0.051'), ('BDSC 60033', -2.78, '0.19', 2.56, '<0.001')],
    'CG7523': [('BDSC 57847', 7.81, '<0.001', 16.42, '<0.001'), ('VDRC 102694', -2.78, '0.75', 2.78, '0.001')],
    'Cyp9h1': [('BDSC 61943', 2.82, '0.54', 7.04, '<0.001'), ('VDRC 4664', -4.41, '0.44', 2.60, '0.04')],
    'dock':   [('BDSC 27728', -9.09, '<0.001', -3.70, '0.07'), ('VDRC 107064', -17.31, '<0.001', 8.47, '0.01')],
    'Eaat2':  [('BDSC 40832', -14.49, '<0.001', 5.56, '0.002'), ('VDRC 104371', -5.41, '0.002', -2.47, '0.47')],
    'Eph':    [('BDSC 28511', -7.94, '<0.001', -3.66, '0.06'), ('BDSC 35290', -6.15, '0.03', 18.03, '<0.001')],
    'Irc':    [('BDSC 57814', -2.99, '0.002', 9.72, '<0.001'), ('VDRC 101098', 0, '0.48', 0, '0.2')],
    'mfas':   [('BDSC 58256', 0, '0.49', 3.80, '<0.001'), ('VDRC 37889', -3.03, '0.85', 2.56, '0.02')],
    'MFS9':   [('BDSC 29305', -3.13, '0.51', 6.85, '0.6'), ('VDRC 104145', 0, '0.36', 21.62, '<0.001')],
    'Mmp1':   [('BDSC 31489', -2.82, '0.02', 6.41, '0.74'), ('VDRC 101505', -3.51, '0.01', 22.92, '0.004')],
    'orion':  [('BDSC 58326', 0, '0.06', 8.82, '<0.001'), ('VDRC 30843', -3.45, '0.32', 7.46, '0.003')],
    'sinu':   [('BDSC 38200', -4.55, '<0.001', 10.96, '0.001'), ('BDSC 38258', -13.43, '<0.001', 11.11, '<0.001')],
    'Ykt6':   [('BDSC 50937', -8.82, '<0.001', 32.56, '<0.001'), ('VDRC 105648', -22.58, '<0.001', -14.81, '<0.001')],
}
OE = {  # one line per gene; * = UAS-cDNA line, else flySAM2.0 (CRISPR activation)
    'beat-IV': ('flySAM GP07923', -2.78, '0.73', 17.91, '<0.001'),
    'CG13506': ('flySAM GP09890', -8.06, '0.07', -12.33, '<0.001'),
    'CG33543': ('flySAM GP09891', 0, '0.31', 25, '<0.001'),
    'CG42346': ('flySAM GP09892', -10.77, '<0.001', 7.46, '<0.001'),
    'DIP-beta': ('flySAM GP09893', 11.11, '<0.001', 14.89, '<0.001'),
    'DIP-delta': ('flySAM GP09894', -2.82, '0.89', 0, '0.62'),
    'dpr7': ('flySAM GP09895', 0, '0.44', 10.45, '0.02'),
    'Dscam2': ('flySAM GP09897', 3.08, '0.65', 6.76, '<0.001'),
    'fred': ('flySAM GP09898', 0, '0.15', 29.63, '<0.001'),
    'fz2': ('UAS-fz2 BDSC 41793', -3.51, '0.23', 3.13, '0.001'),
    'NimB4': ('flySAM GP09899', -10, '0.002', 10, '<0.001'),
    'NKCC': ('flySAM GP09900', 0, '0.64', 7.14, '<0.001'),
    'Nlg3': ('flySAM BDSC 82936', 30.77, '<0.001', -3.7, '0.99'),
    'Sap47': ('flySAM GP09901', -15.78, '<0.001', 5.41, '0.001'),
    'Sema2a': ('UAS-Sema2a BDSC 65747', 0, '0.2', 0, '0.99'),
    'Spn43Ab': ('flySAM GP09902', 0, '0.18', 0, '0.81'),
    'stj': ('UAS-stj BDSC 39716', 5.77, '0.57', 7.14, '0.27'),
    'trol': ('UAS-trol BDSC 65247', 0, '0.51', 2.56, '0.18'),
    'yellow-b': ('flySAM GP09906', 0, '0.01', 0, '0.002'),
}
GENE_ALIAS = {'DIP-beta': 'DIP-beta', 'DIP-delta': 'DIP-delta'}


def direction(ch, p):
    if pnum(p) >= 0.05:
        return 'no_change'
    if ch > 0:
        return 'increase'
    if ch < 0:
        return 'decrease'
    return 'mixed'  # significant curve difference, median unchanged


def marques(gene, kind, lines):
    for sex, ci in (('male', (1, 2)), ('female', (3, 4))):
        ps = [ln[ci[1]] for ln in lines]
        chs = [ln[ci[0]] for ln in lines]
        for ln in lines:
            ch, p = ln[ci[0]], ln[ci[1]]
            note = ''
            if pnum(p) < 0.05 and ch == 0:
                note = 'p<0.05 but median unchanged (curve-shape difference); authors scored as no change. '
            if kind == 'overexpression' and pnum(p) >= 0.05:
                note += 'Overexpression level not verified per gene in the paper; a null could mean the line failed to overexpress. '
            if sex == 'female':
                note += 'RU486 itself can extend female lifespan (Tower lab); control lines here showed +2.6 to +7.1% (n.s.) in females. '
            add(source='Marques2026_eLife', source_record_id=f'{gene}|{ln[0]}|{sex}',
                gene_symbol_source=gene, intervention_type='RNAi_knockdown' if kind == 'rnai' else 'overexpression',
                intervention_detail=('glial RNAi ' if kind == 'rnai' else 'glial overexpression ') + ln[0] +
                '; GeneSwitch + RU486 vs ethanol, same genotype',
                lifespan_direction=direction(ch, p), effect_pct=ch,
                effect_metric='% change in median lifespan vs same genotype without RU486',
                significant='yes' if pnum(p) < 0.05 else 'no', p_value=p, sex=sex,
                diet='standard cornmeal', temperature_c=25, tissue_or_driver='pan-glial (GSG3285-1 GeneSwitch)',
                adult_specific='yes', evidence_text=('Values read from Fig 3D/E image. ' + note).strip(),
                reference=REF_M)
        # gene x sex verdict (conservative: null only if EVERY line has p >= 0.05)
        allnull = all(pnum(p) >= 0.05 for p in ps)
        anynull = any(pnum(p) >= 0.05 for p in ps)
        zero_sig = all((pnum(p) >= 0.05) or (c == 0) for c, p in zip(chs, ps))
        borderline = any(pnum(p) < 0.1 and abs(c) >= 5 for c, p in zip(chs, ps))
        if allnull and borderline:
            v = 'uncertain_negative'  # >=5% change just missing p<0.05: may be underpowered
        elif allnull:
            v = 'tested_negative'
        elif zero_sig:
            v = 'uncertain_negative'
        elif anynull:
            v = 'inconsistent'
        else:
            v = 'effect'
        why = '; '.join(f'{ln[0]}: {ln[ci[0]]}% p={ln[ci[1]]}' for ln in lines)
        calls.append(dict(paper='Marques2026_eLife', gene=gene, sex=sex,
                          intervention='glial RNAi (2 lines)' if kind == 'rnai' else 'glial overexpression (1 line)',
                          verdict=v, detail=why))


for g, ls in RNAI.items():
    marques(g, 'rnai', ls)
for g, ln in OE.items():
    marques(g, 'oe', [ln])

# =====================================================================
# 2. Nakayama M et al. (2014) BMC Genet 15:46, PMC4021436, Table S1
#    GS misexpression, hs-GAL4, heat shock in adults, males, 25C after shock.
#    Only lines that cut lifespan to <30% are itemised; nulls are not listed.
# =====================================================================
REF_N = 'Nakayama M et al. (2014) BMC Genet 15:46 (PMC4021436)'
s1 = pd.read_csv(sys.argv[3], skiprows=1)
NAK_FIX = {'Heterogeneous nuclear ribonucleoprotein at 27C': 'Hrb27C', 'transfer RNA:ile:49Fb': 'tRNA:Ile-AAT-1-6',
           'trpγ': 'trpgamma', 'Vacuolar H+ ATPase subunit 100-2': 'Vha100-2'}
if s1 is not None:
    for _, r in s1.iterrows():
        try:
            gs = int(r.iloc[0])
        except (ValueError, TypeError):
            continue
        gname, hs, nohs = str(r.iloc[1]), float(r.iloc[2]), float(r.iloc[3])
        add(source='Nakayama2014_Aigaki', source_record_id=f'GS{gs}', gene_symbol_source=NAK_FIX.get(gname, gname),
            intervention_type='overexpression',
            intervention_detail=f'Gene Search (GS) line {gs} misexpression via hs-GAL4, one 37C heat shock in adults vs no heat shock',
            lifespan_direction='decrease', effect_pct=round(100 * (hs - nohs) / nohs, 1),
            effect_metric='% change in mean lifespan, heat-shocked vs not, same line',
            significant='yes (screen threshold: <30% of control)', sex='male', temperature_c=25,
            tissue_or_driver='ubiquitous (hs-GAL4)', adult_specific='yes',
            evidence_text=f'Source name: {gname}. Acute toxicity screen; nulls not itemised.', pmid=24739137,
            reference=REF_N)

# =====================================================================
# 3. Landis GN, Bhole D, Tower J (2003) Genome Biol 4:R8, PMC151307, Table 1
#    PdL tet-on insertion overexpression, actin5C-rtTA, DOX vs no DOX, males, 25C.
# =====================================================================
REF_L = 'Landis GN, Bhole D, Tower J (2003) Genome Biol 4:R8 (PMC151307)'
L03 = [  # line, gene, driver, [(pct, p, date)]
    ('PdL(3)3E36', 'Rdh', 'rtTA(3)E2', [(6.50, '0.0021', '1999-10-07'), (16.95, '<0.0001', '1999-07-06'),
                                         (13.00, '<0.0001', '2001-02-14'), (10.38, '<0.0001', '2001-08-07')]),
    ('PdL(2)4G14', 'VhaSFD', 'rtTA(3)E2', [(8.75, '<0.0001', '2000-11-14'), (10.6, '0.0002', '2000-07-18'),
                                            (5.27, '0.0404', '2001-03-06'), (7.11, '0.0011', '2001-08-21')]),
    ('PdL(3)2C33', 'Sugb', 'rtTA(3)E2', [(8.67, '0.0019', '2000-11-15'), (8.35, '0.0002', '2000-07-03'),
                                          (4.68, '0.0329', '2001-03-06'), (1.59, '0.4241', '2001-08-07')]),
    ('PdL(3)8S64', 'cher', 'rtTA(3)M1', [(8.76, '0.0020', '2000-12-13'), (8.37, '0.0044', '2001-05-03')]),
    ('PdL(3)8S25', 'fwd', 'rtTA(3)M1', [(6.93, '0.0013', '2000-12-22'), (9.00, '0.0003', '2001-05-03')]),
    ('PdL(3)8R128', 'Pcyt1', 'rtTA(3)M1', [(7.80, '0.0035', '2001-02-27'), (5.93, '0.0041', '2001-07-10')]),
]
for line, gene, drv, assays in L03:
    for pct, p, date in assays:
        sig = float(p.lstrip('<')) < 0.05
        ev = 'Insertion mapped and overexpression confirmed by northern blot in the paper.'
        if gene == 'Rdh':
            ev = ('AMBIGUOUS: insertion lies in the first intron of encore (enc, FBgn0004875); induced a novel '
                  'transcript (Rdh, CG14975) and aberrant enc RNAs. Effect may be Rdh, enc, or neither.')
        add(source='Landis2003_Tower', source_record_id=f'{line}|{date}', gene_symbol_source=gene,
            fbgn_mapping=None, intervention_type='overexpression',
            intervention_detail=f'PdL tet-on insertion {line}, {drv} (actin5C) + doxycycline vs no doxycycline, same genotype',
            lifespan_direction='increase' if sig else 'no_change', effect_pct=pct,
            effect_metric='% change in mean lifespan vs same genotype without DOX',
            significant='yes' if sig else 'no', p_value=p, sex='male', temperature_c=25,
            tissue_or_driver='ubiquitous (actin5C-rtTA)', adult_specific='yes', evidence_text=ev,
            pmid=12620118, reference=REF_L)
for r in rows:
    if r['source'] == 'Landis2003_Tower' and r['gene_symbol_source'] == 'Rdh':
        r['fbgn_mapping'] = 'ambiguous_insertion (Rdh FBgn0064227 or enc FBgn0004875)'

# all 144 lines from the supplementary doc (no gene identity known)
txt = open(SUPP, encoding='utf-8', errors='replace').read().splitlines()
lines, drv = [], 'rtTA(3)E2'
i = 0
while i < len(txt):
    t = txt[i].strip()
    if 'Data set #2' in t:
        drv = 'rtTA(3)M1'
    if re.match(r'PDL[\(\[]', t):
        v = [txt[i + k].strip() for k in range(1, 6)]
        a, b = float(v[3]), float(v[4])
        lines.append(dict(line=t.replace('[', '(').replace(']', ')').replace('PDL', 'PdL'), rtta=drv,
                          mean_diff_days=float(v[0]), se=float(v[1]), p_bonferroni=float(v[2]),
                          ci95_low=min(a, b), ci95_high=max(a, b)))
        i += 6
        continue
    i += 1
pd.DataFrame(lines).to_csv(os.path.join(OUT, 'landis2003_all_lines_unmapped.csv'), index=False)

df = pd.DataFrame(rows)[COLS]
df['record_id'] = ''
df.to_csv(os.path.join(OUT, 'new_negatives_from_papers.csv'), index=False)
pd.DataFrame(calls).to_csv(os.path.join(OUT, 'new_negatives_gene_calls.csv'), index=False)
print(len(df), 'rows;', len(lines), 'Landis lines;', df.fbgn_mapping.value_counts().to_dict())
print(df[df.fbgn == ''][['source', 'gene_symbol_source']].to_string())
