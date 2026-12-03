"""Magwire et al. 2010 (PLoS Genet 6:e1001037) P-element screen: one row per fly line, lifespan call per sex.

The calls come from the CELL COLOURS of supplement S5 (the paper's colour legend), read with xlrd (needs: pip install xlrd).
Copy fixed 2 Dec 2026: the original had cloud paths written in and wrote magwire2010_all_lines.csv
(later renamed by hand). Now reads from data\\raw and writes the current name.

Reads : data/raw/screens/PMC2912381/pgen.1001037.s005.xls, data/raw/flybase/fbgn_annotation_ID_fb_2026_03.tsv.gz
Writes: data/processed/magwire2010_mutant_screen_all_lines.csv
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/01_data/06_magwire2010_lines.py"
Optional arguments: data folder (default F:/Fly Longevity Gene Prediction/data), output folder (default <data>/processed).
"""
import xlrd,gzip,csv,re,collections,os,pandas as pd,sys
D=sys.argv[1] if len(sys.argv)>1 else r'F:\Fly Longevity Gene Prediction\data'
OUTP=sys.argv[2] if len(sys.argv)>2 else os.path.join(D,'processed')
X=os.path.join(D,'raw','screens','PMC2912381','pgen.1001037.s005.xls')
b=xlrd.open_workbook(X,formatting_info=True); s=b.sheet_by_index(0)
leg={53:'L99.9',51:'L99',42:'L95',50:'H95',52:'H99',60:'H99.9',8:'High D',62:'Close D',22:'Low D'}
# CG -> FBgn (incl. secondary annotation IDs)
cg={};sym={}
for l in gzip.open(os.path.join(D,'raw','flybase','fbgn_annotation_ID_fb_2026_03.tsv.gz'),'rt',encoding='utf-8'):
  if l.startswith('#') or not l.strip(): continue
  p=l.rstrip('\n').split('\t')
  if p[1]!='Dmel': continue
  sym[p[2]]=p[0]
  for a in [p[4]]+[x for x in p[5].split(',') if x]: cg.setdefault(a,p[2])
rows=[]
for r in range(2,s.nrows):
  v=[s.cell_value(r,c) for c in range(22)]
  def col(c): return b.xf_list[s.cell_xf_index(r,c)].background.pattern_colour_index
  flags={k:[leg[col(c)] for c in cols if col(c) in leg] for k,cols in {'male':(13,14,15),'female':(16,17,18),'pooled':(19,20,21)}.items()}
  cgs=[str(v[i]).strip() for i in (3,5,7) if str(v[i]).strip()]
  fb=[cg.get(c,'') for c in cgs]
  allf=sum(flags.values(),[])
  def call(f):
    if not f: return 'no_change'
    hi=any(x.startswith('H') for x in f); lo=any(x.startswith('L') for x in f)
    if f==['Close D']: return 'borderline'
    return 'increase' if hi and not lo else 'decrease' if lo and not hi else 'mixed'
  rows.append(dict(line=v[0],gene_name=v[1],cg_ids='|'.join(cgs),fbgn='|'.join(fb),gene_symbol_current='|'.join(sym.get(f,'') for f in fb),
    n_genes_at_insertion=len(cgs),insertion_position=v[9],
    mean_ls_male=v[10],mean_ls_female=v[11],dev_male_days=v[13],dev_female_days=v[16],dev_pooled_days=v[19],
    flags_male=';'.join(flags['male']),flags_female=';'.join(flags['female']),flags_pooled=';'.join(flags['pooled']),
    call_male=call(flags['male']),call_female=call(flags['female']),call_any=call(allf)))
d=pd.DataFrame(rows)
d.to_csv(os.path.join(OUTP,'magwire2010_mutant_screen_all_lines.csv'),index=False)
print(d.call_any.value_counts())
print('unmapped CG',(d.cg_ids.ne('')&d.fbgn.str.contains(r'^\||\|$|^$')).sum())
