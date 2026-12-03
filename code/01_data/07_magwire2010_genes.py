"""Magwire et al. 2010 screen: one row per gene (from the per-line file made by 06), with a verdict.

Copy fixed 2 Dec 2026: the original had cloud paths written in and used the old file names
magwire2010_all_lines.csv / magwire2010_gene_verdicts.csv (later renamed by hand). Now uses the current names.

Reads : data/processed/magwire2010_mutant_screen_all_lines.csv, data/processed/fly_genes_one_row_each.csv
Writes: data/processed/magwire2010_mutant_screen_gene_verdicts.csv
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/01_data/07_magwire2010_genes.py"
Optional arguments: data folder (default F:/Fly Longevity Gene Prediction/data), output folder (default <data>/processed).
"""
import os, sys
import pandas as pd
D=sys.argv[1] if len(sys.argv)>1 else r'F:\Fly Longevity Gene Prediction\data'
OUTP=sys.argv[2] if len(sys.argv)>2 else os.path.join(D,'processed')
d=pd.read_csv(os.path.join(OUTP,'magwire2010_mutant_screen_all_lines.csv'),keep_default_na=False)
pos=pd.read_csv(os.path.join(D,'processed','fly_genes_one_row_each.csv'))
posmap=dict(zip(pos.fbgn,pos.status))
g={}
for _,r in d.iterrows():
  fbs=[f for f in r.fbgn.split('|') if f]
  syms=r.gene_symbol_current.split('|')
  for f,sy in zip(fbs,syms):
    e=g.setdefault(f,dict(fbgn=f,gene_symbol=sy,lines_single_gene_no_change=0,lines_multi_gene_no_change=0,lines_effect=0,lines_borderline=0,lines=[]))
    e['lines'].append(f"{r.line}:{r.call_any}{'' if r.n_genes_at_insertion==1 else '(shared)'}")
    if r.call_any=='no_change': e['lines_single_gene_no_change' if r.n_genes_at_insertion==1 else 'lines_multi_gene_no_change']+=1
    elif r.call_any=='borderline': e['lines_borderline']+=1
    else: e['lines_effect']+=1
out=[]
for e in g.values():
  if e['lines_effect']: v='effect'
  elif e['lines_single_gene_no_change']: v='no_effect' if not e['lines_borderline'] else 'no_effect_but_borderline_line'
  elif e['lines_multi_gene_no_change']: v='no_effect_shared_insertion'
  else: v='borderline_only'
  e['verdict']=v; e['lines']=' '.join(e['lines'])
  e['already_in_our_data']='yes' if e['fbgn'] in posmap else 'no'
  e['what_our_data_says']=posmap.get(e['fbgn'],'')
  out.append(e)
o=pd.DataFrame(out).sort_values(['verdict','gene_symbol'])
o.to_csv(os.path.join(OUTP,'magwire2010_mutant_screen_gene_verdicts.csv'),index=False)
print(o.groupby(['verdict','already_in_our_data']).size())
print(o[(o.verdict=='no_effect')&(o.already_in_our_data=='yes')][['gene_symbol','what_our_data_says']].to_string())
