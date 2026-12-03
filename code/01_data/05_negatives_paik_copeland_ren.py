"""Parse Paik 2012, Copeland 2009 and Ren 2009 lifespan results (values typed from the PDFs' tables).

Copy fixed 2 Dec 2026: the original had the cloud path /mnt/project-files/data/ written in.
Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/01_data/05_negatives_paik_copeland_ren.py"
Optional arguments: data folder (default F:/Fly Longevity Gene Prediction/data), output folder (default <data>/processed).
"""
import csv, gzip, os, sys, pandas as pd
P=os.path.join(sys.argv[1] if len(sys.argv)>1 else r'F:\Fly Longevity Gene Prediction\data','')
OUTP=os.path.join(sys.argv[2],'') if len(sys.argv)>2 else P+'processed/'
cols=open(P+'processed/new_negatives_from_papers.csv',encoding='utf-8').readline().strip().split(',')
# symbol -> (FBgn, current symbol) for Dmel
cur={}; syn={}
for l in gzip.open(P+'raw/flybase/fb_synonym_fb_2026_03.tsv.gz','rt',encoding='utf-8'):
    if l.startswith('#') or not l.strip(): continue
    x=l.rstrip('\n').split('\t')
    if len(x)<6 or x[1]!='Dmel' or not x[0].startswith('FBgn'): continue
    cur[x[2].lower()]=(x[0],x[2])
    for s in x[5].split('|'):
        if s: syn.setdefault(s.lower(),(x[0],x[2]))
def m(s):
    k=s.lower()
    if k in cur: return cur[k]+('symbol',)
    if k in syn: return syn[k]+('synonym',)
    return ('','','unmapped')
def p(x):  # 'p<0.001' style
    return x
rows=[]
def add(src,sym,itype,detail,dirn,sig,pv,sex,eff,metric,tissue,adult,ev,ref,pmid,rid):
    fb,c,how=m(sym)
    rows.append({k:'' for k in cols}|dict(source=src,source_record_id=rid,species='Drosophila melanogaster',
      gene_symbol_source=sym,fbgn=fb,gene_symbol_current=c,fbgn_mapping=how,n_genes_manipulated=1,
      intervention_type=itype,intervention_detail=detail,lifespan_direction=dirn,effect_pct=eff,effect_metric=metric,
      significant=sig,p_value=pv,sex=sex,temperature_c=25,tissue_or_driver=tissue,adult_specific=adult,
      label_class='screen_tested',evidence_text=ev,pmid=pmid,reference=ref))
# ---- Paik 2012 Table 1: EP line, gene, MLS EP/+, MLS da>EP, ILS, p (da>EP vs EP/+). Males, 25C.
paik=[('GX193','CG10209',None),('GX2970','kis',(37.8,51.4,'<0.001')),('GX6561','kis',(36.6,45.3,'<0.001')),
('GX7554','dan',None),('GX8261','gug',(38.7,37.7,'0.293')),('GX8304','Sin3A',(50.5,57.2,'<0.001')),
('GX8403','RpL13A',(44.0,44.2,'0.687')),('GX21702','Rat1',(39.4,34.8,'<0.001')),('GX21702-1','sm',(40.4,52.1,'<0.001')),
('GX25754','CG4901',(37.5,34.6,'<0.001')),('GX31631','Thor',(46.2,46.7,'0.567')),('GX46252','mam',(43.3,41.8,'0.107')),
('EP(2)2559','CG3927',(31.4,34.9,'<0.001')),('GX822','CycG',(40.2,38.1,'0.420')),('GX11242','CycB3',(43.6,39.4,'<0.001')),
('GX4499','ImpL2',(39.8,45.7,'<0.001')),('GX47280-1','SIFR',(38.4,47.1,'<0.001')),('GX5503-1','Rapgap1',None),
('GX6589','cv-2',(34.6,34.8,'0.548')),('GX8277','gom',None),('GX8630','Lrch',(39.4,40.0,'0.673')),
('GX8689','vimar',(33.6,33.6,'0.474')),('GX16168','CalpA',(37.5,42.0,'<0.001')),('EP(2)2612','CG8155',(39.7,45.6,'<0.001')),
('GX48290','Dlc90F',(36.5,39.8,'0.002')),('GX1008','nemy',(33.0,35.3,'0.035')),('GX1008-1','CG42708',(40.4,40.3,'0.731')),
('GX4385','CG13890',(36.8,36.5,'0.297')),('GX8295','Arf51F',(35.2,33.9,'0.111')),('GX8331','CG33138',(41.9,46.4,'<0.001')),
('GX47642-1','CG10383',(42.0,47.2,'<0.001')),('GX56643','eco',(47.3,36.8,'<0.001')),('GX62810','fabp',(41.9,42.1,'0.219')),
('EP(3)1250','men',(39.5,52.4,'<0.001')),('EP(2)2086','CG30427',(38.1,44.9,'<0.001')),('GX26268','Atpalpha',(52.2,49.9,'0.012')),
('EP(3)3232','drip',(48.0,42.3,'<0.001')),('GX5503','PGRP-LF',(31.3,35.5,'<0.001')),('GX6548','PGRP-LC',None),
('GX1042','CG42268',(36.3,35.6,'0.606')),('GX2970-1','CG42663',(36.0,42.5,'<0.001')),('GX3571','Mbs',(55.9,47.2,'<0.001')),
('GX8400','CG5861',(40.3,37.3,'<0.001')),('GX47642','CG10916',(32.0,40.8,'<0.001')),('GX62808','CG5807',(47.5,42.6,'<0.001'))]
REFP='Paik D et al. (2012) Mech Ageing Dev 133:234 (PMC3359393)'
for ep,g,v in paik:
    if v is None:
        add('Paik2012_MAD',g,'overexpression',f'EP line {ep} driven by da-GAL4 (whole body, whole life)','not_assessable','', '','male','','','ubiquitous (da-GAL4)','no',
            'Lethal when driven by da-GAL4; no adult lifespan measured',REFP,'22366109',f'{g}|{ep}|male'); continue
    a,b,pv=v; eff=round(100*(b-a)/a,1)
    sig = pv.startswith('<') or float(pv)<0.05
    dirn = 'no_change' if not sig else ('increase' if b>a else 'decrease')
    note='Table 1; da>EP vs EP/+ log-rank.'
    if dirn!='no_change' and not pv.startswith('<'): note+=' Weak (p between 0.001 and 0.05; authors required p<0.001).'
    if g=='CG3927': note+=' Authors excluded: not longer-lived than da-GAL4/+ control.'
    add('Paik2012_MAD',g,'overexpression',f'EP line {ep} driven by da-GAL4 vs EP/+',dirn,'yes' if sig else 'no',pv,'male',eff,
        '% change in mean lifespan vs EP/+ (same insertion, no driver)','ubiquitous (da-GAL4)','no',note,REFP,'22366109',f'{g}|{ep}|male')
# ---- Copeland 2009 Table S1: da-GAL4 constitutive RNAi screen (lines not backcrossed). (gene,line,sex,eff,p) ; L=lethal, SL=semi-lethal
REFC='Copeland JM et al. (2009) Curr Biol 19:1591'
cop=[('CG9306','',[('M',22.1,'<0.0001'),('F',10.2,'0.0357')]),('CG32230','',[('M',31.7,'<0.0001'),('F',51.1,'<0.0001')]),
('CG2014','40165',[('M',22.0,'<0.0001'),('F',41.7,'<0.0001')]),('CG2014','50731',[('M',-21.0,'<0.0001'),('F',-4.3,'0.6232')]),
('CG2014','50730',[('M',-28.3,'<0.0001'),('F',6.9,'0.9518')]),('CG3192','',[('M','SL',''),('F',18.5,'<0.0001')]),
('CG9762','',[('M',90.9,'<0.0001'),('F',66.7,'<0.0001')]),('CG11913','',[('M',17.7,'0.0022'),('F',18.2,'0.0003')]),
('CG11455','',[('M',-30.0,'<0.0001'),('F',18.7,'<0.0001')]),('CG5718','42443',[('M',27.1,'0.0062'),('F',18.2,'0.0021')]),
('CG5718','34239',[('M',12.5,'0.9270'),('F',12.3,'0.0307')]),('CG4169','',[('M',-58.2,'<0.0001'),('F',-1.0,'0.3853')]),
('CG4769','',[('M','SL',''),('F',21.7,'<0.0001')]),('CG18809','',[('M',55.6,'<0.0001'),('F',78.0,'<0.0001')]),
('CG17280','',[('M',30.3,'0.0010'),('F',52.5,'<0.0001')]),('CG2249','',[('M',-0.9,'0.9022'),('F',57.3,'<0.0001')]),
('CG9065','',[('M',-33.3,'0.0270'),('F',-6.8,'0.8363')]),('CG5389','22112',[('M',49.7,'<0.0001'),('F',75.1,'<0.0001')]),
('CG5389','22111',[('M',54.9,'<0.0001'),('F',88.4,'<0.0001')])]
for g in 'CG12400 CG18624 CG12203 CG10219 CG6666 CG3612 CG6030'.split(): cop.append((g,'',[('M','SL',''),('F','SL','')]))
for g in ('CG6463 CG8844 CG10320 CG12079 CG5548 CG9140 CG2286 CG8680 CG6343 CG3944 CG9160 CG7122 CG3683 CG9172 CG1970 CG6020 '
          'CG6485 CG12859 CG17856 CG8764 CG3560 CG11015 CG9603 CG4412 CG9032 CG4692 CG8189 CG4307').split():
    cop.append((g,'',[('M','L',''),('F','L','')]))
for g,line,res in cop:
    for sx,e,pv in res:
        sex='male' if sx=='M' else 'female'; rid=f'{g}|{line or "line"}|{sex}'
        det=f'Respiratory-chain RNAi{" line "+line if line else ""} driven by da-GAL4 (whole body, whole life); not backcrossed'
        if e in ('L','SL'):
            add('Copeland2009_CurrBiol',g,'RNAi_knockdown',det,'not_assessable','','',sex,'','','ubiquitous (da-GAL4)','no',
                ('Lethal' if e=='L' else 'Semi-lethal (<20 adults)')+' during development; no lifespan measured',REFC,'19747824',rid); continue
        sig=pv.startswith('<') or float(pv)<0.05
        dirn='no_change' if not sig else ('increase' if e>0 else 'decrease')
        add('Copeland2009_CurrBiol',g,'RNAi_knockdown',det,dirn,'yes' if sig else 'no',pv,sex,e,'% change in mean lifespan vs da-GAL4/+',
            'ubiquitous (da-GAL4)','no','Table S1. Authors warn hybrid vigour may confound lines not confirmed with GeneSwitch.',REFC,'19747824',rid)
# ---- Ren 2009: adult-only ubiquitous GeneSwitch RNAi, males, 25 and 29C; no effect (Fig 3, S3).
REFR='Ren C, Finkel SE, Tower J (2009) Exp Gerontol 44:228'
for g,extra in (('Atg5',' One of two runs showed a 5.6% decrease, judged not reproducible by authors.'),('Atg7',' Developmental RNAi of Atg7 did shorten lifespan (not this row).'),
                ('Atg12',' One of two runs showed a 6.3% increase, judged not reproducible by authors.')):
    add('Ren2009_ExpGerontol',g,'RNAi_knockdown','Adult-only RNAi, Actin GeneSwitch (GS-Actin-255B) + RU486 vs no RU486','no_change','no','','male','','',
        'ubiquitous (Actin GeneSwitch)','yes','Text 3.2 and Fig 3: lifespan not altered (25C and 29C).'+extra,REFR,'18955...','')
    rows[-1]['source_record_id']=f'{g}|adult GeneSwitch|male'
df=pd.DataFrame(rows)[cols]
df.loc[df.source=='Ren2009_ExpGerontol','pmid']='18955126'
df.loc[df.gene_symbol_source=='Arf51F','evidence_text']+=' Mapping uncertain: paper calls it arf51F (old name of Arf6) but describes an ADP-ribosyltransferase.'
df.to_csv(OUTP+'paik_copeland_ren_lifespan_results.csv',index=False)
# ---- per-gene verdicts
d=pd.read_csv(P+'processed/all_experiments.csv',low_memory=False); f=d[d.species.str.contains('melanogaster',na=False)]
out=[]
for (src,fb,sym),g in df[df.lifespan_direction!='not_assessable'].groupby(['source','fbgn','gene_symbol_current']):
    dirs=set(g.lifespan_direction); sexes=set(g.sex)
    if dirs=={'no_change'}: v='no effect, both sexes tested' if sexes=={'male','female'} else 'no effect, males only tested'
    elif 'no_change' in dirs: v='mixed (effect in some tests only)'
    else: v='effect'
    prev=f[f.fbgn==fb].lifespan_direction.value_counts()
    out.append(dict(paper=src,gene=sym,fbgn=fb,verdict=v,results=';'.join(f'{r.sex}:{r.lifespan_direction}' for r in g.itertuples()),
        already_in_our_data='yes' if len(prev) else 'no',what_our_data_says=';'.join(f'{k}:{n}' for k,n in prev.items())))
for (src,fb,sym),g in df[df.lifespan_direction=='not_assessable'].groupby(['source','fbgn','gene_symbol_current']):
    if not any(o['fbgn']==fb and o['paper']==src for o in out):
        out.append(dict(paper=src,gene=sym,fbgn=fb,verdict='lethal, lifespan not measurable',results='',already_in_our_data='yes' if (f.fbgn==fb).any() else 'no',what_our_data_says=''))
O=pd.DataFrame(out).sort_values(['paper','verdict','gene']); O.to_csv(OUTP+'paik_copeland_ren_gene_verdicts.csv',index=False)
print(O.groupby(['paper','verdict']).size()); print(O[O.verdict.str.startswith('no effect')].to_string())
print('unmapped:',df[df.fbgn==''].gene_symbol_source.unique())
