"""Build the India CCTS obligated-entity dataset from the three Gazette notifications.
Run from the repository root:  python src/build_india_ccts.py
Needs `pdftotext` (poppler-utils). Output: data/processed/india/india_ccts_obligated_entities.csv/.xlsx
"""
import os, subprocess
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
RAW=os.path.join(ROOT,'data','raw','india'); OUT=os.path.join(ROOT,'data','processed','india')
os.makedirs(OUT,exist_ok=True)
_PDF={'dab263a1-266804.txt':'GSR_739E_2025-10-08_266804.pdf','78452a6b-269375.txt':'GSR_25E_2026-01-13_269375.pdf','61806934-276352.txt':'GSR_794E_2026-09-07_276352.pdf'}
for _t,_p in _PDF.items():
    subprocess.run(['pdftotext','-layout',os.path.join(RAW,_p),os.path.join(OUT,_t)],check=True)
os.chdir(OUT)
import re, pandas as pd, numpy as np
REG=re.compile(r'\b([A-Z]{2,3}OE\d{3}[A-Z]{2})\b')
NUM=re.compile(r'^(-|[\d,]+(?:\.\d+)?)$')
# Hindi header line numbers (1-based) -> English sub-sector, per file (from inspection)
SUB={'dab263a1-266804.txt':{128:'Smelter',156:'Alumina refinery',199:'Portland Pozzolana Cement',547:'Ordinary Portland Cement',738:'Composite cement',758:'Clinkerization',779:'White cement',789:'Grinding unit',1249:'(sector header)',1250:'Integrated plant',1355:'RCF-based / imported pulp',1493:'Agro-based plant',1517:'Specialty paper plant'},
     '78452a6b-269375.txt':{82:'Secondary aluminium',123:'Petroleum refinery',335:'Petrochemical (cracker)',455:'Spinning',884:'Processing',1396:'Composite textile'},
     '61806934-276352.txt':{88:'Petroleum refinery',261:'Spinning',634:'Processing',1032:'Composite textile'}}
SECTOR={'ALM':'Aluminium','CMT':'Cement','CGU':'Cement','CNA':'Chlor-alkali','PNP':'Pulp and paper','PN':'Pulp and paper','REF':'Petroleum refinery','PC':'Petrochemical','TXT':'Textile'}
def parse(fn,src,order):
    L=open(fn,encoding='utf-8').read().split('\n'); hdr=SUB[fn]; seen={}; rows={}
    for i,l in enumerate(L,1):
        r=REG.search(l)
        if not r: continue
        reg=r.group(1)
        isref=reg.startswith('REF'); need=5 if isref else 4
        nums=[t.strip(';,') for t in l[r.end():].split() if NUM.match(t.strip(';,'))]
        if len(nums)==need-1 and '-' not in nums:   # 2025-26 '-' printed on a wrapped line
            nums=nums[:-1]+['-']+nums[-1:]
        j=i
        while len(nums)<need and j<i+3:
            nums+=[t.strip(';,') for t in L[j].split() if NUM.match(t.strip(';,'))]; j+=1
        nums=nums[:need]
        nrgf=None
        if isref: nrgf=nums[1]; nums=[nums[0]]+nums[2:]
        first = reg not in seen; seen[reg]=1
        hs=[k for k in hdr if k<=i]
        sub=hdr[max(hs)] if (first and hs) else None
        rec=rows.get(reg,{})
        if first: rec['subsector']=sub
        if not first:  # English half: capture name
            ctx=' '.join(L[max(0,i-4):i]+[l[:r.start()]])
            nm=re.sub(r'\s+',' ',''.join(c for c in ctx if ord(c)<128))
            nm=re.split(r'(?:^|\s)\d{1,3}\.\s',nm)[-1]
            rec['name_address']=nm.strip(' ,-')[-200:]
        rec.update(nrgf_factor=nrgf,reg_no=reg,base_output_t=nums[0],base_intensity=nums[1],target_2025_26=nums[2],target_2026_27=nums[3],source=src,order=order)
        rows[reg]=rec
    return pd.DataFrame(rows.values())
d=pd.concat([parse('dab263a1-266804.txt','G.S.R. 739(E), 8 Oct 2025',1),parse('78452a6b-269375.txt','G.S.R. 25(E), 13 Jan 2026',2),parse('61806934-276352.txt','G.S.R. 794(E), 7 Sep 2026',3)])
d=d.sort_values('order').drop_duplicates('reg_no',keep='last')   # later notifications supersede
d['sector']=d.reg_no.str.extract(r'^([A-Z]+?)OE')[0].map(SECTOR)
d.loc[d.sector=='Chlor-alkali','subsector']='Chlor-alkali'
d.loc[d.sector=='Petroleum refinery','subsector']='Petroleum refinery'
d['nrgf_factor']=pd.to_numeric(d['nrgf_factor'],errors='coerce')
d['output_unit']=np.where(d.sector=='Petroleum refinery','MBBLS crude throughput (intensity per MBBLS x NRGF)','tonne equivalent product')
d['state_code']=d.reg_no.str[-2:]
for c in ['base_output_t','base_intensity','target_2025_26','target_2026_27']:
    d[c]=pd.to_numeric(d[c].str.replace(',',''),errors='coerce')
d['cut_2026_27_pct']=(1-d.target_2026_27/d.base_intensity)*100
scale=d.base_output_t*d.nrgf_factor.fillna(1)
d['required_reduction_tCO2e_2026_27']=(d.base_intensity-d.target_2026_27)*scale
d['baseline_emissions_tCO2e']=d.base_intensity*scale
cols=['reg_no','sector','subsector','state_code','name_address','base_output_t','output_unit','nrgf_factor','base_intensity','target_2025_26','target_2026_27','cut_2026_27_pct','baseline_emissions_tCO2e','required_reduction_tCO2e_2026_27','source']
d=d[cols].sort_values(['sector','subsector','reg_no']).reset_index(drop=True)
d.to_csv('india_ccts_obligated_entities.csv',index=False)
print(len(d)); print(d.groupby(['sector','subsector'],dropna=False).size().to_string())
print(d[['base_output_t','base_intensity','target_2025_26','target_2026_27']].isna().sum().to_string())
print('target>baseline rows:',(d.target_2026_27>d.base_intensity).sum(),' 25-26>baseline:',(d.target_2025_26>d.base_intensity).sum(),' 26-27>25-26:',(d.target_2026_27>d.target_2025_26).sum())
print(d.cut_2026_27_pct.describe().round(2).to_string())
