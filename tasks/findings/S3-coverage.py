import json, pandas as pd, collections
from pathlib import Path
from t2 import config
from t2.style.features import build_jobs
import t2.style.audio_align as AA
gold=config.data_root()/'style'/'gold-set.json'; index=config.data_root()/'datasets'/'ch-index.parquet'
d=pd.read_parquet(r'F:\transcriber-2\style\features.parquet')
jobs_a=build_jobs(gold,index,tier=None,limit=None,mode='audio',stems_only=True)
jobs_c=build_jobs(gold,index,tier=None,limit=None,mode='chart',stems_only=False)
aud_ids={j['id'] for j in jobs_a}; chart_ids={j['id'] for j in jobs_c}
print('chart songs',len(chart_ids),'audio-eligible songs',len(aud_ids))
res={}
for l in open(r'F:\transcriber-2\style\features-cache\audio.jsonl',encoding='utf-8'):
    r=json.loads(l); res[r['id']]=r
errs={i:r['error'] for i,r in res.items() if r.get('error')}
print('audio.jsonl songs',len(res),'with error',len(errs))
for i,e in errs.items(): print('ERR',i,'|',str(e)[:300])
stemfiles={j['id']:(json.loads(j['stem_files']) if isinstance(j.get('stem_files'),str) else j.get('stem_files')) for j in jobs_a}
d['has_aud']=d['aud_stem'].notna()
def cause(r):
    if r.has_aud: return 'has aud features'
    sid=r['id']
    if sid not in aud_ids: return 'song has no stems (not audio-eligible)'
    if sid in errs: return 'song errored'
    if sid not in res: return 'audio-eligible but not in audio.jsonl (not run)'
    part=r['part']
    if part not in AA.STEM_OF: return 'part has no stem mapping ('+str(part)+')'
    sf=stemfiles.get(sid) or {}
    if AA.STEM_OF[part] not in sf: return 'chart instrument has no stem'
    return 'mapped, stem listed, but no result (unreadable/empty stem or other)'
d['cause']=d.apply(cause,axis=1)
print(d['cause'].value_counts())
print(d.groupby(['tier','cause']).size())
for t in (1,2):
    s=d[d.tier==t]; print('tier',t,'rows',len(s),'with aud',s.has_aud.mean().round(3),'songs',s.id.nunique())
t1=d[d.tier==1]; ids=t1.id.unique()
print('tier1 songs',len(ids),'audio-eligible',len([i for i in ids if i in aud_ids]),'songs with >=1 aud row',t1[t1.has_aud].id.nunique())
print(d[~d.has_aud].groupby('part').size().sort_values(ascending=False).head(12))
print(d[(~d.has_aud)&(d.cause.str.startswith('mapped'))].head(10)[['id','part','difficulty','tier']])
print('----- extra')
b=d[(~d.has_aud)&(d.part=='bass')&(d.cause=='chart instrument has no stem')]
bs=b.drop_duplicates('id')
print('bass songs with no aud',len(bs),'of which have rhythm stem but no bass stem:',sum(1 for i in bs.id if 'rhythm' in (stemfiles.get(i) or {}) and 'bass' not in (stemfiles.get(i) or {})))
print('  of which have a guitar/drums stem only (no bass or rhythm):',sum(1 for i in bs.id if not ({'bass','rhythm'} & set(stemfiles.get(i) or {}))))
g=d[(~d.has_aud)&(d.part=='guitar')&(d.cause=='chart instrument has no stem')].drop_duplicates('id')
print('guitar no-stem songs',len(g))
r=d[(d.cause.str.startswith('mapped'))]
for i in r.id.unique():
    print('UNEXPL',i,stemfiles.get(i))
# chart errors
n=0
for l in open(r'F:\transcriber-2\style\features-cache\chart.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j.get('error'): n+=1; print('CHARTERR',j['id'],str(j['error'])[:120])
print('chart errors',n)
