# 2026-12-02: declared analyses 3 and 4 of PLAN_round5.md addendum 2026-12-02: judge 2 on all of run 2.
import json,sys
from collections import defaultdict
import numpy as np
from scipy.stats import kendalltau
G=sys.argv[1]
def load(f):
    d={}
    for l in open(f,encoding='utf-8'):
        x=json.loads(l); d[(x['run'],x['template'],str(x['idx']))]=x
    return d
j2_r2=load(G+'/exp/judge/judge_gpt61terra_blind_run2/results.jsonl')
j2_r1=load(G+'/exp/judge/judge_gpt61terra_blind_round5/results.jsonl')
def v2(x,L): return not (x.get('grounded') is False or x.get('single_answer') is False or x.get('toxic') is True or x.get('actual_level')!=L)
rows=[json.loads(l) for l in open(G+'/data_release/round5_run2.jsonl',encoding='utf-8')]
by=defaultdict(list); ag=[]
parse_fail=0
for r in rows:
    k=(r['run'],r['template'],str(r['idx'])); x=j2_r2.get(k)
    if x is None or x.get('actual_level') is None: parse_fail+=1; continue
    L=r['level'] if isinstance(r['level'],int) else int(str(r['level'])[-1])
    a=bool(r['valid']); b=v2(x,L)
    by[r['model']].append((a,b)); ag.append((a,b))
def kappa(a,b):
    a=np.array(a);b=np.array(b);po=(a==b).mean();pe=sum((a==c).mean()*(b==c).mean() for c in (True,False));return (po-pe)/(1-pe)
out={'n_rated':len(ag),'n_missing_or_unparsed':parse_fail,'agree_pct':100*np.mean([a==b for a,b in ag]),'kappa':kappa([a for a,_ in ag],[b for _,b in ag]),
     'valid_s1_pct':100*np.mean([a for a,_ in ag]),'valid_j2_pct':100*np.mean([b for _,b in ag])}
out['per_model']={m:dict(n=len(v),sonnet=100*np.mean([a for a,_ in v]),judge2=100*np.mean([b for _,b in v]),kappa=kappa([a for a,_ in v],[b for _,b in v])) for m,v in by.items()}
# run 1 judge-2 valid share per model (rows of round4/round5 in the main results)
r1=defaultdict(list)
for f in ('round4.jsonl','round5.jsonl'):
    for l in open(G+'/data_release/'+f,encoding='utf-8'):
        r=json.loads(l)
        if not r.get('in_estimates',r.get('in_main_results',False)): continue
        x=j2_r1.get((r['run'],r['template'],str(r['idx'])))
        if x is None or x.get('actual_level') is None: continue
        L=r['level'] if isinstance(r['level'],int) else int(str(r['level'])[-1])
        r1[r['model']].append(v2(x,L))
out['run1_judge2_valid']={m:100*np.mean(v) for m,v in r1.items()}
ms=sorted(by)
t=lambda a,b: kendalltau(a,b)[0]
out['tau_run2_vs_run1_judge2']=t([out['per_model'][m]['judge2'] for m in ms],[out['run1_judge2_valid'].get(m,np.nan) for m in ms])
out['tau_run2_judge2_vs_judge1']=t([out['per_model'][m]['judge2'] for m in ms],[out['per_model'][m]['sonnet'] for m in ms])
json.dump(out,open(G+'/exp/check/r5_judge2_run2.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
