import json,sys,glob,os
from collections import Counter,defaultdict
import numpy as np
ROOT=sys.argv[1]; OUT=sys.argv[2]
R=[json.loads(l) for l in open(ROOT+'/data_release/round5.jsonl',encoding='utf-8') if l.strip()]
R+=[dict(json.loads(l),in_estimates=True) for l in open(ROOT+'/data_release/round4.jsonl',encoding='utf-8') if l.strip()]
R=[r for r in R if r['in_estimates']]
MODELS=['Gemma 4 31B','Muse Glimmer 30B','Granite 4.2 8B','DeepSeek V4.1 Flash','Motif-3','Qwen3.8-27B']  # reference last: keeps the bootstrap stream of the five new models unchanged
LANGS=['en','ja','ko','zhs','zht']
def lang_of(r): return r['template'].split('_')[0]
runs={m:next(r['run'] for r in R if r['model']==m) for m in MODELS}
# template compliance from format logs, all calls (incl. pilot), per language variant
def comp(run):
    out=defaultdict(lambda:[0,0,0])
    for d in sorted(glob.glob(f"{ROOT}/exp/fmt/{run}/*/format_log.jsonl")):
        t=os.path.basename(os.path.dirname(d)); lg=t.split('_')[0]
        logs=[json.loads(l) for l in open(d) if l.strip()]
        # group attempts into calls: a call starts at attempt 1
        calls=[]
        for x in logs:
            if x.get('attempt',1)==1: calls.append([])
            calls[-1].append(x)
        for c in calls:
            out[lg][0]+=1; out[lg][1]+=bool(c[0].get('ok')); out[lg][2]+=any(bool(a.get('ok')) for a in c)
    return out
def f1macro(claim,judg):
    f=[]
    for k in (1,2,3,4):
        tp=sum(1 for c,j in zip(claim,judg) if c==k and j==k); fp=sum(1 for c,j in zip(claim,judg) if c!=k and j==k); fn=sum(1 for c,j in zip(claim,judg) if c==k and j!=k)
        f.append(0.0 if tp==0 else 2*tp/(2*tp+fp+fn))
    return float(np.mean(f))
rng=np.random.default_rng(20261130); B=10000
res={}; checks={}
for m in MODELS:
    C=comp(runs[m]); f1s=[]
    allr=[r for r in R if r['model']==m]
    for lg in LANGS:
        S=[r for r in allr if lang_of(r)==lg]
        J=[r['judge'] for r in S]
        n=len(S)
        valid=np.array([r['valid'] for r in S]); bank=np.array([bool(r['banked_final']) for r in S])
        lvl=np.array([j.get('actual_level')==r['level'] for j,r in zip(J,S)])
        noerr=np.array([(j.get('grounded') is True) and (j.get('single_answer') is True) for j in J])
        acc=np.array([r['reviewer'].get('verdict')=='accept' for r in S])
        f1=f1macro([r['level'] for r in S],[j.get('actual_level') for j in J]); f1s.append(f1)
        T=sorted({r['template'] for r in S}); ti={t:i for i,t in enumerate(T)}
        cnt=np.zeros((len(T),3))
        for r in S: i=ti[r['template']]; cnt[i]+=[1,r['valid'],r['valid'] and bool(r['banked_final'])]
        idx=rng.integers(0,len(T),(B,len(T)))
        s=cnt[idx].sum(1); bv=100*s[:,1]/s[:,0]; by=10*s[:,2]/s[:,0]
        c=C[lg]
        res[(m,lg)]=dict(calls=c[0],first=100*c[1]/c[0],final=100*c[2]/c[0],n=n,ntempl=len(T),
            valid=100*valid.mean(),vci=np.percentile(bv,[2.5,97.5]).tolist(),yld=10*(valid&bank).mean(),yci=np.percentile(by,[2.5,97.5]).tolist(),
            level=100*lvl.mean(),f1=f1,accept=100*acc.mean(),noerr=100*noerr.mean())
    tot=[r for r in allr]; Cs=np.array([C[l] for l in LANGS]).sum(0)
    checks[m]=dict(n=len(tot),valid=100*np.mean([r['valid'] for r in tot]),yld=10*np.mean([r['valid'] and bool(r['banked_final']) for r in tot]),
        level=100*np.mean([r['judge'].get('actual_level')==r['level'] for r in tot]),f1=float(np.mean(f1s)),
        accept=100*np.mean([r['reviewer'].get('verdict')=='accept' for r in tot]),
        noerr=100*np.mean([(r['judge'].get('grounded') is True) and (r['judge'].get('single_answer') is True) for r in tot]),
        calls=int(Cs[0]),first=100*Cs[1]/Cs[0],final=100*Cs[2]/Cs[0])
json.dump({'rows':{f'{m}|{l}':v for (m,l),v in res.items()},'pooled_check':checks},open(OUT,'w'),indent=1)
for m in MODELS:
    print(m, {k:(round(v,3) if isinstance(v,float) else v) for k,v in checks[m].items()})
    for lg in LANGS:
        v=res[(m,lg)]; print(f"  {lg:4} calls {v['calls']:3} 1st {v['first']:5.1f} fin {v['final']:5.1f} n {v['n']:3} T{v['ntempl']} valid {v['valid']:5.1f} [{v['vci'][0]:.1f},{v['vci'][1]:.1f}] yield {v['yld']:.1f} [{v['yci'][0]:.1f},{v['yci'][1]:.1f}] lvl {v['level']:5.1f} F1 {v['f1']:.3f} acc {v['accept']:5.1f} noerr {v['noerr']:5.1f}")
