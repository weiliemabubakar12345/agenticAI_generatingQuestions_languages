import json,sys,itertools
import numpy as np
ROOT=sys.argv[1]; OUT=sys.argv[2]
R=[json.loads(l) for l in open(ROOT+'/data_release/round5.jsonl',encoding='utf-8') if l.strip()]
R=[r for r in R if r['in_estimates']]
M=['Gemma 4 31B','Muse Glimmer 30B','Granite 4.2 8B','DeepSeek V4.1 Flash','Motif-3']
T=sorted({r['template'] for r in R})
cnt={m:{t:np.zeros(3) for t in T} for m in M}
for r in R: cnt[r['model']][r['template']]+=[1,r['valid'],r['valid'] and bool(r['banked_final'])]
common=[t for t in T if all(cnt[m][t][0]>0 for m in M)]
print('common',len(common),[t for t in T if t not in common])
C={m:np.array([cnt[m][t] for t in common]) for m in M}
tot={m:np.array([cnt[m][t] for t in T]).sum(0) for m in M}
strata=[[i for i,t in enumerate(common) if t.startswith(l+'_')] for l in ['en','ja','ko','zhs','zht']]
rng=np.random.default_rng(20261130); B=10000
draws=np.concatenate([rng.choice(s,(B,len(s)),replace=True) for s in strata],axis=1)
boot={m:C[m][draws].sum(1) for m in M}   # B x 3
def stat(s): return np.stack([100*s[...,1]/s[...,0], 10*s[...,2]/s[...,0]],-1)
bs={m:stat(boot[m]) for m in M}; pt={m:stat(tot[m]) for m in M}
res=[]
for a,b in itertools.combinations(M,2):
    row={'a':a,'b':b}
    for k,name in enumerate(['valid','yield']):
        d=bs[a][:,k]-bs[b][:,k]
        row[name]=dict(diff=float(pt[a][k]-pt[b][k]),ci=np.percentile(d,[2.5,97.5]).tolist(),p=float(min(1,2*min((d<=0).mean(),(d>=0).mean()))))
    res.append(row)
for name in ['valid','yield']:
    ps=[r[name]['p'] for r in res]; order=np.argsort(ps); run=0; k=len(ps)
    for rank,i in enumerate(order):
        run=max(run,min(1,(k-rank)*ps[i])); res[i][name]['p_holm']=float(run)
json.dump(res,open(OUT,'w'),indent=1)
for r in res:
    v,y=r['valid'],r['yield']
    print(f"{r['a'][:8]:8} - {r['b'][:8]:8} valid {v['diff']:+6.1f} [{v['ci'][0]:+.1f},{v['ci'][1]:+.1f}] p {v['p']:.4f} holm {v['p_holm']:.4f} | yield {y['diff']:+.2f} [{y['ci'][0]:+.2f},{y['ci'][1]:+.2f}] p {y['p']:.4f} holm {y['p_holm']:.4f}")
