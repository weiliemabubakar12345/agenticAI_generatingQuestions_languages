import json,sys
import numpy as np
ROOT=sys.argv[1]; OUT=sys.argv[2]; REF=sys.argv[3] if len(sys.argv)>3 else 'primary'; THREE=sys.argv[4] if len(sys.argv)>4 else None
R={(r['run'],r['template'],str(r['idx'])):r for r in map(json.loads,open(ROOT+'/data_release/round5.jsonl',encoding='utf-8'))}
J2={}
for l in open(ROOT+'/exp/judge/judge_gpt61terra_blind_round5/results.jsonl',encoding='utf-8'):
    if l.strip():
        x=json.loads(l); J2[(x['run'],x['template'],str(x['idx']))]=x
S=[json.loads(l) for l in open(ROOT+'/data_release/survey4_ratings.jsonl',encoding='utf-8') if l.strip()]
if REF=='majority':
    M={x['id']:x['maj_cv'] for x in json.load(open(THREE))['per_item']}
    h=np.array([M[s['survey_item']] for s in S])
else:
    h=np.array([s['human_content_valid'] for s in S])
def kap(a,b):
    a=np.asarray(a,bool); b=np.asarray(b,bool); po=(a==b).mean(); pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean())
    return (po-pe)/(1-pe) if pe<1 else float('nan')
checks={}
k=lambda s:(s['run'],s['template'],str(s['idx']))
checks['Rule checks (no flag)']=[R[k(s)]['rules']=='ok' for s in S]
checks['LLM reviewer (accept)']=[R[k(s)]['reviewer']['verdict']=='accept' for s in S]
checks['Blind solver (pass)']=[R[k(s)]['solver']['verdict']=='pass' for s in S]
checks['Bank, S3 (before language gate)']=[bool(s['banked_s3']) for s in S]
checks['Final bank, S4']=[bool(R[k(s)]['banked_final']) for s in S]
checks['Judge 1, Sonnet (content-valid)']=[bool(s['judge_content_valid']) for s in S]
j2=[J2.get(k(s)) for s in S]; print('j2 missing',sum(x is None for x in j2))
checks['Judge 2, gpt-6.1-terra (content-valid)']=[bool(x and x.get('grounded') is True and x.get('single_answer') is True) for x in j2]
# sanity: S3 flag equals rules ok & reviewer accept & no code-gate hold & solver pass
out=[]
print('human cv',h.sum(),'/',len(h))
for name,v in checks.items():
    v=np.array(v)
    row=dict(check=name,passed=int(v.sum()),prec=100*h[v].mean(),rec=100*v[h].mean(),agree=100*(v==h).mean(),kappa=float(kap(v,h)),
             both=int((v&h).sum()),only_h=int((~v&h).sum()),only_c=int((v&~h).sum()),neither=int((~v&~h).sum()))
    out.append(row)
    print(f"{name:40} pass {row['passed']:2} prec {row['prec']:5.1f} rec {row['rec']:5.1f} agree {row['agree']:5.1f} kappa {row['kappa']:.2f}  [{row['both']},{row['only_h']},{row['only_c']},{row['neither']}]")
json.dump(out,open(OUT,'w'),indent=1)
