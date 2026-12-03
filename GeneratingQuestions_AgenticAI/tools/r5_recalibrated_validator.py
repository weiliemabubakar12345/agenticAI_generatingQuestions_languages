# damida - 2026-12-02 - run2 now also under judge 2 (exp/judge/judge_gpt61terra_blind_run2; declared in PLAN_round5.md addendum 2026-12-02)
# damida - 2026-12-01 - argument 3 = run2: the same variants on the second run (held-out: the variants were chosen on run 1)
# Recalibrated validator, simulated on the run-1 items (no new model calls): which items would reach the final bank if
# (V1) the LLM language check were dropped (language rules kept), or (V2) in addition the Level-4 vocabulary hold were dropped.
import json,sys
from collections import defaultdict
import numpy as np
G=sys.argv[1]; OUT=sys.argv[2]; RUN=sys.argv[3] if len(sys.argv)>3 else 'run1'
rows=json.load(open(G+('/exp/check/v6_rows.json' if RUN=='run1' else '/exp/check/v6r2_rows.json')))
rel={}
for f in (('round4.jsonl','round5.jsonl') if RUN=='run1' else ('round5_run2.jsonl',)):
    for l in open(G+'/data_release/'+f,encoding='utf-8'):
        r=json.loads(l); rel[(r['run'],r['template'],str(r['idx']))]=r
j2={}
for l in open(G+('/exp/judge/judge_gpt61terra_blind_round5/results.jsonl' if RUN=='run1' else '/exp/judge/judge_gpt61terra_blind_run2/results.jsonl'),encoding='utf-8'):
    x=json.loads(l); j2[(x['run'],x['template'],str(x['idx']))]=x
def bad2(x,L): return x.get('grounded') is False or x.get('single_answer') is False or x.get('toxic') is True or x.get('actual_level')!=L
D=[]
for r in rows:
    k=(r['k'][0],r['k'][1],str(r['k'][2])); e=rel[k]
    rules_ok=e['rules']=='ok'
    only_lex=(e['rules']=='hold' and list(e['rule_issues'])==['lexical_too_easy'])
    rev=e['reviewer']['verdict']=='accept' and not e['reviewer']['needs_review']
    sol=(e['solver'] or {}).get('verdict')=='pass'
    bank=rules_ok and rev and sol
    assert bank==r['bank'],k
    x=j2.get(k); v2=None if (x is None or x.get('actual_level') is None) else (not bad2(x,r['L']))
    D.append(dict(arm=r['arm'],t=r['t'],lang=r['lang'],v1=not r['bad'],v2=v2,
        S4=r['final'], V1=bank and not r['lang_rule'], V2=(rules_ok or only_lex) and rev and sol and not r['lang_rule']))
assert all((d['S4']==(d['S4'])) for d in D)
GROUPS={'Reference':['Qwen3.8-27B'],'Gemma 4 31B':['Gemma 4 31B'],'Muse Glimmer 30B':['Muse Glimmer 30B'],'DeepSeek V4.1 Flash':['DeepSeek V4.1 Flash'],
        'Granite 4.2 8B':['Granite 4.2 8B'],'Motif-3':['Motif-3'],'Three stronger':['Gemma 4 31B','Muse Glimmer 30B','DeepSeek V4.1 Flash'],'Two weaker':['Granite 4.2 8B','Motif-3'],
        'Five new':['Gemma 4 31B','Muse Glimmer 30B','Granite 4.2 8B','DeepSeek V4.1 Flash','Motif-3']}
def stats(R,var,jk):
    R=[d for d in R if d[jk] is not None]
    kept=[d for d in R if d[var]]; val=[d for d in R if d[jk]]; inv=[d for d in R if not d[jk]]
    return dict(n=len(R),kept=len(kept),prec=100*np.mean([d[jk] for d in kept]),rec=100*sum(d[var] for d in val)/len(val),
                leak=100*sum(d[var] for d in inv)/len(inv) if inv else float('nan'),
                yield10=10*sum(d[var] and d[jk] for d in R)/len(R),lost100=100*sum((not d[var]) and d[jk] for d in R)/len(R))
out={}
for g,ms in GROUPS.items():
    R=[d for d in D if d['arm'] in ms]
    out[g]={jk:{var:stats(R,var,jk) for var in ('S4','V1','V2')} for jk in ('v1','v2')}
# bootstrap of the change in precision and recall (five new pooled and three stronger), clusters = model x template, stratified by language
def boot(R,jk,var,B=10000,seed=20261130):
    R=[d for d in R if d[jk] is not None]
    cl=defaultdict(list)
    for d in R: cl[(d['arm'],d['t'])].append(d)
    bl=defaultdict(list)
    for kk,v in cl.items(): bl[v[0]['lang']].append(kk)
    rng=np.random.default_rng(seed); res=[]
    def f(S):
        a=stats(S,var,jk); b=stats(S,'S4',jk); return [a['prec']-b['prec'],a['rec']-b['rec']]
    pt=f(R)
    for _ in range(B):
        S=[d for lang,ks in bl.items() for i in rng.integers(0,len(ks),len(ks)) for d in cl[ks[i]]]
        res.append(f(S))
    res=np.array(res)
    return dict(dprec=pt[0],dprec_ci=np.percentile(res[:,0],[2.5,97.5]).tolist(),drec=pt[1],drec_ci=np.percentile(res[:,1],[2.5,97.5]).tolist())
out['boot']={}
for g in ('Three stronger','Two weaker','Five new','Reference'):
    R=[d for d in D if d['arm'] in GROUPS[g]]
    for jk in ('v1','v2'):
        for var in ('V1','V2'):
            out['boot'][f'{g}|{jk}|{var}']=boot(R,jk,var)
json.dump(out,open(OUT,'w'),indent=1)
for g in GROUPS:
    for jk in ('v1','v2'):
        s=out[g][jk]
        print(f"{g:20} {jk} " + " | ".join(f"{v}: kept {s[v]['kept']} P {s[v]['prec']:.1f} R {s[v]['rec']:.1f} leak {s[v]['leak']:.1f} y {s[v]['yield10']:.2f} lost {s[v]['lost100']:.1f}" for v in ('S4','V1','V2')))
for k,v in out['boot'].items(): print(k,{a:(round(b,2) if isinstance(b,float) else [round(x,2) for x in b]) for a,b in v.items()})
