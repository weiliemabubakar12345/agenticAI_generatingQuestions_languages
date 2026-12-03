# Survey 4 with three raters per set: agreement between raters (declared analysis 5, extended to Fleiss kappa)
# and, added after the extra responses arrived, a majority-of-three human reference.
import sys, json, itertools
from pathlib import Path
import numpy as np
G=sys.argv[1]; RESP=sys.argv[2]; OUT=sys.argv[3]
sys.path.insert(0, G+'/tools')
import score_survey_round2 as S
key=json.loads(Path(G+'/../paper_r5/survey4/PRIVATE_answer_key.json').read_text(encoding='utf-8'))
sets=S.parse(S.read_tables([Path(RESP)]),key)
assert all(len(v)==3 and all(x['complete'] for x in v) for v in sets.values()), {s:len(v) for s,v in sets.items()}
items=[]
for iid,k in key.items():
    rs=[S.norm(x['ratings'][iid],k) for x in sets[k['set']]]
    items.append(dict(id=iid,set=k['set'],group=k['group'],model=k['model'],claimed=k['claimed_level'],judge_cv=S.judge_content(k),
        judge_level=k['judge'].get('level'),cv=[r['content_valid'] for r in rs],lv=[r['rlevel'] for r in rs],valid=[r['valid'] for r in rs]))
def fleiss(mat):  # mat: n_items x categories counts
    mat=np.asarray(mat,float); n=mat.sum(1)[0]; N=len(mat)
    p=mat.sum(0)/(N*n); P=((mat**2).sum(1)-n)/(n*(n-1)); Pb=P.mean(); Pe=(p**2).sum()
    return (Pb-Pe)/(1-Pe)
out={}
cvm=[[sum(i['cv']),3-sum(i['cv'])] for i in items]
lvm=[[i['lv'].count(L) for L in (1,2,3,4)] for i in items]
out['fleiss_cv']=fleiss(cvm); out['fleiss_level']=fleiss(lvm)
out['all3_agree_cv']=100*np.mean([len(set(i['cv']))==1 for i in items])
out['all3_agree_level']=100*np.mean([len(set(i['lv']))==1 for i in items])
pw=[]
for a,b in itertools.combinations(range(3),2):
    pw.append(S.wkappa([i['lv'][a] for i in items],[i['lv'][b] for i in items]))
out['mean_pair_wkappa_level']=float(np.mean(pw))
pk=[S.kappa([i['cv'][a] for i in items],[i['cv'][b] for i in items]) for a,b in itertools.combinations(range(3),2)]
out['pair_kappa_cv']=pk
# per rater
out['rater_cv_share']=[100*np.mean([i['cv'][r] for i in items]) for r in range(3)]
# majority
for i in items:
    i['maj_cv']=sum(i['cv'])>=2
    i['maj_valid']=sum(i['valid'])>=2
rows=[dict(set=i['set'],group=i['group'],content_valid=i['maj_cv'],valid=i['maj_valid']) for i in items]
for name in ('content_valid','valid'):
    st=[r for r in rows if r['group']=='stronger']; wk=[r for r in rows if r['group']=='weaker']
    f=lambda r:r[name]; a,b=S.share(st,f),S.share(wk,f)
    lo,hi,pv=S.boot(rows,lambda X:(S.share([r for r in X if r['group']=='stronger'],f) or 0)-(S.share([r for r in X if r['group']=='weaker'],f) or 0),lambda r:(r['set'],r['group']))
    from math import comb
    ks,kw=sum(map(f,st)),sum(map(f,wk))
    def fisher(a,n1,b,n2):
        K=a+b;N=n1+n2;P=lambda x:comb(n1,x)*comb(n2,K-x)/comb(N,K);p0=P(a)
        return sum(P(x) for x in range(max(0,K-n2),min(n1,K)+1) if P(x)<=p0*(1+1e-9))
    out['majority_'+name]=dict(stronger=a,weaker=b,k_s=ks,k_w=kw,diff=a-b,ci=[lo,hi],p=pv,p_fisher=fisher(ks,40,kw,40))
h=[i['maj_cv'] for i in items]; j=[i['judge_cv'] for i in items]
out['majority_vs_judge']=dict(agree=100*np.mean([x==y for x,y in zip(h,j)]),kappa=S.kappa(h,j),both=sum(x and y for x,y in zip(h,j)),
  only_h=sum(x and not y for x,y in zip(h,j)),only_j=sum(y and not x for x,y in zip(h,j)),neither=sum(not x and not y for x,y in zip(h,j)))
lvmaj=[]
for i in items:
    c=[i['lv'].count(L) for L in (1,2,3,4)]; m=max(c)
    lvmaj.append((c.index(m)+1) if m>=2 else int(np.median(i['lv'])))
out['majority_level_vs_claimed']=100*np.mean([l==i['claimed'] for l,i in zip(lvmaj,items)])
out['n_items_majority_cv']=int(sum(h))
out['per_item']=[{k:v for k,v in i.items()} for i in items]
json.dump(out,open(OUT,'w'),indent=1,default=str)
for k,v in out.items():
    if k!='per_item': print(k, v if not isinstance(v,float) else round(v,3))
