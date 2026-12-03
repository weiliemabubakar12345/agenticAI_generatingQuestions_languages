import json,sys,re,itertools
from collections import defaultdict
import numpy as np
ROOT=sys.argv[1]; OUT=sys.argv[2]
R=[json.loads(l) for l in open(ROOT+'/data_release/round5.jsonl',encoding='utf-8') if l.strip()]
R=[r for r in R if r['in_estimates']]
M=['Gemma 4 31B','Muse Glimmer 30B','Granite 4.2 8B','DeepSeek V4.1 Flash','Motif-3']
norm=lambda s:re.sub(r'\s+',' ',str(s or '')).strip().lower()
def grams(s,n=3):
    return {s[i:i+n] for i in range(max(1,len(s)-n+1))}
out={}
for m in M:
    by=defaultdict(set)
    for r in R:
        if r['model']==m: by[r['template']].add(norm(r['item'].get('text')))
    tm,near,npairs,dist,written=[],0,0,0,0
    written=sum(1 for r in R if r['model']==m)
    dist=sum(len(v) for v in by.values())
    for t,st in by.items():
        st=sorted(st); G=[grams(s) for s in st]
        if len(st)<2: continue
        js=[len(a&b)/len(a|b) for a,b in itertools.combinations(G,2)]
        tm.append(np.mean(js)); near+=sum(j>=0.5 for j in js); npairs+=len(js)
    out[m]=dict(written=written,distinct=dist,distinct_per10=10*dist/written,mean_sim=100*float(np.mean(tm)),near=100*near/npairs,pairs=npairs,templates=len(tm))
    print(m,{k:round(v,2) if isinstance(v,float) else v for k,v in out[m].items()})
json.dump(out,open(OUT,'w'),indent=1)
