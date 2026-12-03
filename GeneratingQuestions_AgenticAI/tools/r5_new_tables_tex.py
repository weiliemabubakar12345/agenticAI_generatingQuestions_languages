import json,sys
from decimal import Decimal,ROUND_HALF_UP
S=sys.argv[1]
def r(v,p=1):
    s=str(Decimal(repr(round(v,9))).quantize(Decimal(1).scaleb(-p),rounding=ROUND_HALF_UP))
    return s
def sg(v,p=1):
    s=r(v,p); return ('$+$'+s) if not s.startswith('-') else ('$-$'+s[1:])
def ci(a,b,p=1):
    f=lambda x:(('$-$'+r(x,p)[1:]) if r(x,p).startswith('-') else r(x,p))
    return f'[{f(a)}, {f(b)}]'
def pv(p):
    return '$<$0.001' if p<0.001 else (r(p,3) if p<0.01 else r(p,2))
SH={'Gemma 4 31B':'Gemma','Muse Glimmer 30B':'Muse','Granite 4.2 8B':'Granite','DeepSeek V4.1 Flash':'DeepSeek','Motif-3':'Motif-3'}
# pairs
P=json.load(open(S+'/bylang/pairs.json'))
L=[r'\begin{table}[htbp]',
r'\caption{Paired differences among the five new generators (first minus second model). Valid share in points, yield in valid bank items per 10 written; brackets: 95\% cluster-bootstrap intervals, paired by template; $p$ Holm-adjusted over the ten pairs of a measure.}\label{tab:pairs}',
r'\footnotesize',r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
r'Pair & Valid share $\Delta$ & $p_\text{Holm}$ & Yield $\Delta$ & $p_\text{Holm}$ \\',r'\midrule']
for x in P:
    v,y=x['valid'],x['yield']
    L.append(f"{SH[x['a']]} -- {SH[x['b']]} & {sg(v['diff'])} {ci(*v['ci'])} & {pv(v['p_holm'])} & {sg(y['diff'])} {ci(*y['ci'])} & {pv(y['p_holm'])} \\\\")
L+= [r'\botrule',r'\end{tabular}',
r'\tabnote{Run~1, Sonnet as judge, items outside the pilot. Point differences from all items; intervals and $p$ from the 39 templates that every model covers (10,000 resamples, stratified by language, seed 20261130; Section~\ref{sec:stats}).}',
r'\end{table}']
open(S+'/bylang/pairs.tex','w').write('\n'.join(L)+'\n')
# human checks
H=json.load(open(S+'/bylang/humanchk.json'))
NM={'Rule checks (no flag)':'Rule checks: no flag','LLM reviewer (accept)':'LLM reviewer: accept','Blind solver (pass)':'Blind solver: pass',
'Bank, S3 (before language gate)':'Pipeline: bank (S3)','Final bank, S4':'Pipeline: final bank (S4)',
'Judge 1, Sonnet (content-valid)':'Judge 1 (Sonnet): content-valid','Judge 2, gpt-6.1-terra (content-valid)':'Judge 2 (gpt-6.1-terra): content-valid'}
L=[r'\begin{table}[htbp]',
r'\caption{The automatic checks against the native raters on the 80 sampled items. Reference: the rater chose the key and found exactly one correct option (content-valid; 72 of 80 items).}\label{tab:humanchecks}',
r'\footnotesize',r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',
r'Check (verdict counted as a pass) & Passed & Precision (\%) & Recall (\%) & Agreement (\%) & $\kappa$ \\',r'\midrule']
for i,x in enumerate(H):
    if i in (3,5): L.append(r'\midrule')
    L.append(f"{NM[x['check']]} & {x['passed']} & {r(x['prec'])} & {r(x['rec'])} & {r(x['agree'])} & {r(x['kappa'],2)} \\\\")
L+=[r'\botrule',r'\end{tabular}',
r"\tabnote{Each check is counted on all 80 items with its own verdict, whether or not an earlier check stopped the item; the two pipeline rows are the decisions of the validator. Precision: share of passed items that the rater found content-valid. Recall: share of the 72 content-valid items that passed. $\kappa$: Cohen's $\kappa$ with the rater; with 8 content-invalid items, all $\kappa$ are imprecise.}",
r'\end{table}']
open(S+'/bylang/humanchk.tex','w').write('\n'.join(L)+'\n')
# diversity
D=json.load(open(S+'/bylang/divers.json'))
L=[r'\begin{table}[htbp]',
r'\caption{Similarity of the stimuli within a template: distinct stimuli, mean pairwise similarity and near-duplicate pairs per generator.}\label{tab:diversity}',
r'\footnotesize',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',
r'Generator & Written & Distinct stimuli & Per 10 written & Mean similarity (\%) & Near-duplicate pairs (\%) \\',r'\midrule']
for m,x in D.items():
    L.append(f"{m} & {x['written']} & {x['distinct']} & {r(x['distinct_per10'])} & {r(x['mean_sim'])} & {r(x['near'])} \\\\")
L+=[r'\botrule',r'\end{tabular}}',
r'\tabnote{Items outside the pilot. Stimuli are compared within each template after collapsing white space and case; similarity is the Jaccard index of the sets of character trigrams of two distinct stimuli, averaged over the pairs of a template and then over the templates with at least two distinct stimuli. Near-duplicate: similarity of at least 0.5. A passage that carries several questions counts as one stimulus.}',
r'\end{table}']
open(S+'/bylang/divers.tex','w').write('\n'.join(L)+'\n')
print(open(S+'/bylang/pairs.tex').read()); print(open(S+'/bylang/humanchk.tex').read()); print(open(S+'/bylang/divers.tex').read())
