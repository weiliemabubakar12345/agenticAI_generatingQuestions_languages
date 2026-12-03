import json,sys
from decimal import Decimal,ROUND_HALF_UP
d=json.load(open(sys.argv[1]))['rows']
def r(v,p=1):
    q=Decimal(1).scaleb(-p)
    return str(Decimal(repr(round(v,9))).quantize(q,rounding=ROUND_HALF_UP))
MODELS=['Qwen3.8-27B','Gemma 4 31B','Muse Glimmer 30B','Granite 4.2 8B','DeepSeek V4.1 Flash','Motif-3']
LN={'en':'English','ja':'Japanese','ko':'Korean','zhs':'Chinese (S)','zht':'Chinese (T)'}
L=[]
L.append(r'\begin{table}[htbp]')
L.append(r'\caption{Results per model and language (four levels pooled): the reference and the five new generators. Valid share and yield with 95\% cluster-bootstrap intervals over the templates of the language.}\label{tab:bylang}')
L.append(r'\footnotesize\setlength{\tabcolsep}{4pt}')
L.append(r'\resizebox{\textwidth}{!}{%')
L.append(r'\begin{tabular}{@{}llrrrrrrrr@{}}')
L.append(r'\toprule')
L.append(r'Model & Language & Items & Templ.\ (\%) & Valid share (\%) & Yield per 10 & Level (\%) & F1 & Accept (\%) & No error (\%) \\')
L.append(r'\midrule')
for i,m in enumerate(MODELS):
    for j,lg in enumerate(['en','ja','ko','zhs','zht']):
        v=d[f'{m}|{lg}']
        cells=[(m+' (ref.)' if m.startswith('Qwen') else m) if j==0 else '', LN[lg], str(v['n']), f"{r(v['first'])} / {r(v['final'])}",
               r'%s [%s, %s]'%(r(v['valid']),r(v['vci'][0]),r(v['vci'][1])),
               r'%s [%s, %s]'%(r(v['yld']),r(v['yci'][0]),r(v['yci'][1])),
               r(v['level']), r(v['f1'],3), r(v['accept']), r(v['noerr'])]
        L.append(' & '.join(cells)+r' \\')
    if i<len(MODELS)-1: L.append(r'\midrule')
L.append(r'\botrule')
L.append(r'\end{tabular}}')
L.append(r'\tabnote{Items outside the pilot (the reference had no pilot, so all its items count). Templ.\ = share of generation calls whose reply follows the template at the first attempt and within three attempts, over all calls of the language (pilot included, as in Table~\ref{tab:overall}). Level = level match. F1 = macro F1: claimed vs.\ judged level over L1--L4 within the language set. Accept = the LLM reviewer accepts. No error = the judge finds neither an ungrounded key nor zero or several defensible answers. Intervals: 8 templates per language (7 for Motif-3 in Japanese), 10,000 resamples, seed 20261130; an interval of [100.0, 100.0] means every resample was all valid.}')
L.append(r'\end{table}')
open(sys.argv[2],'w',encoding='utf-8').write('\n'.join(L)+'\n')
print('\n'.join(L))
