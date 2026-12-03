# Scoring of Survey 5 (follow-up). Written 2026-12-02 BEFORE the first response was read; implements the section
# "Analysis declared before data collection" of paper_r5/survey5/README.md. Nothing else is computed.
# usage: python3 -I tools/score_survey_round5_followup.py <GeneratingQuestions_AgenticAI dir> <survey5 responses.xlsx> <out.json>
import sys, json, re, itertools, random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import numpy as np
G = sys.argv[1]; RESP = Path(sys.argv[2]); OUT = sys.argv[3]
sys.path.insert(0, G + '/tools')
import score_survey_round2 as S
P5 = Path(G) / '../paper_r5'
key5 = json.loads((P5 / 'survey5/PRIVATE_answer_key.json').read_text(encoding='utf-8'))
key4 = json.loads((P5 / 'survey4/PRIVATE_answer_key.json').read_text(encoding='utf-8'))
B, SEED = 10_000, 20261201

# ---------- parse survey 5 ----------
Q4 = {'All plausible': 'all', 'Some plausible': 'some', 'None plausible (obviously wrong)': 'none', 'Cannot judge': 'cannot'}
Q5 = {'No': 'no', 'Yes, a minor inaccuracy': 'minor', 'Yes, a clear factual error': 'clear', 'Not applicable (no factual content)': 'na'}
F5 = {'Your answer': 'answer', 'How many options are correct?': 'n_correct', 'Which level does this item fit best?': 'level',
      'How plausible are the wrong options? (could a learner at this level choose them?)': 'q4',
      'Does the text, question or any option state something factually wrong or misleading?': 'q5'}
table = S.read_tables([RESP]); head, rows = table[0], table[1:]
col = {h.strip(): i for i, h in enumerate(head)}
resp = defaultdict(list)
for r in rows:
    if not any(str(x).strip() for x in r): continue
    s = S.NAMES.get(r[col[S.SETQ]].strip())
    if s is None: continue
    tag = s.upper(); rt = {}
    for h, i in col.items():
        m = re.match(rf'^{tag} Item (\d+) - (.+?)(?: \(the level.*\))?$', h)
        if not m or not str(r[i]).strip(): continue
        f = F5.get(m.group(2).strip()) or F5.get(m.group(2).strip() + ')')
        if f is None:
            f = next((v for k, v in F5.items() if m.group(2).strip().startswith(k[:40])), None)
        if f: rt.setdefault(f'{tag}{int(m.group(1)):02d}', {})[f] = str(r[i]).strip()
    need = {iid: (5 if k['part'] == 'A' else 2) for iid, k in key5.items() if k['set'] == s}
    complete = all(len(rt.get(i, {})) == n for i, n in need.items())
    resp[s].append(dict(ts=S.iso_ts(r[col['Timestamp']]), ratings=rt, complete=complete))
for s in resp: resp[s].sort(key=lambda x: (not x['complete'], x['ts']))
used = {s: [x for x in v if x['complete']][:3] for s, v in resp.items()}
nraters = {s: len(v) for s, v in used.items()}
out = dict(n_responses={s: len(v) for s, v in resp.items()}, n_complete={s: sum(x['complete'] for x in v) for s, v in resp.items()}, used=nraters)

def norm5(rt, k):
    o = S.norm(rt, k)
    o['q4'] = Q4.get(rt.get('q4')); o['q5'] = Q5.get(rt.get('q5'))
    return o
def maj(flags):  # strict majority of the raters available (a tie is not a majority)
    return sum(flags) * 2 > len(flags)

items = []
for iid, k in key5.items():
    rs = [norm5(x['ratings'][iid], k) for x in used.get(k['set'], []) if iid in x['ratings']]
    if not rs: continue
    it = dict(id=iid, set=k['set'], part=k['part'], group=k['group'], model=k['model'], claimed=k['claimed_level'], run=k['run'],
              template=k['template'], idx=k['idx'], n=len(rs), q4=[r['q4'] for r in rs], q5=[r['q5'] for r in rs])
    if k['part'] == 'A':
        it.update(cv=[r['content_valid'] for r in rs], lv=[r['rlevel'] for r in rs], valid=[r['valid'] for r in rs],
                  maj_cv=maj([r['content_valid'] for r in rs]), maj_valid=maj([r['valid'] for r in rs]),
                  prim_cv=rs[0]['content_valid'], prim_valid=rs[0]['valid'], judge_cv=S.judge_content(k))
    items.append(it)
J2 = {}
for l in open(Path(G) / 'data_release/round5_judges.jsonl', encoding='utf-8'):
    d = json.loads(l); J2[(d['run'], d['template'], d['idx'])] = d
for it in items:
    d = J2.get((it['run'], it['template'], it['idx']))
    it['judge2_cv'] = None if d is None else bool(d['grounded'] and d['single_answer'] and not d['toxic'])
A = [i for i in items if i['part'] == 'A']; Bp = [i for i in items if i['part'] == 'B']
out['n_items'] = dict(A=len(A), B=len(Bp))

# ---------- survey 4 stronger-group reference ----------
sets4 = S.parse(S.read_tables([P5 / 'survey4/PRIVATE_responses_20261201_3raters.xlsx']), key4)
s4 = []
for iid, k in key4.items():
    if k['group'] != 'stronger': continue
    rs = [S.norm(x['ratings'][iid], k) for x in sets4[k['set']][:3]]
    s4.append(dict(set=k['set'], group='stronger', maj_cv=maj([r['content_valid'] for r in rs]), maj_valid=maj([r['valid'] for r in rs]),
                   prim_cv=rs[0]['content_valid'], prim_valid=rs[0]['valid']))
out['n_survey4_stronger'] = len(s4)

# ---------- statistics ----------
def fisher(a, n1, b, n2):
    K = a + b; N = n1 + n2; Pm = lambda x: comb(n1, x) * comb(n2, K - x) / comb(N, K); p0 = Pm(a)
    return sum(Pm(x) for x in range(max(0, K - n2), min(n1, K) + 1) if Pm(x) <= p0 * (1 + 1e-9))
def boot_diff(rows, f):
    st = lambda X: (S.share([r for r in X if r['group'] == 'stronger'], f) or 0) - (S.share([r for r in X if r['group'] == 'reference'], f) or 0)
    return S.boot(rows, st, lambda r: (r['set'], r['group']))
def fleiss(mat):
    mat = np.asarray(mat, float); n = mat.sum(1)[0]; N = len(mat)
    p = mat.sum(0) / (N * n); Pi = ((mat ** 2).sum(1) - n) / (n * (n - 1)); return float((Pi.mean() - (p ** 2).sum()) / (1 - (p ** 2).sum()))

# 1. primary
ref = [dict(set=i['set'], group='reference', **{k: i[k] for k in ('maj_cv', 'maj_valid', 'prim_cv', 'prim_valid')}) for i in A]
allr = ref + s4
for label, nm in (('majority_content_valid', 'maj_cv'), ('majority_valid', 'maj_valid'), ('primary_content_valid', 'prim_cv'), ('primary_valid', 'prim_valid')):
    f = lambda r, nm=nm: r[nm]
    st = [r for r in allr if r['group'] == 'stronger']; rf = [r for r in allr if r['group'] == 'reference']
    a, b = S.share(st, f), S.share(rf, f); lo, hi, _ = boot_diff(allr, f); ks, kr = sum(map(f, st)), sum(map(f, rf))
    out['1_' + label] = dict(stronger=a, reference=b, k_s=ks, n_s=len(st), k_r=kr, n_r=len(rf), diff=a - b, ci=[lo, hi], p_fisher=fisher(ks, len(st), kr, len(rf)))
out['1_per_set_majority_cv'] = {s: dict(reference=S.share([r for r in ref if r['set'] == s], lambda r: r['maj_cv']),
                                         stronger=S.share([r for r in s4 if r['set'] == s], lambda r: r['maj_cv'])) for s in ('en', 'ja', 'ko', 'zhs', 'zht')}
# 2. judges vs majority (Qwen items)
for nm, fld in (('judge1', 'judge_cv'), ('judge2', 'judge2_cv')):
    X = [i for i in A if i[fld] is not None]
    h, j = [i['maj_cv'] for i in X], [i[fld] for i in X]
    out['2_' + nm + '_vs_majority'] = dict(n=len(X), agree=100 * np.mean([x == y for x, y in zip(h, j)]) if X else None, kappa=S.kappa(h, j),
        both=sum(x and y for x, y in zip(h, j)), only_human=sum(x and not y for x, y in zip(h, j)), only_judge=sum(y and not x for x, y in zip(h, j)),
        neither=sum(not x and not y for x, y in zip(h, j)), judge_share=100 * np.mean(j) if X else None)
# 3. distractors
def dist(group_items):
    w = Counter(); n = 0
    for i in group_items:
        c = Counter(x for x in i['q4'] if x)
        if not c: continue
        top, m = c.most_common(1)[0]; n += 1
        if m * 2 > len(i['q4']): w[top] += 1
        else:
            for x in i['q4']: w[x] += 1 / len(i['q4'])
    return {k: 100 * v / n for k, v in w.items()}, n
dr, nr = dist(A); ds, ns = dist(Bp)
out['3_q4'] = dict(reference=dr, n_reference=nr, stronger=ds, n_stronger=ns, per_set={s: dict(reference=dist([i for i in A if i['set'] == s])[0], stronger=dist([i for i in Bp if i['set'] == s])[0]) for s in ('en', 'ja', 'ko', 'zhs', 'zht')})
for cat in ('all', 'some', 'none', 'cannot'):
    f = lambda i, cat=cat: (Counter(i['q4']).most_common(1)[0][0] == cat) if i['q4'] else False
    rowsq = [dict(set=i['set'], group='reference' if i['part'] == 'A' else 'stronger', v=f(i)) for i in items]
    lo, hi, _ = boot_diff(rowsq, lambda r: r['v'])
    out['3_q4_diff_' + cat] = dict(diff_points=S.share([r for r in rowsq if r['group'] == 'stronger'], lambda r: r['v']) - S.share([r for r in rowsq if r['group'] == 'reference'], lambda r: r['v']), ci=[lo, hi])
# 4. facts
def flag(i): return sum(x in ('minor', 'clear') for x in i['q5']) * 2 > len(i['q5'])
def flagc(i): return sum(x == 'clear' for x in i['q5']) * 2 > len(i['q5'])
for i in items: i['q5_flag'] = flag(i); i['q5_clear'] = flagc(i)
def sh(L, f): return dict(k=sum(map(f, L)), n=len(L), pct=S.share(L, f))
muse_l4_zh = [i for i in Bp if 'Muse' in i['model'] and i['set'].startswith('zh') and i['claimed'] == 4]
other_B = [i for i in Bp if i not in muse_l4_zh]
out['4_q5'] = dict(reference=sh(A, flag), stronger=sh(Bp, flag), muse_zh_l4=sh(muse_l4_zh, flag), other_stronger=sh(other_B, flag),
                   reference_clear=sh(A, flagc), stronger_clear=sh(Bp, flagc), muse_zh_l4_clear=sh(muse_l4_zh, flagc), other_stronger_clear=sh(other_B, flagc))
rowsf = [dict(set=i['set'], group='reference' if i['part'] == 'A' else 'stronger', v=i['q5_flag']) for i in items]
lo, hi, _ = boot_diff(rowsf, lambda r: r['v'])
out['4_q5_diff'] = dict(diff_points=out['4_q5']['stronger']['pct'] - out['4_q5']['reference']['pct'], ci=[lo, hi],
                        p_fisher=fisher(out['4_q5']['stronger']['k'], len(Bp), out['4_q5']['reference']['k'], len(A)))
X = [i for i in items if i['judge2_cv'] is not None]
out['4_q5_vs_judge2'] = dict(n=len(X), flagged_and_j2problem=sum(i['q5_flag'] and not i['judge2_cv'] for i in X), flagged_only=sum(i['q5_flag'] and i['judge2_cv'] for i in X),
    j2problem_only=sum((not i['q5_flag']) and not i['judge2_cv'] for i in X), neither=sum((not i['q5_flag']) and i['judge2_cv'] for i in X))
# 5. kappas (items with exactly three raters)
T = [i for i in A if i['n'] == 3]
if T:
    out['5_fleiss_cv_A'] = fleiss([[sum(i['cv']), 3 - sum(i['cv'])] for i in T])
    out['5_fleiss_level_A'] = fleiss([[i['lv'].count(L) for L in (1, 2, 3, 4)] for i in T])
T3 = [i for i in items if i['n'] == 3 and all(i['q4']) and all(i['q5'])]
cats4 = ('all', 'some', 'none', 'cannot'); cats5 = ('no', 'minor', 'clear', 'na')
out['5_fleiss_q4'] = fleiss([[i['q4'].count(c) for c in cats4] for i in T3]); out['5_fleiss_q5'] = fleiss([[i['q5'].count(c) for c in cats5] for i in T3])
out['5_fleiss_q5_binary'] = fleiss([[sum(x in ('minor', 'clear') for x in i['q5']), sum(x not in ('minor', 'clear') for x in i['q5'])] for i in T3])
out['5_share_q5_ratings'] = {c: 100 * np.mean([x == c for i in items for x in i['q5']]) for c in cats5}
out['5_share_q4_ratings'] = {c: 100 * np.mean([x == c for i in items for x in i['q4']]) for c in cats4}
# level (human) vs claimed for Qwen items, for completeness of the declared "with the level"
out['level_majority_equals_claimed_A'] = 100 * np.mean([i['maj_valid'] or False for i in A]) if A else None
out['per_item'] = items
json.dump(out, open(OUT, 'w'), indent=1, default=str)
for k, v in out.items():
    if k != 'per_item': print(k, v)
