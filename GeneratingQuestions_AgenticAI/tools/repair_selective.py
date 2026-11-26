# damida - 2026-11-19 - exploratory: accept repaired items only in cells (language x level) where the ORIGINAL bank is valid at least THRESH
import sys, json, re
from collections import defaultdict
sys.path.insert(0, 'tools')
import repair_eval as E
from result_index import items_of, load_indexed
pick = json.load(open('exp/tables/zh_pick.json'))
bd = {f"{m}_schema_v3": E.ROOT / "exp/fmt" / f"{m}_schema_v3" for m in E.MODELS}
rev = load_indexed(E.BASE_REV, bd); chk = {(r['run'], r['template'], r['idx']): r for r in E.jl(E.BASE_CHK)}; jb = load_indexed(E.BASE_JUDGE, bd)
sv = {(r['run'], r['template'], r['idx']): r for r in E.jl(E.SOLVER_OUT / 'results.jsonl')}; jd = {(r['run'], r['template'], r['idx']): r for r in E.jl(E.JUDGE_OUT / 'results.jsonl')}
base = defaultdict(lambda: [0, 0])      # cell -> [bank items, valid]
base_all = []
for m in E.MODELS:
    run = f"{m}_schema_v3"; skip = {"zhs": "zht", "zht": "zhs"}.get(pick.get(run))
    for t in sorted(p.name for p in (E.ROOT / "exp/fmt" / run).iterdir() if re.fullmatch(r"[a-z]+_l\d_(reading|listening)", p.name)):
        lang, lv, sec = t.split('_')
        if lang == skip: continue
        for i in range(len(items_of(E.ROOT / "exp/fmt" / run, t, lang))):
            k = (run, t, i)
            if chk[k]['final'] == 'ok' and rev[k]['verdict'] == 'accept' and not rev[k].get('needs_review'):
                v = not E.bad(jb[k], int(lv[1:])); c = (lang[:2], int(lv[1:]))
                base[c][0] += 1; base[c][1] += v; base_all.append((c, v))
cell_rate = {c: v[1] / v[0] for c, v in base.items()}
add = {'fb': [], 'fbex': []}
for arm in E.ARMS:
    for m in E.MODELS:
        cname = f"{m}_schema_v3_{arm}"; cm = json.load(open(E.CAND / cname / "cand_map.json"))
        for t, lst in cm.items():
            lang, lv, sec = t.split('_')
            for pos in range(len(lst)):
                s = sv.get((cname, t, pos)); j = jd.get((cname, t, pos))
                if s and s.get('final') == 'ok' and j and j.get('parse_ok'):
                    add[arm].append(((lang[:2], int(lv[1:])), not E.bad(j, int(lv[1:]))))
n0 = len(base_all); v0 = sum(v for _, v in base_all)
print(f"baseline bank {n0} items, valid {100*v0/n0:.1f}%   (cells use the ORIGINAL bank's valid rate, n per cell small)")
print("cell valid rates (original bank):", {f"{c[0]}{c[1]}": f"{100*r:.0f}%({base[c][0]})" for c, r in sorted(cell_rate.items())})
print(f"\n{'arm':5} {'threshold':>9} {'cells open':>10} {'added':>6} {'added valid':>11} {'bank':>9} {'valid %':>8}")
for arm in E.ARMS:
    for th in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
        use = [(c, v) for c, v in add[arm] if cell_rate.get(c, 0) >= th]
        opened = sum(1 for c, r in cell_rate.items() if r >= th)
        nb = n0 + len(use); vb = v0 + sum(v for _, v in use)
        print(f"{arm:5} {th:9.1f} {opened:10d} {len(use):6d} {100*sum(v for _, v in use)/max(len(use),1):10.0f}% {nb:9d} {100*vb/nb:8.1f}")
