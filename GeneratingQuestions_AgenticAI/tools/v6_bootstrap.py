# damida - 2026-11-27 - new: Round 5 inference (declared in paper_r5/PLAN_round5.md before results): each generator minus Qwen3.8-27B
"""
    ../.venv_lex/bin/python -B tools/v6_bootstrap.py      # reads exp/check/v6_rows.json (tools/v6_report.py) -> exp/check/v6_bootstrap.json

Cluster bootstrap over templates, stratified by language (10,000 resamples, seed 20261127), unpaired between runs (different items).
Measures: valid of written (judge) and yield (valid final items per item written). Two-sided p = 2 * min(P(d<=0), P(d>=0));
Holm correction over the comparisons of one measure. 95% percentile CI (unadjusted) and Holm-adjusted p are reported.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = json.loads((ROOT / "exp/check/v6_rows.json").read_text())
REF = "Qwen3.8-27B"
arms = list(dict.fromkeys(r["arm"] for r in rows))
cl = defaultdict(lambda: defaultdict(list))
for r in rows:
    cl[r["arm"]][r["t"]].append(r)
templates = sorted({r["t"] for r in rows})
langs = defaultdict(list)
for t in templates:
    langs[t.split("_")[0]].append(t)


def stat(arm, ts):
    n = v = y = 0
    for t in ts:
        for r in cl[arm][t]:
            n += 1
            v += not r["bad"]
            y += r["final"] and not r["bad"]
    return (v / n, y / n) if n else (np.nan, np.nan)


rng = np.random.default_rng(20261127)
B = 10000
draws = []
for _ in range(B):
    ts = {a: [] for a in arms}
    for lg, tl in langs.items():
        for a in arms:   # independent resample per arm (unpaired)
            ts[a] += list(rng.choice(tl, len(tl)))
    draws.append({a: stat(a, ts[a]) for a in arms})

out = {"templates": len(templates), "point": {a: [round(100 * x, 1) for x in stat(a, templates)] for a in arms}, "vs_ref": {}}
for m, name in enumerate(["valid_of_written", "yield"]):
    res = []
    for a in arms:
        if a == REF:
            continue
        d = np.array([dr[a][m] - dr[REF][m] for dr in draws])
        d = d[~np.isnan(d)]
        pt = stat(a, templates)[m] - stat(REF, templates)[m]
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        lo, hi = np.percentile(d, [2.5, 97.5])
        res.append([a, pt, lo, hi, p])
    order = sorted(range(len(res)), key=lambda i: res[i][4])   # Holm step-down
    k, running = len(res), 0.0
    adj = [None] * len(res)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (k - rank) * res[i][4]))
        adj[i] = running
    for (a, pt, lo, hi, p), pa in zip(res, adj):
        out["vs_ref"].setdefault(a, {})[name] = {"diff": round(100 * pt, 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
                                                  "p": round(float(p), 4), "p_holm": round(float(pa), 4)}
# CI of each arm's own level (for the figure/table)
for m, name in enumerate(["valid_of_written", "yield"]):
    for a in arms:
        v = np.array([dr[a][m] for dr in draws])
        out.setdefault("ci_own", {}).setdefault(a, {})[name] = [round(100 * x, 1) for x in np.nanpercentile(v, [2.5, 97.5])]
(ROOT / "exp/check/v6_bootstrap.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
