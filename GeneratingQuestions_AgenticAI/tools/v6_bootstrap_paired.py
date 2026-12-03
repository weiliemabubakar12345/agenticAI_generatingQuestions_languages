# damida - 2026-11-30 - edit: V6_TAG (rows and output of the replication run v6r2) and BOOT_SEED (run 2: 20261130, declared)
# damida - 2026-11-30 - new: paired-by-template variant of v6_bootstrap.py (review 7: the 40 templates are shared by all arms)
"""
    ../.venv_lex/bin/python -B tools/v6_bootstrap_paired.py   # reads exp/check/v6_rows.json -> exp/check/v6_bootstrap_paired.json

Same as v6_bootstrap.py, but each resample draws ONE set of templates (stratified by language) used for every arm,
so the template effect shared by the runs cancels in the differences. Measures: valid of written, yield
(valid final per written), and validator loss (valid but not final, per written). 10,000 resamples, seed 20261127.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import os
TAG = os.environ.get("V6_TAG", "v6")
rows = json.loads((ROOT / f"exp/check/{TAG}_rows.json").read_text())
REF = "Qwen3.8-27B"
arms = list(dict.fromkeys(r["arm"] for r in rows))
NAMES = ["valid_of_written", "yield", "valid_lost"]
# per arm, per template: n, valid, valid&final, valid&not final
agg = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
for r in rows:
    v = not r["bad"]
    agg[r["arm"]][r["t"]] += [1, v, v and r["final"], v and not r["final"]]
templates = sorted({r["t"] for r in rows})
langs = defaultdict(list)
for t in templates:
    langs[t.split("_")[0]].append(t)
M = {a: np.array([agg[a][t] for t in templates]) for a in arms}   # templates x 4
idx = {t: i for i, t in enumerate(templates)}
lang_idx = [np.array([idx[t] for t in tl]) for tl in langs.values()]


def stat(a, w):
    s = (M[a] * w[:, None]).sum(0)
    return s[1:] / s[0]


rng = np.random.default_rng(int(os.environ.get("BOOT_SEED", "20261127")))
B = 10000
draws = {a: np.zeros((B, 3)) for a in arms}
for b in range(B):
    w = np.zeros(len(templates))
    for li in lang_idx:
        np.add.at(w, rng.choice(li, len(li)), 1)
    for a in arms:
        draws[a][b] = stat(a, w)
one = np.ones(len(templates))
out = {"templates": len(templates), "paired": True, "point": {a: [round(100 * x, 1) for x in stat(a, one)] for a in arms}, "vs_ref": {}}
for m, name in enumerate(NAMES):
    res = []
    for a in arms:
        if a == REF:
            continue
        d = draws[a][:, m] - draws[REF][:, m]
        pt = stat(a, one)[m] - stat(REF, one)[m]
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        lo, hi = np.percentile(d, [2.5, 97.5])
        res.append([a, pt, lo, hi, p])
    order = sorted(range(len(res)), key=lambda i: res[i][4])
    k, running, adj = len(res), 0.0, [None] * len(res)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (k - rank) * res[i][4]))
        adj[i] = running
    for (a, pt, lo, hi, p), pa in zip(res, adj):
        out["vs_ref"].setdefault(a, {})[name] = {"diff": round(100 * pt, 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
                                                  "p": round(float(p), 4), "p_holm": round(float(pa), 4)}
(ROOT / f"exp/check/{TAG}_bootstrap_paired.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
