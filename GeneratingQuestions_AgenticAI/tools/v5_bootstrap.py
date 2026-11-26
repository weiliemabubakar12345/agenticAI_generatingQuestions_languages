# damida - 2026-11-24 - new: cluster bootstrap (over templates, stratified by language) of Qwen3.8-27B (Round 4) minus Qwen2.5-7B (Round 3)
"""
    ../.venv_lex/bin/python -B tools/v5_bootstrap.py      # reads exp/check/v5_rows.json (tools/v5_report.py), prints and writes exp/check/v5_bootstrap.json

Templates common to both runs only (en, ja, ko, zht; Qwen2.5-7B has no zhs). Measures: share of written items valid by the judge, and
yield = valid items in the final bank per item written. Unpaired between the runs (different items), resampled per template within language.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = json.loads((ROOT / "exp/check/v5_rows.json").read_text())
A, B = "Qwen2.5-7B (v4)", "Qwen3.8-27B (v5)"
common = {r["t"] for r in rows if r["arm"] == A} & {r["t"] for r in rows if r["arm"] == B}
cl = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r["t"] in common:
        cl[r["arm"]][r["t"]].append(r)
langs = defaultdict(list)
for t in common:
    langs[t.split("_")[0]].append(t)


def stat(arm, ts):
    n = v = y = 0
    for t in ts:
        for r in cl[arm][t]:
            n += 1
            v += not r["bad"]
            y += r["final"] and not r["bad"]
    return v / n, y / n


rng = np.random.default_rng(20261124)
point = [b - a for a, b in zip(stat(A, common), stat(B, common))]
boots = []
for _ in range(10000):
    tA, tB = [], []
    for lg, ts in langs.items():
        tA += list(rng.choice(ts, len(ts)))
        tB += list(rng.choice(ts, len(ts)))
    sa, sb = stat(A, tA), stat(B, tB)
    boots.append([sb[0] - sa[0], sb[1] - sa[1]])
boots = np.array(boots)
out = {}
for i, name in enumerate(["valid_of_written", "yield"]):
    lo, hi = np.percentile(boots[:, i], [2.5, 97.5])
    out[name] = {"diff": round(100 * point[i], 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)], "p_le_0": float((boots[:, i] <= 0).mean())}
out["templates"] = len(common)
out["A"] = [round(100 * x, 1) for x in stat(A, common)]
out["B"] = [round(100 * x, 1) for x in stat(B, common)]
(ROOT / "exp/check/v5_bootstrap.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
