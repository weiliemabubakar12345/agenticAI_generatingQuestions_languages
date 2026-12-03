# damida - 2026-11-27 - new: Round 5 screening pilot sample: per template the first 2 items of the shuffled order (tools/v6_keys.py)
# that have different stimuli (L3/L4 passages carry several questions). Rule in paper_r5/PLAN_round5.md.
"""    ../.venv_lex/bin/python -B tools/v6_pilot_keys.py exp/judge/keys_v6_<slug>.jsonl exp/fmt/<slug>_schema_v6 > exp/judge/pilot_keys_v6_<slug>.jsonl"""
import json
import sys
from collections import defaultdict
from pathlib import Path

keys = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines() if x.strip()]
run = Path(sys.argv[2])
items = {}
for d in run.iterdir():
    if d.is_dir() and (d / f"{d.name.split('_')[0]}_items.json").exists():
        data = json.loads((d / f"{d.name.split('_')[0]}_items.json").read_text(encoding="utf-8"))
        items[d.name] = data["items"] if isinstance(data, dict) else data
picked, texts = defaultdict(list), defaultdict(set)
for k in keys:
    t = k["template"]
    stim = (items[t][k["idx"]].get("text") or "").strip()[:80]
    if len(picked[t]) < 2 and stim not in texts[t]:
        picked[t].append(k)
        texts[t].add(stim)
for t in sorted(picked):
    for k in picked[t]:
        print(json.dumps(k))
