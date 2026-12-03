# damida - 2026-11-27 - new: Round 5 judge order: every item of one run, shuffled with a fixed seed, so a run stopped by the spend cap
# leaves a random sample of its items (declared in paper_r5/PLAN_round5.md before any judging)
"""    ../.venv_lex/bin/python -B tools/v6_keys.py exp/fmt/<slug>_schema_v6 > exp/judge/keys_v6_<slug>.jsonl"""
import json
import random
import sys
import zlib
from pathlib import Path

run = Path(sys.argv[1])
keys = []
for d in sorted(p for p in run.iterdir() if p.is_dir()):
    lang = d.name.split("_")[0]
    f = d / f"{lang}_items.json"
    if f.exists():
        data = json.loads(f.read_text(encoding="utf-8"))
        keys += [{"run": run.name, "template": d.name, "idx": i} for i in range(len(data["items"] if isinstance(data, dict) else data))]
random.Random(20261127 + zlib.crc32(run.name.encode())).shuffle(keys)
for k in keys:
    print(json.dumps(k))
