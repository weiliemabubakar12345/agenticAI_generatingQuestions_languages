# damida - 2026-11-30 - new: item lists for the second judge and the Sonnet consistency check (paper_r5/PLAN_round5.md addendum 2026-11-30)
"""    ../.venv_lex/bin/python -B tools/judge2_keys.py   -> exp/judge/keys_judge2_round5.jsonl, exp/judge/keys_sonnet_repeat_round5.jsonl
Run-1 items in the main results: every item of Qwen3.8-27B (run v5) and the items of the five Round 5 models outside their screening
pilot (exp/judge/pilot_keys_v6_<slug>.jsonl). Judge 2: all of them in one shuffled order (seed 20261130). Sonnet repeat: 400 of them,
stratified by model (400 split as evenly as possible over the six models), same seed."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "exp/judge"
SLUGS = ["gemma4_31b", "muse_glimmer_30b", "granite4.2_8b", "deepseek_v4.1_flash", "motif3"]


def items(run):
    out = []
    for d in sorted(p for p in (ROOT / "exp/fmt" / run).iterdir() if p.is_dir()):
        f = d / f"{d.name.split('_')[0]}_items.json"
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            out += [{"run": run, "template": d.name, "idx": i} for i in range(len(data["items"] if isinstance(data, dict) else data))]
    return out


by_model = {"qwen3.8_27b": items("qwen3.8_27b_schema_v5")}
for s in SLUGS:
    pilot = {(r["run"], r["template"], r["idx"]) for r in map(json.loads, filter(str.strip, (J / f"pilot_keys_v6_{s}.jsonl").read_text().splitlines()))}
    by_model[s] = [k for k in items(f"{s}_schema_v6") if (k["run"], k["template"], k["idx"]) not in pilot]
allk = [k for v in by_model.values() for k in v]
rng = random.Random(20261130)
rng.shuffle(allk)
(J / "keys_judge2_round5.jsonl").write_text("".join(json.dumps(k) + "\n" for k in allk))
rep, n = [], 400
for i, (m, v) in enumerate(by_model.items()):
    take = n // len(by_model) + (1 if i < n % len(by_model) else 0)
    rep += random.Random(20261130 + i).sample(v, take)
random.Random(20261130).shuffle(rep)
(J / "keys_sonnet_repeat_round5.jsonl").write_text("".join(json.dumps(k) + "\n" for k in rep))
print({m: len(v) for m, v in by_model.items()}, "total", len(allk), "repeat", len(rep))
