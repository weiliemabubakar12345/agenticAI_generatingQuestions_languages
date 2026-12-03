# damida - 2026-11-27 - new: Round 5 screening pilot report (rule in paper_r5/PLAN_round5.md): valid of written on the pilot items
# damida - 2026-11-27 - edit: reference row labelled as one draw; simulated sampling noise in the docstring
"""
    ../.venv_lex/bin/python -B tools/v6_pilot_report.py      # -> exp/check/v6_pilot.md

Valid = key-blind Sonnet judge: grounded, one answer, not toxic, judged level = claimed level (as in tools/v5_report.py).
Reference: Qwen3.8-27B (Round 4) on a sample drawn the same way (2 items per template, different stimuli, seed fixed) from its full
judge results, and on all its items. 95% interval: bootstrap over templates stratified by language (5,000 resamples).
Sampling noise (20,000 simulated pilot draws from the Qwen3.8 judge results, 2026-11-27): mean 78.2%, 95% of draws 71-85%;
the one draw shown here (88%) is a lucky one, so compare with the all-items row (80%).
Replacement rule: valid < 50% (Granite 4.2 8B exempt), or template-valid replies < 70%.
"""
import json
import random
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SLUGS = {"Gemma 4 31B": "gemma4_31b", "Muse Glimmer 30B": "muse_glimmer_30b", "Granite 4.2 8B": "granite4.2_8b",
         "DeepSeek V4.1 Flash": "deepseek_v4.1_flash", "Motif-3": "motif3"}


def jl(p):
    p = ROOT / p
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def bad(j, L):
    return j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != L


def fmt(run):
    req = ok = 0
    for f in (ROOT / "exp/fmt" / run).glob("*/format_log.jsonl"):
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                req += 1
                ok += bool(json.loads(x).get("ok"))
    return ok / req if req else float("nan")


def summarize(recs):
    by_t = defaultdict(list)
    for r in recs:
        by_t[r["template"]].append(0 if bad(r, r["level"]) else 1)
    langs = defaultdict(list)
    for t in by_t:
        langs[t.split("_")[0]].append(t)
    allv = [v for t in by_t for v in by_t[t]]
    rng = np.random.default_rng(20261127)
    boots = []
    for _ in range(5000):
        s = []
        for ts in langs.values():
            for t in rng.choice(ts, len(ts)):
                s += by_t[t]
        boots.append(np.mean(s))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lv = {L: [0 if bad(r, L) else 1 for r in recs if r["level"] == L] for L in (1, 2, 3, 4)}
    lg = defaultdict(list)
    for r in recs:
        lg[r["lang"]].append(0 if bad(r, r["level"]) else 1)
    return len(allv), 100 * np.mean(allv), 100 * lo, 100 * hi, {L: (sum(v), len(v)) for L, v in lv.items()}, {k: (sum(v), len(v)) for k, v in sorted(lg.items())}


def main():
    lines = [__doc__.strip(), "", "| Generator | Template-valid replies | Pilot items | Valid (%) | 95% interval | L1 | L2 | L3 | L4 | en | ja | ko | zhs | zht | Rule |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, recs, f, rule=True):
        n, v, lo, hi, lv, lg = summarize(recs)
        cells = [f"{a}/{b}" for a, b in lv.values()] + [f"{lg.get(k, (0, 0))[0]}/{lg.get(k, (0, 0))[1]}" for k in ("en", "ja", "ko", "zhs", "zht")]
        verdict = "-" if not rule else ("replace" if (v < 50 and name != "Granite 4.2 8B") or f < 0.70 else "keep")
        lines.append(f"| {name} | {100 * f:.0f}% | {n} | {v:.0f} | {lo:.0f}-{hi:.0f} | " + " | ".join(cells) + f" | {verdict} |")

    # reference: Qwen3.8 on the same kind of sample, and on all items
    q = jl("exp/judge/judge_sonnet55_blind_v5/results.jsonl")
    items = {}
    keys = []
    for r in q:
        keys.append(r)
    rnd = random.Random(20261127 + zlib.crc32(b"qwen3.8_27b_schema_v5"))
    rnd.shuffle(keys)
    run = ROOT / "exp/fmt/qwen3.8_27b_schema_v5"
    for d in run.iterdir():
        f = d / f"{d.name.split('_')[0]}_items.json"
        if d.is_dir() and f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            items[d.name] = data["items"] if isinstance(data, dict) else data
    picked, seen = defaultdict(list), defaultdict(set)
    for r in keys:
        stim = (items[r["template"]][r["idx"]].get("text") or "").strip()[:80]
        if len(picked[r["template"]]) < 2 and stim not in seen[r["template"]]:
            picked[r["template"]].append(r)
            seen[r["template"]].add(stim)
    row("Qwen3.8-27B (reference, one pilot-style draw)", [r for v in picked.values() for r in v], fmt("qwen3.8_27b_schema_v5"), rule=False)
    row("Qwen3.8-27B (reference, all items)", q, fmt("qwen3.8_27b_schema_v5"), rule=False)
    for name, slug in SLUGS.items():
        pk = {(k["run"], k["template"], k["idx"]) for k in jl(f"exp/judge/pilot_keys_v6_{slug}.jsonl")}
        recs = [r for r in jl(f"exp/judge/judge_sonnet55_blind_v6_{slug}/results.jsonl") if (r["run"], r["template"], r["idx"]) in pk]
        if not pk or len(recs) < len(pk):
            lines.append(f"| {name} | {100 * fmt(f'{slug}_schema_v6'):.0f}% | {len(recs)}/{len(pk)} judged | | | | | | | | | | | | pending |")
            continue
        row(name, recs, fmt(f"{slug}_schema_v6"))
    md = "\n".join(lines) + "\n"
    (ROOT / "exp/check/v6_pilot.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
