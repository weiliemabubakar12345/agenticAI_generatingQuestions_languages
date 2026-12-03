# damida - 2026-11-30 - new: Round 5 paper, generation parameters and the stage-wise ablation of the validator (no new model calls)
"""
    python3 tools/v6_ablation.py      # -> exp/check/v6_ablation.md, .json

Data: data_release/round4.jsonl (Qwen3.8-27B) and round5.jsonl (five generators; items with in_estimates = false, the screening
pilot, are left out), and the format logs of the runs (exp/fmt/<run>/*/format_log.jsonl).

Generation (per model, all requests of the 40 templates): calls = requests at attempt 1; compliance at the first attempt and within
three attempts (a call counts as compliant when one of its attempts returned a template-valid reply); tokens (prompt + completion,
all attempts) and seconds per written item.
Quality (items in estimates): judge valid; item error = key not grounded or not exactly one defensible answer; toxic; reviewer accept.
Ablation (same items, judge = reference): S0 no validator; S1 rule checks; S2 + code gate and key-blind reviewer (accept without hold);
S3 + blind solver (= bank); S4 + language gate (= final bank). Kept share, precision (valid share of kept), recall (kept share of valid).
Leave-one-out at S3 (rules, reviewer, solver; the language check ran only on S3 items, so it cannot be left in when another check is
left out). Pooled gain S4 - S0 in precision and S4 - S3: cluster bootstrap over templates per model, stratified by language
(10,000 resamples, seed 20261130).
"""
import ast
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B, SEED = 10_000, 20261130
MODELS = ["Qwen3.8-27B", "Gemma 4 31B", "Muse Glimmer 30B", "Granite 4.2 8B", "DeepSeek V4.1 Flash", "Motif-3"]


def load():
    rows = []
    for f in ("round4.jsonl", "round5.jsonl"):
        for line in (ROOT / "data_release" / f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("in_estimates") is False:
                continue
            j = r["judge"]
            rows.append({"model": r["model"], "run": r["run"], "t": r["template"], "lang": r["lang"], "valid": bool(r["valid"]),
                         "err": j["grounded"] is False or j["single_answer"] is False, "toxic": j["toxic"] is True,
                         "rules": r["rules"] == "ok", "rev": r["reviewer"]["verdict"] == "accept" and not r["reviewer"]["needs_review"],
                         "rev_acc": r["reviewer"]["verdict"] == "accept", "solver": (r["solver"] or {}).get("verdict") == "pass",
                         "final": bool(r.get("banked_final"))})
    return rows


def gen_stats(run):
    calls = first = within = tok = sec = 0
    for f in sorted((ROOT / "exp/fmt" / run).glob("*/format_log.jsonl")):
        cur = None
        for x in f.read_text(encoding="utf-8").splitlines():
            if not x.strip():
                continue
            r = json.loads(x)
            u = r.get("usage") or {}
            if isinstance(u, str):
                u = ast.literal_eval(u)      # the logs store the usage dict as its repr
            tok += (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
            sec += r.get("seconds") or 0
            if r.get("attempt", 1) == 1:
                if cur is not None:
                    within += cur
                calls += 1
                first += bool(r.get("ok"))
                cur = bool(r.get("ok"))
            else:
                cur = cur or bool(r.get("ok"))
        if cur is not None:
            within += cur
    return calls, first, within, tok, sec


def stages(R):
    S = {"S0 no validator": lambda r: True, "S1 rules": lambda r: r["rules"], "S2 + code gate, reviewer": lambda r: r["rules"] and r["rev"],
         "S3 + solver (bank)": lambda r: r["rules"] and r["rev"] and r["solver"], "S4 + language gate (final)": lambda r: r["final"]}
    nv = sum(r["valid"] for r in R)
    out = {}
    for k, f in S.items():
        kept = [r for r in R if f(r)]
        kv = sum(r["valid"] for r in kept)
        out[k] = {"kept": len(kept), "kept_share": 100 * len(kept) / len(R), "precision": 100 * kv / len(kept) if kept else None,
                  "recall": 100 * kv / nv if nv else None}
    return out


def loo(R):
    full = lambda r: r["rules"] and r["rev"] and r["solver"]
    V = {"without rules": lambda r: r["rev"] and r["solver"], "without reviewer": lambda r: r["rules"] and r["solver"],
         "without solver": lambda r: r["rules"] and r["rev"], "S3 (all three)": full}
    out = {}
    for k, f in V.items():
        kept = [r for r in R if f(r)]
        out[k] = {"kept": len(kept), "precision": 100 * sum(r["valid"] for r in kept) / len(kept)}
    return out


def prec(R, f):
    kept = [r for r in R if f(r)]
    return 100 * sum(r["valid"] for r in kept) / len(kept) if kept else float("nan")


def boot_gain(R, fa, fb):
    cl = defaultdict(list)
    for r in R:
        cl[(r["model"], r["t"])].append(r)
    by_lang = defaultdict(list)
    for k, v in cl.items():
        by_lang[v[0]["lang"]].append(k)
    rng = random.Random(SEED)
    pt = prec(R, fb) - prec(R, fa)
    vals = []
    for _ in range(B):
        S = [r for lang, ks in by_lang.items() for k in (rng.choice(ks) for _ in ks) for r in cl[k]]
        vals.append(prec(S, fb) - prec(S, fa))
    vals.sort()
    p = max(2 * min(sum(v <= 0 for v in vals), sum(v >= 0 for v in vals)) / B, 1 / B)
    return {"diff": pt, "ci": [vals[int(0.025 * B)], vals[int(0.975 * B) - 1]], "p": p}


def main():
    rows = load()
    runs = {r["model"]: r["run"] for r in rows}
    out = {"generation": {}, "quality": {}, "stages": {}, "loo": {}}
    L = ["# Round 5: generation parameters and validator ablation (generated by tools/v6_ablation.py)\n",
         "## Generation (all requests, 40 templates)\n",
         "| Generator | Calls | Compliant at 1st attempt | Within 3 attempts | Tokens per written item | Seconds per written item |", "|---|---|---|---|---|---|"]
    written_all = {}
    for f in ("round4.jsonl", "round5.jsonl"):
        for line in (ROOT / "data_release" / f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            written_all[r["model"]] = written_all.get(r["model"], 0) + 1
    for m in MODELS:
        c, f1, w3, tok, sec = gen_stats(runs[m])
        n = written_all[m]
        out["generation"][m] = {"calls": c, "first": 100 * f1 / c, "within3": 100 * w3 / c, "tokens_per_item": tok / n, "sec_per_item": sec / n}
        g = out["generation"][m]
        L.append(f"| {m} | {c} | {g['first']:.1f}% | {g['within3']:.1f}% | {g['tokens_per_item']:.0f} | {g['sec_per_item']:.1f} |")
    L += ["\n## Quality (items in estimates)\n", "| Generator | Items | Valid | Item error | Toxic | Reviewer accept |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        R = [r for r in rows if r["model"] == m]
        q = {k: 100 * sum(r[k] for r in R) / len(R) for k in ("valid", "err", "toxic", "rev_acc")}
        q["n"] = len(R)
        out["quality"][m] = q
        L.append(f"| {m} | {len(R)} | {q['valid']:.1f}% | {q['err']:.1f}% | {q['toxic']:.1f}% | {q['rev_acc']:.1f}% |")
    L += ["\n## Ablation (kept share / precision / recall, %)\n"]
    hdr = list(stages(rows).keys())
    L += ["| Generator | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(hdr)]
    for m in MODELS + ["all six", "five new"]:
        R = rows if m == "all six" else [r for r in rows if r["model"] != "Qwen3.8-27B"] if m == "five new" else [r for r in rows if r["model"] == m]
        s = stages(R)
        out["stages"][m] = s
        L.append(f"| {m} | " + " | ".join(f"{v['kept']} ({v['kept_share']:.0f}%) / {v['precision']:.1f} / {v['recall']:.1f}" for v in s.values()) + " |")
    L += ["\n## Leave one check out at S3 (kept / precision %)\n", "| Generator | S3 | without rules | without reviewer | without solver |", "|---|---|---|---|---|"]
    for m in MODELS + ["five new"]:
        R = [r for r in rows if r["model"] != "Qwen3.8-27B"] if m == "five new" else [r for r in rows if r["model"] == m]
        o = loo(R)
        out["loo"][m] = o
        L.append(f"| {m} | " + " | ".join(f"{o[k]['kept']} / {o[k]['precision']:.1f}" for k in ("S3 (all three)", "without rules", "without reviewer", "without solver")) + " |")
    new = [r for r in rows if r["model"] != "Qwen3.8-27B"]
    out["gain_new_S4_minus_S0"] = boot_gain(new, lambda r: True, lambda r: r["final"])
    out["gain_new_S4_minus_S3"] = boot_gain(new, lambda r: r["rules"] and r["rev"] and r["solver"], lambda r: r["final"])
    for k in ("gain_new_S4_minus_S0", "gain_new_S4_minus_S3"):
        g = out[k]
        L.append(f"\n{k} (precision, points, five new models pooled): {g['diff']:+.1f} [{g['ci'][0]:+.1f}, {g['ci'][1]:+.1f}], p = {g['p']:.4f}")
    (ROOT / "exp/check/v6_ablation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / "exp/check/v6_ablation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
