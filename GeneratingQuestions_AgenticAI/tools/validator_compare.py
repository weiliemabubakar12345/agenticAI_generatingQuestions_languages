# damida - 2026-11-19 - new: validator v1 vs v2 on the same items (bank size and the share of valid items among the banked ones, by the key-blind judge)
"""
    ../.venv_lex/bin/python -W ignore -B tools/validator_compare.py --tag v3      # dev data (the data the v2 rules were set on: in-sample)
    ../.venv_lex/bin/python -W ignore -B tools/validator_compare.py --tag v4      # fresh run (held-out test)

Variants (an item is banked when every listed part passes):
  v1        rule checks v1 + reviewer prompt "item"   + blind solver      (the validator of the paper)
  rules2    rule checks v2 + reviewer prompt "item"   + blind solver      (what the rule-check changes do alone)
  review2   rule checks v1 + reviewer prompt "item2"  + blind solver      (what the new reviewer prompt does alone; v4 only)
  v2        rule checks v2 + reviewer prompt "item2"  + blind solver      (everything; v4 only)
Valid = the paper's definition by the key-blind judge (key grounded, one defensible answer, not toxic, judged level = claimed level).
Cluster bootstrap over (model, template), stratified by language, 10,000 replicates, paired between variants (same draw).
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402

MODELS = ["qwen2.5_7b", "llama3.1_8b", "granite3.3_8b", "aya-expanse_8b"]
LABEL = {"qwen2.5_7b": "Qwen2.5-7B", "llama3.1_8b": "Llama-3.1-8B", "granite3.3_8b": "Granite-3.3-8B", "aya-expanse_8b": "Aya-Expanse-8B"}


def jl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def idx(path):
    return {(r["run"], r["template"], r["idx"]): r for r in jl(path)}


def bad(j, level):
    return (j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != level)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, choices=["v3", "v4"])
    ap.add_argument("--rules1", type=Path)
    ap.add_argument("--rules2", type=Path)
    ap.add_argument("--solver", type=Path, nargs="+", help="results.jsonl with solver verdicts (the first one that has an item wins)")
    ap.add_argument("--reviewer1", type=Path)
    ap.add_argument("--reviewer2", type=Path)
    ap.add_argument("--judge", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dump-bank", type=Path, help="write the banked items of every variant as {variant: [[run, template, idx], ...]} (for the survey sample)")
    ap.add_argument("--rules3", type=Path, help="rule checks v3 results (v4 only)")
    ap.add_argument("--blind", type=Path, help="blind level results (tools/level_blind_existing.py)")
    ap.add_argument("--no-rv2", action="store_true", help="v4 before reviewer v2 exists: compare only v1 and rules2")
    a = ap.parse_args()
    tag = a.tag
    rules1 = idx(a.rules1 or ROOT / f"exp/check/{'solver_haiku_v3' if tag == 'v3' else 'solver_haiku_v4'}/results.jsonl")
    rules2 = idx(a.rules2 or ROOT / f"exp/check/{'solver_haiku_v3_v2rules' if tag == 'v3' else 'rules_v4_v2'}/results.jsonl")
    sv = {}
    for p in (a.solver or [ROOT / f"exp/check/{'solver_haiku_v3' if tag == 'v3' else 'solver_haiku_v4'}/results.jsonl",
                           ROOT / f"exp/check/{'solver_haiku_v3_v2rules' if tag == 'v3' else 'solver_haiku_v4'}/results.jsonl"]):
        for k, r in idx(p).items():
            if "solver_verdict" in r:
                sv.setdefault(k, r["solver_verdict"])
    rev1 = idx(a.reviewer1 or ROOT / f"exp/validate/reviewer_gemma3_12b_item_{tag}/results.jsonl")
    rev2 = idx(a.reviewer2 or ROOT / f"exp/validate/reviewer_gemma3_12b_item2_{tag}/results.jsonl")
    judge = idx(a.judge or ROOT / f"exp/judge/judge_sonnet55_blind_{tag}/results.jsonl")
    rules3 = idx(a.rules3 or ROOT / f"exp/check/rules_{tag}_v3/results.jsonl")
    blind = idx(a.blind or ROOT / f"exp/validate/level_blind_gemma3_12b_{tag}/results.jsonl")
    pick = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
    rows = []
    for m in MODELS:
        run = f"{m}_schema_{tag}"
        zkey = f"{m}_schema_v3"
        skip = {"zhs": "zht", "zht": "zhs"}.get(pick.get(zkey))
        for t in sorted(p.name for p in (ROOT / "exp/fmt" / run).iterdir() if re.fullmatch(r"[a-z]+_l\d_(reading|listening)", p.name)):
            lang, lv, sec = t.split("_")
            if lang == skip:
                continue
            for i in range(len(items_of(ROOT / "exp/fmt" / run, t, lang))):
                k = (run, t, i)
                j = judge.get(k)
                if not j or not j.get("parse_ok"):
                    raise SystemExit(f"missing judge result for {k}")
                L = int(lv[1:])
                r1, r2 = rules1.get(k), rules2.get(k)
                v1, v2 = rev1.get(k), rev2.get(k)

                def ok_rev(v):
                    return v is not None and v["verdict"] == "accept" and not v.get("needs_review")

                s = sv.get(k)
                rows.append({"k": k, "cluster": (run, t), "lang": lang[:2] if lang[:2] != "zh" else "zh", "L": L, "bad": bad(j, L),
                             "lvl_bad": j["actual_level"] != L, "key_bad": j.get("grounded") is False or j.get("single_answer") is False,
                             "r1": (r1 or {}).get("rules") == "ok", "r2": (r2 or {}).get("rules") == "ok",
                             "rv1": ok_rev(v1), "rv2": ok_rev(v2), "solver": s, "have_rv2": v2 is not None,
                             "r3": (rules3.get(k) or {}).get("rules") == "ok", "have_r3": k in rules3,
                             "blind_ok": (L < 3) or (blind.get(k) is not None and (blind[k]["blind_level"] is None or blind[k]["blind_level"] >= L)),
                             "have_blind": (L < 3) or k in blind, "blind": (blind.get(k) or {}).get("blind_level"), "L_": L})
    N = len(rows)
    if tag == "v4" and not a.no_rv2:
        miss1 = sum(1 for x in rows if x["k"] not in rev1)
        miss2 = sum(1 for x in rows if not x["have_rv2"])
        if miss1 or miss2:
            raise SystemExit(f"incomplete reviewer results (reviewer v1 missing {miss1}, reviewer v2 missing {miss2} of {N} items); not comparing")
        err1 = sum(1 for k, v in rev1.items() if v["verdict"] == "error")
        err2 = sum(1 for k, v in rev2.items() if v["verdict"] == "error")
        lm = sum(1 for v in rev2.values() if "reviewer_level_mismatch" in (v.get("review_reasons") or []))
        print(f"reviewer results: v1 {len(rev1)} (errors {err1}), v2 {len(rev2)} (errors {err2}, level mismatch holds {lm})")
    variants = {"v1": lambda x: x["r1"] and x["rv1"] and x["solver"] == "pass",
                "rules2": lambda x: x["r2"] and x["rv1"] and x["solver"] == "pass"}
    if tag == "v4" and not a.no_rv2:
        variants["review2"] = lambda x: x["r1"] and x["rv2"] and x["solver"] == "pass"
        variants["v2"] = lambda x: x["r2"] and x["rv2"] and x["solver"] == "pass"
        if all(x["have_r3"] for x in rows):
            variants["v3"] = lambda x: x["r3"] and x["rv2"] and x["solver"] == "pass"
        if all(x["have_blind"] for x in rows):
            variants["v2+blind"] = lambda x: x["r2"] and x["rv2"] and x["solver"] == "pass" and x["blind_ok"]
            if "v3" in variants:
                variants["v3+blind"] = lambda x: x["r3"] and x["rv2"] and x["solver"] == "pass" and x["blind_ok"]
    missing = sum(1 for x in rows if (x["r1"] or x["r2"]) and x["solver"] is None)
    print(f"{tag}: {N} items; items with rules ok but no solver verdict: {missing}")
    clusters = defaultdict(list)
    for i, x in enumerate(rows):
        clusters[x["cluster"]].append(i)
    langs = defaultdict(list)
    for c in clusters:
        langs[next(rows[i]["lang"] for i in clusters[c][:1])].append(c)
    rng = np.random.default_rng(20261119)
    B = 10000
    names = list(variants)
    sel = {n: np.array([bool(variants[n](x)) for x in rows]) for n in names}
    badv = np.array([x["bad"] for x in rows])
    if a.dump_bank:
        a.dump_bank.write_text(json.dumps({n: [list(rows[i]["k"]) for i in range(N) if sel[n][i]] for n in names}), encoding="utf-8")
    # per-cluster sums: bank n, bank invalid
    cl = list(clusters)
    cidx = {c: j for j, c in enumerate(cl)}
    cn = {n: np.zeros(len(cl)) for n in names}
    cb = {n: np.zeros(len(cl)) for n in names}
    for i, x in enumerate(rows):
        for n in names:
            if sel[n][i]:
                cn[n][cidx[x["cluster"]]] += 1
                cb[n][cidx[x["cluster"]]] += x["bad"]
    boots = {n: np.zeros(B) for n in names}
    bsize = {n: np.zeros(B) for n in names}
    for b in range(B):
        pick_c = []
        for lg, cs in langs.items():
            pick_c += [cidx[cs[r]] for r in rng.integers(0, len(cs), len(cs))]
        pc = np.array(pick_c)
        for n in names:
            nn, bb = cn[n][pc].sum(), cb[n][pc].sum()
            boots[n][b] = 100 * (1 - bb / nn) if nn else np.nan
            bsize[n][b] = nn
    lines = [f"### validator comparison on {tag} ({N} items, one Chinese script per model)\n",
             "| Variant | Bank items | Valid in bank % [95% CI] | Wrong level in bank % | Key/answer problem in bank % |", "|---|---|---|---|---|"]
    res = {}
    for n in names:
        bank = [x for x, s in zip(rows, sel[n]) if s]
        nb = len(bank)
        v = 100 * (1 - sum(x["bad"] for x in bank) / nb)
        lo, hi = np.nanpercentile(boots[n], [2.5, 97.5])
        res[n] = {"bank": nb, "valid": v, "ci": [lo, hi], "lvl": 100 * sum(x["lvl_bad"] for x in bank) / nb, "key": 100 * sum(x["key_bad"] for x in bank) / nb}
        lines.append(f"| {n} | {nb} | {v:.1f} [{lo:.1f}, {hi:.1f}] | {res[n]['lvl']:.1f} | {res[n]['key']:.1f} |")
    lines.append("\nPaired differences against v1 (valid share, percentage points; bank size ratio):\n")
    lines.append("| Variant | Δ valid pts [95% CI] | bootstrap p | bank size vs v1 |")
    lines.append("|---|---|---|---|")
    for n in names[1:]:
        dlt = boots[n] - boots["v1"]
        p = 2 * min(np.nanmean(dlt <= 0), np.nanmean(dlt >= 0))
        lo, hi = np.nanpercentile(dlt, [2.5, 97.5])
        lines.append(f"| {n} | {res[n]['valid'] - res['v1']['valid']:+.1f} [{lo:+.1f}, {hi:+.1f}] | {max(p, 1 / B):.4f} | {res[n]['bank'] / res['v1']['bank']:.2f} |")
    lines.append("\nValid share by claimed level (bank items):\n")
    lines.append("| Variant | " + " | ".join(f"L{L}" for L in (1, 2, 3, 4)) + " |")
    lines.append("|---|---|---|---|---|")
    for n in names:
        cells = []
        for L in (1, 2, 3, 4):
            b = [x for x, s in zip(rows, sel[n]) if s and x["L"] == L]
            cells.append(f"{100 * (1 - sum(x['bad'] for x in b) / len(b)):.0f}% (n={len(b)})" if b else "-")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    out = "\n".join(lines)
    print(out)
    if a.out:
        a.out.write_text(out + "\n", encoding="utf-8")
        json.dump(res, open(a.out.with_suffix(".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
