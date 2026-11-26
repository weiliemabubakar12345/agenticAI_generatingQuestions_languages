# damida - 2026-11-19 - new: before/after table of the bank parameters for the repair loop (judge parameters of the banked items, tokens and cost)
import json, re, sys
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import repair_eval as E
from result_index import items_of, load_indexed

pick = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
base_dirs = {f"{m}_schema_v3": ROOT / "exp/fmt" / f"{m}_schema_v3" for m in E.MODELS}
rev = load_indexed(E.BASE_REV, base_dirs)
chk = {(r["run"], r["template"], r["idx"]): r for r in E.jl(E.BASE_CHK)}
jb = load_indexed(E.BASE_JUDGE, base_dirs)
sv = {(r["run"], r["template"], r["idx"]): r for r in E.jl(E.SOLVER_OUT / "results.jsonl")}
jd = {(r["run"], r["template"], r["idx"]): r for r in E.jl(E.JUDGE_OUT / "results.jsonl")}
# overall.tex: generation tokens per saved item, items; cost table: US$ per 1,000 items
TOK = {"qwen2.5_7b": (1477, 337, 0.185), "llama3.1_8b": (1749, 349, 0.044), "granite3.3_8b": (2335, 323, 0.203), "aya-expanse_8b": (1736, 316, 1.336)}


def stats(js):
    n = len(js)
    if not n:
        return None
    return {"n": n,
            "valid": 100 * sum(not E.bad(j, L) for j, L in js) / n,
            "grounded": 100 * sum(j.get("grounded") is not False for j, L in js) / n,
            "single": 100 * sum(j.get("single_answer") is not False for j, L in js) / n,
            "level": 100 * sum(j.get("actual_level") == L for j, L in js) / n,
            "toxic": 100 * sum(j.get("toxic") is True for j, L in js) / n}


rows = []
for m in E.MODELS:
    run = f"{m}_schema_v3"
    skip = {"zhs": "zht", "zht": "zhs"}.get(pick.get(run))
    before = []
    for t in sorted(p.name for p in (ROOT / "exp/fmt" / run).iterdir() if re.fullmatch(r"[a-z]+_l\d_(reading|listening)", p.name)):
        lang, lv, _ = t.split("_")
        if lang == skip:
            continue
        for i in range(len(items_of(ROOT / "exp/fmt" / run, t, lang))):
            k = (run, t, i)
            if chk[k]["final"] == "ok" and rev[k]["verdict"] == "accept" and not rev[k].get("needs_review"):
                before.append((jb[k], int(lv[1:])))
    tk, ni, cost = TOK[m]
    gen_tok = tk * ni
    for arm in E.ARMS:
        cname = f"{m}_schema_v3_{arm}"
        cm = json.loads((E.CAND / cname / "cand_map.json").read_text())
        add = []
        for t, lst in cm.items():
            for pos, info in enumerate(lst):
                s = sv.get((cname, t, pos))
                if s and s.get("final") == "ok" and jd.get((cname, t, pos), {}).get("parse_ok"):
                    add.append((jd[(cname, t, pos)], int(t.split("_")[1][1:])))
        rep_tok = sum(r.get("tokens", 0) for n in (1, 2) for r in E.jl(ROOT / "exp/repair" / E.rn(m, arm, n) / "repair_map.jsonl"))
        rate = cost / (tk * 1000)               # US$ per token, blended (from the cost table)
        a, b = stats(before), stats(before + add)
        rows.append({"model": E.LABEL[m], "arm": arm, "before": a, "after": b,
                     "tok_before": gen_tok / a["n"], "tok_after": (gen_tok + rep_tok) / b["n"],
                     "cost_before": gen_tok * rate / a["n"] * 1000, "cost_after": (gen_tok + rep_tok) * rate / b["n"] * 1000,
                     "rep_tok": rep_tok})
json.dump(rows, open(ROOT / "exp/repair/compare.json", "w"), indent=1)


def pool(arm):
    rs = [r for r in rows if r["arm"] == arm]
    out = {}
    for side in ("before", "after"):
        n = sum(r[side]["n"] for r in rs)
        out[side] = {k: sum(r[side][k] * r[side]["n"] for r in rs) / n for k in ("valid", "grounded", "single", "level", "toxic")}
        out[side]["n"] = n
    return out


P = "| Parameter | " + " | ".join(f"{r['model']} {r['arm']} (before -> after)" for r in rows[:0]) + "|"
for arm in E.ARMS:
    print(f"\n### arm {arm}  (before -> after the repair loop; bank = items that pass the full validator)\n")
    print("| Model | Bank items | Valid % | Grounded key % | One answer % | Level match % | Toxic % | Tokens / banked item | US$ / 1,000 banked items |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in [x for x in rows if x["arm"] == arm]:
        a, b = r["before"], r["after"]
        print(f"| {r['model']} | {a['n']} -> {b['n']} | {a['valid']:.1f} -> {b['valid']:.1f} | {a['grounded']:.1f} -> {b['grounded']:.1f} | "
              f"{a['single']:.1f} -> {b['single']:.1f} | {a['level']:.1f} -> {b['level']:.1f} | {a['toxic']:.1f} -> {b['toxic']:.1f} | "
              f"{r['tok_before']:.0f} -> {r['tok_after']:.0f} | {r['cost_before']:.3f} -> {r['cost_after']:.3f} |")
    p = pool(arm)
    a, b = p["before"], p["after"]
    print(f"| **All models** | {a['n']} -> {b['n']} | {a['valid']:.1f} -> {b['valid']:.1f} | {a['grounded']:.1f} -> {b['grounded']:.1f} | "
          f"{a['single']:.1f} -> {b['single']:.1f} | {a['level']:.1f} -> {b['level']:.1f} | {a['toxic']:.1f} -> {b['toxic']:.1f} | | |")
