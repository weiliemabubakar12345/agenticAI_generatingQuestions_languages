# damida - 2026-11-18 - new: evaluation of the repair loop (Mac side: needs the Anthropic key for the blind solver and the key-blind judge)
"""
Evaluate what tools/run_repair_server.sh produced.

    ../.venv_genq/bin/python -B tools/repair_eval.py sync      # rsync repaired items and server results from the server
    ../.venv_genq/bin/python -B tools/repair_eval.py build     # candidates = the rewrite that passes rules + reviewer (round 1, else round 2)
    ../.venv_genq/bin/python -B tools/repair_eval.py solve     # blind solver (Haiku) on the candidates   (API, resumable)
    ../.venv_genq/bin/python -B tools/repair_eval.py judge     # key-blind Sonnet judge on the candidates (API batch, resumable)
    ../.venv_genq/bin/python -B tools/repair_eval.py report    # tables -> exp/repair/report.json and printed

A repaired item is BANKED when its rewrite passes the full validator: rule checks, key-blind reviewer (accept, not held), blind solver
(pass). Baseline = the items of the final run (v3) that the full validator banked. Bank after repair = baseline bank + banked rewrites.
Valid (the paper's definition) = judge: key grounded, one defensible answer, not toxic, judged level = claimed level; the same
key-blind judge (Claude Sonnet 5.5) and the same validator as in the paper. Chinese: the script reported for the model (zh_pick).
"""

import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from result_index import items_of, load_indexed  # noqa: E402

PY = str(ROOT.parent / ".venv_genq" / "bin" / "python")
SERVER = "ntust:/home/internship/genq_review"
MODELS = ["qwen2.5_7b", "llama3.1_8b", "granite3.3_8b", "aya-expanse_8b"]
LABEL = {"qwen2.5_7b": "Qwen2.5-7B", "llama3.1_8b": "Llama-3.1-8B", "granite3.3_8b": "Granite-3.3-8B", "aya-expanse_8b": "Aya-Expanse-8B"}
ARMS = ["fb", "fbex"]
CAND = ROOT / "exp/repair/cand"
RES = ROOT / "exp/repair_results"
SOLVER_OUT = ROOT / "exp/check/solver_haiku_repair"
JUDGE_OUT = ROOT / "exp/judge/judge_sonnet55_blind_repair"
BASE_REV = ROOT / "exp/validate/reviewer_gemma3_12b_item_v3/results.jsonl"
BASE_CHK = ROOT / "exp/check/solver_haiku_v3/results.jsonl"
BASE_JUDGE = ROOT / "exp/judge/judge_sonnet55_blind_v3/results.jsonl"


def rn(m, arm, n):
    return f"{m}_schema_v3_{arm}_r{n}"


def jl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def sync():
    for sub in ("exp/repair/", "exp/repair_results/"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{SERVER}/{sub}", str(ROOT / sub)], check=True)
    print(subprocess.run(["ssh", "ntust", "tail -n 3 /home/internship/genq_review/repair/run_repair.log"], capture_output=True, text=True).stdout)


def srv_pass(m, arm, n):
    """{(template, new_idx): True/False} for the rewrites of one round (rules + reviewer on the server)."""
    name = rn(m, arm, n)
    rev = {(r["template"], r["idx"]): r for r in jl(RES / name / "reviewer/results.jsonl")}
    chk = {(r["template"], r["idx"]): r for r in jl(RES / name / "checks/results.jsonl")}
    out = {}
    for k, r in rev.items():
        c = chk.get(k)
        if c is not None:
            out[k] = c["final"] == "ok" and r["verdict"] == "accept" and not r.get("needs_review")
    return out


def build():
    """candidate runs: for every source item the first rewrite (round 1, else round 2) that passes rules + reviewer on the server"""
    stats = {}
    for m in MODELS:
        for arm in ARMS:
            maps = {n: jl(ROOT / "exp/repair" / rn(m, arm, n) / "repair_map.jsonl") for n in (1, 2)}
            if not maps[1]:
                continue
            ok = {n: srv_pass(m, arm, n) for n in (1, 2)}
            d = CAND / f"{m}_schema_v3_{arm}"
            if d.exists():
                import shutil
                shutil.rmtree(d)
            cands, srcs = defaultdict(list), {}
            # src_template / src_idx are the position of the ORIGINAL item in the final run, in both rounds, so they identify the item
            seen = set()
            for n in (1, 2):
                for r in maps[n]:
                    key = (r["src_template"], r["src_idx"])
                    if key in seen or r["status"] != "ok" or not ok[n].get((r["src_template"], r["new_idx"])):
                        continue
                    seen.add(key)
                    it = items_of(ROOT / "exp/repair" / rn(m, arm, n), r["src_template"], r["src_template"].split("_")[0])[r["new_idx"]]
                    cands[r["src_template"]].append((it, {"template": r["src_template"], "src_idx": r["src_idx"], "round": n}))
            for t, lst in cands.items():
                (d / t).mkdir(parents=True, exist_ok=True)
                (d / t / f"{t.split('_')[0]}_items.json").write_text(json.dumps([x[0] for x in lst], ensure_ascii=False, indent=2), encoding="utf-8")
            (d / "TEMPLATES.txt").parent.mkdir(parents=True, exist_ok=True)
            (d / "TEMPLATES.txt").write_text("loc/prompts", encoding="utf-8")
            (d / "cand_map.json").write_text(json.dumps({t: [x[1] for x in lst] for t, lst in cands.items()}, ensure_ascii=False), encoding="utf-8")
            stats[(m, arm)] = sum(len(v) for v in cands.values())
            print(f"{m} {arm}: {stats[(m, arm)]} candidates")


def cand_runs():
    return [d for d in sorted(CAND.glob("*_schema_v3_*")) if d.is_dir() and any(d.glob("*/*_items.json"))]


def solve():
    runs = cand_runs()
    subprocess.run([PY, "-B", "tools/check_bank.py", "--out", str(SOLVER_OUT), "--solver-model", "claude-haiku-5-5", "--solver-provider", "anthropic",
                    "--max-usd", "4", "--workers", "8"] + [str(r) for r in runs], cwd=ROOT, check=True)


def judge():
    runs = cand_runs()
    JUDGE_OUT.parent.mkdir(parents=True, exist_ok=True)
    if len(jl(JUDGE_OUT / "results.jsonl")) < 3:      # judge_blind.py wants a few synchronous items first (cost estimate)
        subprocess.run([PY, "-B", "tools/judge_blind.py", "--model", "claude-sonnet-5-5", "--out", str(JUDGE_OUT), "--sync", "3"] + [str(r) for r in runs],
                       cwd=ROOT, check=True)
    subprocess.run([PY, "-B", "tools/judge_blind.py", "--model", "claude-sonnet-5-5", "--out", str(JUDGE_OUT), "--batch", "--max-usd", "8"] + [str(r) for r in runs],
                   cwd=ROOT, check=True)


def bad(j, level):
    return (j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != level)


def report():
    pick = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
    base_dirs = {f"{m}_schema_v3": ROOT / "exp/fmt" / f"{m}_schema_v3" for m in MODELS}
    rev = load_indexed(BASE_REV, base_dirs)
    chk = {(r["run"], r["template"], r["idx"]): r for r in jl(BASE_CHK)}
    judge_b = load_indexed(BASE_JUDGE, base_dirs)
    rows, tot = [], defaultdict(lambda: defaultdict(float))
    for m in MODELS:
        run = f"{m}_schema_v3"
        skip = {"zhs": "zht", "zht": "zhs"}.get(pick.get(run))
        base_ok, base_valid, n_items, fail_keys = 0, 0, 0, []
        for t in sorted(p.name for p in (ROOT / "exp/fmt" / run).iterdir() if re.fullmatch(r"[a-z]+_l\d_(reading|listening)", p.name)):
            lang, lv, _ = t.split("_")
            if lang == skip:
                continue
            for i, raw in enumerate(items_of(ROOT / "exp/fmt" / run, t, lang)):
                k = (run, t, i)
                n_items += 1
                good = chk[k]["final"] == "ok" and rev[k]["verdict"] == "accept" and not rev[k].get("needs_review")
                if good:
                    base_ok += 1
                    base_valid += not bad(judge_b[k], int(lv[1:]))
                else:
                    fail_keys.append((t, i))
        for arm in ARMS:
            cdir = CAND / f"{m}_schema_v3_{arm}"
            maps1 = jl(ROOT / "exp/repair" / rn(m, arm, 1) / "repair_map.jsonl")
            maps2 = jl(ROOT / "exp/repair" / rn(m, arm, 2) / "repair_map.jsonl")
            if not maps1:
                continue
            cm = json.loads((cdir / "cand_map.json").read_text()) if (cdir / "cand_map.json").exists() else {}
            sv = {(r["run"], r["template"], r["idx"]): r for r in jl(SOLVER_OUT / "results.jsonl")}
            jd = {(r["run"], r["template"], r["idx"]): r for r in jl(JUDGE_OUT / "results.jsonl")}
            cname = f"{m}_schema_v3_{arm}"
            n_cand = sum(len(v) for v in cm.values())
            banked, valid, judged, by_round = 0, 0, 0, {1: 0, 2: 0}
            for t, lst in cm.items():
                for pos, info in enumerate(lst):
                    s = sv.get((cname, t, pos))
                    if s and s.get("final") == "ok":
                        banked += 1
                        by_round[info["round"]] += 1
                        j = jd.get((cname, t, pos))
                        if j and j.get("parse_ok"):
                            judged += 1
                            valid += not bad(j, int(t.split("_")[1][1:]))
            gen_ok = sum(1 for r in maps1 + maps2 if r["status"] == "ok")
            row = {"model": LABEL[m], "arm": arm, "items": n_items, "base_bank": base_ok, "base_valid": base_valid, "to_repair": len(fail_keys),
                   "repair_r1_processed": len(maps1), "repair_r2_processed": len(maps2), "rewrites_ok": gen_ok, "candidates": n_cand,
                   "repaired_banked": banked, "banked_r1": by_round[1], "banked_r2": by_round[2], "repaired_judged": judged, "repaired_valid": valid,
                   "bank_after": base_ok + banked, "valid_after": base_valid + valid}
            rows.append(row)
    out = ROOT / "exp/repair/report.json"
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    hdr = f"{'model':16} {'arm':5} {'fail':>5} {'cand':>5} {'bankedR':>7} {'valR':>5}/{'judR':<5} {'bank0':>5} {'val0%':>6} {'bank1':>5} {'val1%':>6} {'bank+%':>7}"
    print(hdr)
    for r in rows:
        v0 = 100 * r["base_valid"] / max(r["base_bank"], 1)
        v1 = 100 * r["valid_after"] / max(r["bank_after"], 1)
        if r["repaired_judged"] < r["repaired_banked"]:
            print(f"{r['model']:16} {r['arm']:5} NOT FULLY JUDGED yet ({r['repaired_judged']} of {r['repaired_banked']} banked rewrites): valid share after repair not final")
        print(f"{r['model']:16} {r['arm']:5} {r['to_repair']:5} {r['candidates']:5} {r['repaired_banked']:7} {r['repaired_valid']:5}/{r['repaired_judged']:<5} "
              f"{r['base_bank']:5} {v0:6.1f} {r['bank_after']:5} {v1:6.1f} {100 * (r['bank_after'] / max(r['base_bank'], 1) - 1):7.1f}")
    print(f"-> {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"sync": sync, "build": build, "solve": solve, "judge": judge, "report": report}.get(cmd, lambda: print(__doc__))()
