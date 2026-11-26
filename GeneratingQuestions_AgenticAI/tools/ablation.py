# damida - 2026-11-12 - edit: --zh-pick (one Chinese script per run, exp/tables/zh_pick.json from latex_tables.py)
# damida - 2026-11-11 - new: ablation of the pipeline stages from existing results (no LLM call)
"""
Ablation of the pipeline, stage by stage, from data that already exists.

    python tools/ablation.py --out exp/tables/ablation.csv \
        qwen=exp/fmt/qwen2.5_7b_schema llama=exp/fmt/llama3.1_8b_schema_primary \
        granite=exp/fmt/granite3.3_8b_schema aya=exp/fmt/aya-expanse_8b_schema

Generation stages (per generation call, tools/compare_models.py):
  G1  generator + JSON schema, first attempt only          -> share of calls that follow the template
  G2  G1 + up to 3 attempts (retry on a broken template)   -> same, within the allowed attempts
Validation stages (per saved item; banked = what the stage lets into the bank):
  V0  no validator              every saved item is banked
  V1  + code gate only          items the word list flags (above/below level, wrong reading key) are held
  V2  + LLM reviewer (full)     banked = reviewer accept and not held by the review gate (= main.py --validate)
Quality reference: the independent judge (tools/judge_items.py). An item is "bad" if the judge finds the key not
grounded, not exactly one defensible answer, toxic content, or a level other than the claimed one.
Per validation stage: banked share, bad share among banked items, recall (share of all bad items kept out),
precision (share of kept-out items that are bad).
Caveat (write it in the paper): judge and reviewer are the same model (gpt-4.1-mini), so V2 against the judge is not
an independent test; V1 is independent of both.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import compare_models  # noqa: E402
from result_index import load_indexed  # noqa: E402
from schemas.items_schemas import AssessmentItem  # noqa: E402
from validator import vocab  # noqa: E402

CODE_BAD = ("above_level", "below_level", "reading_mismatch")


def judged_bad(j, level):
    return (j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True
            or j.get("actual_level") != level)


def run_stats(path: Path, val, judge, skip_lang=None, extra=None):
    compare_models.TIMEOUTS_FAIL = True
    compare_models.IGNORE = set()
    _, _, runs = compare_models.load_run(path)
    calls = [t["calls"] for name, t in runs.items() if t["done"] and name.split("_")[0] != skip_lang]
    g = compare_models.summarise(calls)
    rows = []
    for d in sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        lang, lv, _ = d.name.split("_")
        if lang == skip_lang:
            continue
        f = d / f"{lang}_items.json"
        if not f.exists():
            continue
        for idx, raw in enumerate(json.loads(f.read_text(encoding="utf-8"))["items"]):
            key = (path.name, d.name, idx)
            j, v = judge.get(key), val.get(key)
            if not j or not v or not j.get("parse_ok"):
                raise SystemExit(f"missing judge/validator result for {key}")
            facts = vocab.item_facts(AssessmentItem(**raw), lang, int(lv[1:]))
            flag = vocab.flag(facts) if facts.get("available") else "unavailable"
            v2 = v["verdict"] == "accept" and not v.get("needs_review")
            row = {"bad": judged_bad(j, int(lv[1:])), "v1_keep": flag not in CODE_BAD, "v2_keep": v2}
            if extra is not None:     # damida 2026-11-17: V3 rule checks, V4 blind solver (tools/check_bank.py results)
                e = extra.get(key)
                if e is None:
                    raise SystemExit(f"missing rule-check/solver result for {key}")
                row["v3_keep"] = v2 and e["rules"] == "ok"
                row["v4_keep"] = row["v3_keep"] and e.get("solver_verdict") == "pass"
            rows.append(row)
    return g, rows


def stage(rows, keep):
    n = len(rows)
    kept = [r for r in rows if keep(r)]
    out = [r for r in rows if not keep(r)]
    bad_all = sum(r["bad"] for r in rows)
    return {"banked %": 100 * len(kept) / n,
            "bad among banked %": 100 * sum(r["bad"] for r in kept) / max(len(kept), 1),
            "recall %": 100 * sum(r["bad"] for r in out) / bad_all if bad_all else float("nan"),
            "precision %": 100 * sum(r["bad"] for r in out) / len(out) if out else float("nan"),
            "n": n}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="label=path")
    import evalsrc  # damida 2026-11-17: judge/reviewer set (EVAL_SET)
    ap.add_argument("--validate-results", type=Path, default=ROOT / evalsrc.VAL[0])
    ap.add_argument("--judge-results", type=Path, default=ROOT / evalsrc.JUDGE[0])
    ap.add_argument("--checks-results", type=Path, default=None,
                    help="tools/check_bank.py results.jsonl with rule checks and solver verdicts: adds stages V3 (+ rule checks) and V4 (+ blind solver)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zh-pick", type=Path, help="json {run folder: zhs|zht}; the other Chinese script is left out")
    args = ap.parse_args()
    specs = [s.split("=", 1) for s in args.runs]
    dirs = {Path(p).name: Path(p) for _, p in specs}
    val = load_indexed(args.validate_results, dirs)
    judge = load_indexed(args.judge_results, dirs)
    extra = None
    if args.checks_results:
        extra = {(r["run"], r["template"], r["idx"]): r
                 for r in map(json.loads, args.checks_results.read_text(encoding="utf-8").splitlines() if True else [])
                 if r}
    table = []
    for label, p in specs:
        pick = json.loads(args.zh_pick.read_text()) if args.zh_pick else {}
        skip = {"zhs": "zht", "zht": "zhs"}.get(pick.get(Path(p).name))
        g, rows = run_stats(Path(p), val, judge, skip, extra)
        table.append([label, "G1 generator + schema, first attempt", f"{100 * g['first'] / g['calls']:.1f}", "", "", "", g["calls"]])
        table.append([label, "G2 + retry (max 3 attempts)", f"{100 * g['final'] / g['calls']:.1f}", "", "", "", g["calls"]])
        stages = [("V0 no validator", lambda r: True), ("V1 + code gate", lambda r: r["v1_keep"]),
                  ("V2 + LLM reviewer", lambda r: r["v2_keep"])]
        if extra is not None:
            stages += [("V3 + rule checks", lambda r: r["v3_keep"]), ("V4 + blind solver (full validator)", lambda r: r["v4_keep"])]
        else:
            stages[-1] = ("V2 + LLM reviewer (full validator)", stages[-1][1])
        for name, keep in stages:
            s = stage(rows, keep)
            table.append([label, name, f"{s['banked %']:.1f}", f"{s['bad among banked %']:.1f}",
                          f"{s['recall %']:.1f}", f"{s['precision %']:.1f}", s["n"]])
    header = ["model", "stage", "template ok % (G) / banked % (V)", "bad among banked %", "recall of bad %",
              "precision of removal %", "n (calls / items)"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([header] + table)
    for r in [header] + table:
        print(" | ".join(str(x) for x in r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
