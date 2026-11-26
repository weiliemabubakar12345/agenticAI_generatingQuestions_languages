# damida - 2026-11-24 - edit: --solver-v2
# damida - 2026-11-16 - new: run the rule checks (and optionally the blind solver) over banks that already exist
"""
Check saved item banks with the new validator steps, without generating anything again.

    # rule checks only (no LLM, free)
    ../.venv_genq/bin/python tools/check_bank.py --out exp/check/rules \
        exp/fmt/qwen2.5_7b_schema exp/fmt/llama3.1_8b_schema_primary \
        exp/fmt/granite3.3_8b_schema exp/fmt/aya-expanse_8b_schema

    # plus the blind solver on the items the rules let through (costs API money; capped by --max-usd)
    ../.venv_genq/bin/python tools/check_bank.py --out exp/check/sonnet55 \
        --solver-model claude-sonnet-5-5 --solver-provider anthropic --max-usd 15 RUNS...

    # also write cleaned copies of the banks (only items with verdict ok) into --clean-dir
    ... --clean-dir exp/clean

The original banks are never changed (the paper's numbers are computed from them).
Output in --out:
  results.jsonl   one line per item: run, template, idx, rules verdict + issues, solver verdict + reason
  summary.txt     per run and language: items, rejected / held by rules, held by the solver, clean
Resumable: items already in results.jsonl are skipped (delete the file to start over).
Final verdict per item: reject (a rule rejects) > hold (a rule holds, or the solver did not pass) > ok.
"""

import argparse
import json
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from result_index import items_of  # noqa: E402
from validator.item_checks import check_item, verdict as rule_verdict  # noqa: E402

PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00),
         "gpt-4.1-mini": (0.40, 1.60)}   # US$ per 1M tokens (input, output), for the spend cap only


def template_dirs(run: Path):
    for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        parts = d.name.split("_")              # e.g. zhs_l3_reading
        if len(parts) == 3 and parts[1].startswith("l") and parts[1][1:].isdigit():
            yield d.name, parts[0], int(parts[1][1:]), parts[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--solver-model", default=None, help="without it only the rule checks run")
    ap.add_argument("--solver-provider", default="anthropic")
    ap.add_argument("--max-usd", type=float, default=5.0, help="stop before the estimated solver spend passes this")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--clean-dir", type=Path, default=None, help="write banks with only the 'ok' items here")
    ap.add_argument("--solve-all", action="store_true", help="run the solver on every item, also on items a rule check rejects or holds (to compare validator variants on the same items)")
    ap.add_argument("--v3", action="store_true", help="validator v3 rule checks = v2 + the frozen level model (validator/level_model.py)")
    ap.add_argument("--solver-v2", action="store_true", help="solver v2 (validator/solver.py: always-major list + evidence quote checked against the stimulus)")
    ap.add_argument("--v2", action="store_true", help="validator v2 rule checks (validator/item_checks.py; the lexical check needs the ../.venv_lex packages)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    res_file = args.out / "results.jsonl"
    done = {}
    if res_file.exists():
        for line in res_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["run"], r["template"], r["idx"])] = r

    solver = None
    if args.solver_model:
        from validator.solver import make_solver_client, solve_item
        solver = make_solver_client(args.solver_provider, args.solver_model)
    pin, pout = PRICE.get(args.solver_model or "", (0.0, 0.0))

    def spent():
        u = getattr(solver, "usage", {}) or {}
        return (u.get("prompt_tokens", 0) * pin + u.get("completion_tokens", 0) * pout) / 1e6

    todo, items = [], {}
    for run in args.runs:
        for tname, lang, level, section in template_dirs(run):
            for idx, raw in enumerate(items_of(run, tname, lang)):
                key = (run.name, tname, idx)
                items[key] = raw
                if key not in done or (solver and "solver_verdict" not in done[key] and (done[key]["rules"] == "ok" or args.solve_all)):
                    todo.append((key, lang, level, section, raw))
    print(f"{len(items)} items, {len(done)} already checked, {len(todo)} to check"
          + (f" (solver {args.solver_model}, cap US${args.max_usd})" if solver else " (rules only)"))

    lock, stop = threading.Lock(), threading.Event()
    out = res_file.open("a", encoding="utf-8")

    def work(job):
        key, lang, level, section, raw = job
        if stop.is_set():
            return
        issues = check_item(raw, lang, level, section, v2=args.v2, v3=args.v3)
        rec = {"run": key[0], "template": key[1], "idx": key[2], "lang": lang, "level": level, "section": section,
               "item_id": raw.get("id"), "rules": rule_verdict(issues), "rule_issues": [i.as_dict() for i in issues]}
        if solver and (rec["rules"] == "ok" or args.solve_all):
            if pin and spent() + 0.02 > args.max_usd:
                stop.set()
                return
            sv = solve_item(solver, raw, lang, v2=args.solver_v2)
            if sv.get("solver_error"):
                print(f"!! solver call failed on {key}: {sv['solver_reason']} (not written)")
                return
            rec.update({k: v for k, v in sv.items()})
        rec["final"] = ("reject" if rec["rules"] == "reject" else
                        "hold" if rec["rules"] == "hold" or rec.get("solver_verdict", "pass") != "pass" else "ok")
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            done[key] = rec

    with ThreadPoolExecutor(args.workers if solver else 1) as ex:
        list(ex.map(work, todo))
    out.close()
    if stop.is_set():
        print(f"!! spend cap reached (~US${spent():.2f} of {args.max_usd}); rerun the same command to continue")

    # ---- summary
    table = defaultdict(Counter)
    codes = defaultdict(Counter)
    for key, r in done.items():
        g = (r["run"], r["lang"])
        table[g]["items"] += 1
        table[g][r.get("final", r["rules"])] += 1
        table[g]["solver_checked"] += "solver_verdict" in r
        for i in r["rule_issues"]:
            codes[r["lang"]][i["code"]] += 1
    lines = [f"{'run':30} {'lang':4} {'items':>5} {'reject':>6} {'hold':>5} {'ok':>5} {'ok %':>5}  solver-checked"]
    for (run, lang), c in sorted(table.items()):
        lines.append(f"{run:30} {lang:4} {c['items']:5} {c['reject']:6} {c['hold']:5} {c['ok']:5} "
                     f"{100 * c['ok'] / max(c['items'], 1):5.0f}  {c['solver_checked']}")
    lines.append("\nrule issues per language:")
    for lang, c in sorted(codes.items()):
        lines.append(f"  {lang}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    if solver:
        lines.append(f"\nsolver {args.solver_model}: ~US${spent():.2f} this run")
    (args.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---- cleaned copies
    if args.clean_dir:
        keep = defaultdict(list)
        for key in sorted(items, key=lambda k: (k[0], k[1], k[2])):
            r = done.get(key)
            if r and r.get("final") == "ok":
                keep[(key[0], key[1], r["lang"])].append(items[key])
        for (run, tname, lang), its in keep.items():
            d = args.clean_dir / run / tname
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{lang}_items.json").write_text(json.dumps(its, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"cleaned banks written to {args.clean_dir} ({sum(len(v) for v in keep.values())} items)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
