# damida - 2026-11-24 - new: run the blind solver (validator/solver.py, v1 prompt) on a given list of items, one call at a time and paced
# for a rate-limited API (OpenRouter new accounts: 20 requests/minute per model). Used to re-run the solver of Round 2 with a model of
# another family (openai/gpt-4.1) on the items that reach the solver stage, as a check of judge-solver circularity.
"""
    ../.venv_lex/bin/python -B tools/solver_keys_paced.py KEYS.json --out exp/check/solver_gpt41_v3 --model openai/gpt-4.1 --provider openrouter
KEYS.json = [{"run","template","idx"}, ...]; results are appended to <out>/results.jsonl in the format of tools/check_bank.py (solver fields;
"rules" copied from exp/check/solver_haiku_v3); items already in the file are skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402
from validator.solver import make_solver_client, solve_item  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("keys", type=Path)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--provider", default="openrouter")
ap.add_argument("--gap", type=float, default=4.0, help="minimum seconds between calls")
a = ap.parse_args()
res = a.out / "results.jsonl"
a.out.mkdir(parents=True, exist_ok=True)
done = {(r["run"], r["template"], r["idx"]) for r in map(json.loads, res.read_text().splitlines())} if res.exists() else set()
base = {(r["run"], r["template"], r["idx"]): r for r in map(json.loads, (ROOT / "exp/check/solver_haiku_v3/results.jsonl").read_text().splitlines())}
todo = [k for k in ((d["run"], d["template"], d["idx"]) for d in json.loads(a.keys.read_text())) if k not in done]
print(f"{len(todo)} items to solve", flush=True)
client = make_solver_client(a.provider, a.model)
with res.open("a", encoding="utf-8") as f:
    for n, k in enumerate(todo, 1):
        it = items_of(ROOT / "exp/fmt" / k[0], k[1], k[1].split("_")[0])[k[2]]
        for attempt in range(6):
            t0 = time.time()
            sv = solve_item(client, it, k[1].split("_")[0])
            time.sleep(max(0.0, a.gap - (time.time() - t0)))
            if not sv.get("solver_error"):
                break
            time.sleep(15 * (attempt + 1))
        if sv.get("solver_error"):
            print(f"!! {k}: {sv['solver_reason'][:100]}", flush=True)
            continue
        rec = {"run": k[0], "template": k[1], "idx": k[2], "rules": base[k]["rules"], "rule_issues": base[k].get("rule_issues", []),
               "solver_model": a.model, **{x: y for x, y in sv.items() if x != "solver_options"}}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        if n % 25 == 0:
            print(f"{n}/{len(todo)}", flush=True)
print("done", flush=True)
