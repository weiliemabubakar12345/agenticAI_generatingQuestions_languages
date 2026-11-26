# damida - 2026-11-25 - new: confidence interval of the gain of the FULL validator (S4 - S0) and a leave-one-out ablation
"""
tools/bootstrap_stats.py tests only the gain of stage S2 (code gate + reviewer), from the time the validator had two
checks. This script adds, with the same cluster bootstrap (templates resampled within language, same seed and B, same
template draw for every model):

  * the gain of the full validator S4 - S0 per model and pooled over the four models (valid share in the bank minus
    valid share of all saved items; pooled = ratio of sums over models),
  * a leave-one-out ablation: the full validator without one check at a time (code gate, reviewer, solver), pooled,
    with the paired difference to the full validator. Without the rule checks it cannot be computed, because the
    solver was run only on items that passed the rule checks.

    ../.venv_genq/bin/python -B tools/validator_gain_ci.py      # main results (ROUND=3 default), writes exp/stats/validator_gain_round3.json
    ROUND=1 ZH_PICK=exp/backup_round1_20261118/tables/zh_pick.json ../.venv_genq/bin/python -B tools/validator_gain_ci.py   # first round
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import evalsrc  # noqa: E402
from result_index import load_indexed  # noqa: E402
from schemas.items_schemas import AssessmentItem  # noqa: E402
from validator import vocab  # noqa: E402
from bootstrap_stats import B, SEED, CODE_BAD, valid  # noqa: E402

VARIANTS = ["all", "full", "no_gate", "no_reviewer", "no_solver"]


def collect():
    zh = json.loads((ROOT / os.environ.get("ZH_PICK", "exp/tables/zh_pick.json")).read_text())
    runs = [(m, ROOT / p) for m, p in evalsrc.RUNS]
    dirs = {p.name: p for _, p in runs}
    judge = load_indexed(ROOT / evalsrc.JUDGE[0], dirs)
    val = load_indexed(ROOT / evalsrc.VAL[0], dirs)
    extra = {(r["run"], r["template"], r["idx"]): r
             for r in map(json.loads, (ROOT / evalsrc.CHECKS).read_text(encoding="utf-8").splitlines()) if r}
    sums, missing_solver = {}, 0
    for model, run in runs:
        for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            lang, lv, _ = d.name.split("_")
            if lang in ("zhs", "zht") and lang != zh[run.name]:
                continue
            level = int(lv[1:])
            key_t = d.name.replace("zhs_", "zh_").replace("zht_", "zh_")
            s = sums.setdefault((model, key_t), {f"{v}_{x}": 0 for v in VARIANTS for x in ("n", "valid")})
            f = d / f"{lang}_items.json"
            if not f.exists():
                continue
            for idx, raw in enumerate(json.loads(f.read_text(encoding="utf-8"))["items"]):
                key = (run.name, d.name, idx)
                j, v, e = judge[key], val[key], extra[key]
                facts = vocab.item_facts(AssessmentItem(**raw), lang, level)
                flag = vocab.flag(facts) if facts.get("available") else "unavailable"
                acc = v["verdict"] == "accept"
                held_gate = acc and bool(v.get("needs_review"))          # review gate: reviewer accepts against a flag
                rules_ok = e["rules"] == "ok"
                solver_ok = e.get("solver_verdict") == "pass"
                if rules_ok and e.get("solver_verdict") is None:
                    missing_solver += 1
                keep = {"all": True,
                        "full": acc and not held_gate and rules_ok and solver_ok,
                        "no_gate": acc and rules_ok and solver_ok,
                        "no_reviewer": (flag not in CODE_BAD) and rules_ok and solver_ok,
                        "no_solver": acc and not held_gate and rules_ok}
                ok = valid(j, level)
                for name, k in keep.items():
                    s[f"{name}_n"] += k
                    s[f"{name}_valid"] += k and ok
    return sums, missing_solver


def main():
    sums, missing_solver = collect()
    models = [m for m, _ in evalsrc.RUNS]
    templates = sorted({t for _, t in sums})
    langs = sorted({t.split("_")[0] for t in templates})
    fields = list(next(iter(sums.values())).keys())
    A = {m: {f: np.array([sums[(m, t)][f] for t in templates], float) for f in fields} for m in models}
    A["pooled"] = {f: sum(A[m][f] for m in models) for f in fields}
    rng = np.random.default_rng(SEED)                 # same draw as tools/bootstrap_stats.py
    W = np.zeros((B, len(templates)))
    for lang in langs:
        idx = [i for i, t in enumerate(templates) if t.split("_")[0] == lang]
        draws = rng.choice(idx, size=(B, len(idx)), replace=True)
        for k in range(len(idx)):
            np.add.at(W, (np.arange(B), draws[:, k]), 1)

    def share(m, v, Wm=None):
        num, den = A[m][f"{v}_valid"], A[m][f"{v}_n"]
        if Wm is None:
            return 100 * num.sum() / den.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            return 100 * (Wm @ num) / (Wm @ den)

    def size(m, v):
        return 100 * A[m][f"{v}_n"].sum() / A[m]["all_n"].sum()

    def summ(est, d):
        d = d[~np.isnan(d)]
        p = 1.0 if np.all(d == 0) else min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d)))
        return {"est": est, "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": p}

    out = {"B": B, "seed": SEED, "templates": len(templates), "solver_missing_after_rules": missing_solver,
           "gain_full": {}, "leave_one_out": {}}
    for m in models + ["pooled"]:
        out["gain_full"][m] = summ(share(m, "full") - share(m, "all"), share(m, "full", W) - share(m, "all", W))
        out["gain_full"][m].update({"v0": share(m, "all"), "v4": share(m, "full"), "banked": size(m, "full")})
    for v in ("no_gate", "no_reviewer", "no_solver"):
        o = {}
        for m in models + ["pooled"]:
            o[m] = summ(share(m, v) - share(m, "full"), share(m, v, W) - share(m, "full", W))
            o[m].update({"valid": share(m, v), "banked": size(m, v)})
        out["leave_one_out"][v] = o
    dst = ROOT / f"exp/stats/validator_gain_round{evalsrc.ROUND}.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("solver missing after rules ok:", missing_solver)
    for m, g in out["gain_full"].items():
        print(f"S4-S0 {m:15s} {g['v0']:.1f} -> {g['v4']:.1f}  gain {g['est']:+.1f} [{g['ci'][0]:+.1f}, {g['ci'][1]:+.1f}] p={g['p']:.4f}  banked {g['banked']:.1f}%")
    for v, o in out["leave_one_out"].items():
        for m, g in o.items():
            print(f"{v:12s} {m:15s} valid {g['valid']:.1f} banked {g['banked']:.1f}%  vs full {g['est']:+.1f} [{g['ci'][0]:+.1f}, {g['ci'][1]:+.1f}] p={g['p']:.4f}")


if __name__ == "__main__":
    main()
