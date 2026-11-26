# damida - 2026-11-20 - new: trains the frozen level model of validator v3 on the final run v3 ONLY (v4 stays untouched as the held-out test)
"""
    ../.venv_lex/bin/python -W ignore -B tools/train_level_model.py            # writes validator/level_model_v3.json
Target: 1 when the key-blind judge's level equals the claimed level. Items: all 1,325 items of v3 (one Chinese script per model).
Threshold: the highest probability below which L3/L4 items are held while at least 80% of the v3 bank (items the v1 validator banks) is kept
and the valid share of that bank is highest (chosen on v3 only).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import repair_eval as E  # noqa: E402
from result_index import items_of  # noqa: E402
from validator import level_model as LM  # noqa: E402


def idx(p):
    return {(r["run"], r["template"], r["idx"]): r for r in E.jl(p)}


def main():
    pick = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
    judge = idx(ROOT / "exp/judge/judge_sonnet55_blind_v3/results.jsonl")
    r1 = idx(ROOT / "exp/check/solver_haiku_v3/results.jsonl"); rv = idx(ROOT / "exp/validate/reviewer_gemma3_12b_item_v3/results.jsonl")
    X, y, L, bank, valid = [], [], [], [], []
    for m in E.MODELS:
        run = f"{m}_schema_v3"; skip = {"zhs": "zht", "zht": "zhs"}.get(pick.get(run))
        for t in sorted(p.name for p in (ROOT / "exp/fmt" / run).iterdir() if re.fullmatch(r"[a-z]+_l\d_(reading|listening)", p.name)):
            lang, lv, sec = t.split("_"); lvl = int(lv[1:])
            if lang == skip:
                continue
            for i, raw in enumerate(items_of(ROOT / "exp/fmt" / run, t, lang)):
                k = (run, t, i); j = judge[k]
                x = LM.features(raw, lang, lvl)
                if x is None:
                    continue
                X.append(LM.design(x, lvl)); L.append(lvl); y.append(1 if j["actual_level"] == lvl else 0)
                bank.append(r1[k]["rules"] == "ok" and rv[k]["verdict"] == "accept" and not rv[k].get("needs_review") and r1[k].get("solver_verdict") == "pass")
                valid.append(not E.bad(j, lvl))
    X = np.array(X); y = np.array(y); L = np.array(L); bank = np.array(bank); valid = np.array(valid)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]; w = np.zeros(Z.shape[1])
    for _ in range(3000):                                    # same optimiser and settings as the exploratory run
        p = 1 / (1 + np.exp(-Z @ w)); w -= 0.3 * (Z.T @ (p - y) / len(Z) + 1e-3 * w)
    p = 1 / (1 + np.exp(-Z @ w))
    best = None
    for t in np.arange(0.05, 0.95, 0.025):
        keep = bank & ~((L >= 3) & (p < t))
        if keep.sum() < 0.8 * bank.sum():
            continue
        v = valid[keep].mean()
        if best is None or v > best[1]:
            best = (float(round(t, 3)), float(v))
    out = {"trained_on": "v3 (1,325 items, key-blind judge Sonnet 5.5)", "n": int(len(y)), "agree_rate": float(y.mean()), "tau": best[0],
           "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "note": "hold L3/L4 items with P(agree) < tau"}
    LM.MODEL_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"trained on {len(y)} items; agreement rate {y.mean():.3f}; tau {best[0]} (v3 bank valid after the hold {100 * best[1]:.1f}%)")


if __name__ == "__main__":
    main()
