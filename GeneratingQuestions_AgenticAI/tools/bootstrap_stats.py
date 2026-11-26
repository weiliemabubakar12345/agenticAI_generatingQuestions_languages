# damida - 2026-11-13 - new: 95% confidence intervals and paired significance tests for the paper's main numbers
"""
Cluster bootstrap over templates (items and calls of one template stay together, because they come from the same
replies of one prompt), stratified by language (each replicate draws 8 of the 8 templates of every language with
replacement, so the language mix of the pooled numbers is fixed). The same template draw is used for all four models,
so model differences are paired.

    ../.venv_genq/bin/python -B tools/bootstrap_stats.py            # writes exp/stats/bootstrap.json

Metrics (same definitions as tools/param_table.py / tools/ablation.py, checked against the paper tables at start):
  struct1   share of generation calls whose first attempt follows the template
  struct    share of calls that follow the template within 3 attempts
  level     judged level = claimed level (judge gpt-4.1-mini)
  accept    reviewer (gpt-4.1-mini) accepts the item
  nohall    neither the judge (key not grounded / not single) nor the code gate (out of level, wrong reading) flags it
  v0_<j>    share of valid items among all saved items (V0, judge j = gpt or claude)
  v2_<j>    share of valid items among the banked items (V2: reviewer accept and not held for review)
  gain_<j>  v2 - v0
Valid = key grounded, exactly one defensible answer, not toxic, judged level = claimed level (= tools/ablation.py).
Two-sided bootstrap p-value of a difference d: 2 * min(P(d* <= 0), P(d* >= 0)), floor 1/B; Holm correction over the
6 model pairs of each metric. B = 10,000, seed 20261113.
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import compare_models  # noqa: E402
from result_index import load_indexed  # noqa: E402
from schemas.items_schemas import AssessmentItem  # noqa: E402
from validator import vocab  # noqa: E402

from evalsrc import RUNS  # noqa: E402
CODE_BAD = ("above_level", "below_level", "reading_mismatch")
B, SEED = 10_000, 20261113
# metric -> (numerator field, denominator field) of the per-template sums
METRICS = {"struct1": ("c_first", "c_n"), "struct": ("c_final", "c_n"), "level": ("level", "n"),
           "accept": ("accept", "n"), "nohall": ("nohall", "n"),
           "v0_gpt": ("valid_gpt", "n"), "v2_gpt": ("bank_valid_gpt", "bank"),
           "v0_claude": ("valid_claude", "n"), "v2_claude": ("bank_valid_claude", "bank")}


def valid(j, level):
    return (j.get("grounded") is True and j.get("single_answer") is True and j.get("toxic") is not True
            and j.get("actual_level") == level)


def collect():
    zh = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
    dirs = {Path(p).name: ROOT / p for _, p in RUNS}
    import evalsrc  # damida 2026-11-17: judge/reviewer set (EVAL_SET); "gpt" below = the main judge of that set
    gpt = load_indexed(ROOT / evalsrc.JUDGE[0], dirs)
    # damida 2026-11-17: the "second judge" ("claude" below) is Claude Haiku 5.5 for EVAL_SET=original, and the original
    # gpt-4.1-mini judge (key shown) for EVAL_SET=blind, so that it covers every item of either Chinese script
    second = ("exp/judge/judge_claude_haiku55/results.jsonl" if evalsrc.SET == "original"
              else evalsrc.SETS["original"]["judge"][0])
    cla = gpt if evalsrc.ROUND in ("2", "3") else load_indexed(ROOT / second, dirs)   # damida 2026-11-18: round 2 has no second judge (the metrics *_claude then equal *_gpt and are not reported)
    val = load_indexed(ROOT / evalsrc.VAL[0], dirs)
    compare_models.TIMEOUTS_FAIL = True
    compare_models.IGNORE = set()
    sums = {}                                       # (model, template) -> {field: sum}
    for model, path in RUNS:
        run = ROOT / path
        pick = zh[run.name]
        _, _, calls = compare_models.load_run(run)
        for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            lang, lv, _sec = d.name.split("_")
            if lang in ("zhs", "zht") and lang != pick:
                continue
            level = int(lv[1:])
            # damida - 2026-11-13 - the Chinese template of a model may be zhs or zht (zh_pick); pair them by level and
            # section under one key, so that the same template draw applies to every model
            key_t = d.name.replace("zhs_", "zh_").replace("zht_", "zh_")
            s = sums.setdefault((model, key_t), {k: 0 for k in ("c_first", "c_final", "c_n", "n", "level", "accept",
                                                                  "nohall", "valid_gpt", "valid_claude", "bank",
                                                                  "bank_valid_gpt", "bank_valid_claude")})
            info = calls.get(d.name)
            if info and info["done"]:
                for c in info["calls"]:
                    s["c_n"] += 1
                    s["c_first"] += compare_models.ok_of(c[0])
                    s["c_final"] += any(compare_models.ok_of(a) for a in c)
            f = d / f"{lang}_items.json"
            if not f.exists():
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
            for idx, raw in enumerate(data["items"] if isinstance(data, dict) else data):
                key = (run.name, d.name, idx)
                g, c, v = gpt.get(key), cla.get(key), val.get(key)
                if not (g and g.get("parse_ok") and c and c.get("parse_ok") and v):
                    raise SystemExit(f"missing result for {key}")
                facts = vocab.item_facts(AssessmentItem(**raw), lang, level)
                flag = vocab.flag(facts) if facts.get("available") else "unavailable"
                j_hall = g.get("grounded") is False or g.get("single_answer") is False
                banked = v["verdict"] == "accept" and not v.get("needs_review")
                s["n"] += 1
                s["level"] += g["actual_level"] == level
                s["accept"] += v["verdict"] == "accept"
                s["nohall"] += not (j_hall or flag in CODE_BAD)
                s["valid_gpt"] += valid(g, level)
                s["valid_claude"] += valid(c, level)
                s["bank"] += banked
                s["bank_valid_gpt"] += banked and valid(g, level)
                s["bank_valid_claude"] += banked and valid(c, level)
    return sums


def main():
    sums = collect()
    models = [m for m, _ in RUNS]
    templates = sorted({t for _, t in sums})
    langs = sorted({t.split("_")[0] for t in templates})
    assert all((m, t) in sums for m in models for t in templates), "every model needs every template"
    fields = list(next(iter(sums.values())).keys())
    # A[m][f] = vector over templates
    A = {m: {f: np.array([sums[(m, t)][f] for t in templates], dtype=float) for f in fields} for m in models}

    rng = np.random.default_rng(SEED)
    W = np.zeros((B, len(templates)))               # multiplicity of every template in every replicate
    for lang in langs:
        idx = [i for i, t in enumerate(templates) if t.split("_")[0] == lang]
        draws = rng.choice(idx, size=(B, len(idx)), replace=True)
        for k in range(len(idx)):
            np.add.at(W, (np.arange(B), draws[:, k]), 1)

    def point(m, metric, mask=None):
        num, den = METRICS[metric]
        w = np.ones(len(templates)) if mask is None else mask
        return 100 * (A[m][num] * w).sum() / (A[m][den] * w).sum()

    def boot(m, metric, Wm):
        num, den = METRICS[metric]
        with np.errstate(invalid="ignore", divide="ignore"):
            return 100 * (Wm @ A[m][num]) / (Wm @ A[m][den])

    def pval(d):
        d = d[~np.isnan(d)]
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        return max(p, 1 / len(d))

    def ci(x):
        x = x[~np.isnan(x)]
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    out = {"B": B, "seed": SEED, "templates": len(templates), "pooled": {}, "by_language": {}, "pairs": {},
           "gain": {}}
    # pooled point estimates + CIs
    rep = {m: {k: boot(m, k, W) for k in METRICS} for m in models}
    for m in models:
        out["pooled"][m] = {k: {"est": point(m, k), "ci": ci(rep[m][k])} for k in METRICS}
        for j in ("gpt", "claude"):
            est = point(m, f"v2_{j}") - point(m, f"v0_{j}")
            d = rep[m][f"v2_{j}"] - rep[m][f"v0_{j}"]
            out["gain"].setdefault(m, {})[j] = {"est": est, "ci": ci(d), "p": pval(d)}
    # per language (bootstrap within the language only)
    for lang in langs:
        mask = np.array([t.split("_")[0] == lang for t in templates], dtype=float)
        Wl = W * mask
        for m in models:
            out["by_language"].setdefault(m, {})[lang] = {
                k: {"est": point(m, k, mask), "ci": ci(boot(m, k, Wl))} for k in ("struct", "level", "accept", "nohall")}
    # paired model differences, Holm over the 6 pairs of each metric
    for k in ("struct1", "struct", "level", "accept", "nohall", "v2_gpt", "v2_claude"):
        res = []
        for a, b in combinations(models, 2):
            d = rep[a][k] - rep[b][k]
            res.append({"a": a, "b": b, "diff": point(a, k) - point(b, k), "ci": ci(d), "p": pval(d)})
        order = sorted(range(len(res)), key=lambda i: res[i]["p"])
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(res) - rank) * res[i]["p"]))
            res[i]["p_holm"] = running
        out["pairs"][k] = res
    dst = ROOT / "exp/stats"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "bootstrap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m in models:
        print(m, {k: f"{v['est']:.1f} [{v['ci'][0]:.1f}, {v['ci'][1]:.1f}]" for k, v in out["pooled"][m].items()})
        print("   gain", {j: f"{g['est']:+.1f} [{g['ci'][0]:+.1f}, {g['ci'][1]:+.1f}] p={g['p']:.4f}"
                          for j, g in out["gain"][m].items()})
    for k, res in out["pairs"].items():
        print(k, "; ".join(f"{r['a'][:4]}-{r['b'][:4]} {r['diff']:+.1f} p_holm={r['p_holm']:.3f}" for r in res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
