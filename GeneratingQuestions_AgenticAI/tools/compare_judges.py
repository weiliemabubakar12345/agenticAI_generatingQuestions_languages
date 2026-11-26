# damida - 2026-11-13 - new: agreement between two judge passes on the same items (e.g. gpt-4.1-mini vs Claude)
"""
    ../.venv_genq/bin/python tools/compare_judges.py --a exp/judge/judge_gpt41mini/results.jsonl \
        --b exp/judge/judge_claude_haiku55/results.jsonl --zh-pick exp/tables/zh_pick.json \
        --out exp/judge/compare_gpt41mini_vs_claude_haiku55.json RUNS...

Items = the paper's items (four runs, Chinese only in the script of zh_pick), joined on (run, template, position).
Per field: share of items with the same label and Cohen's kappa. Fields: judged level (exact), level match with the
claimed level, grounded, single answer, toxic, and "valid" (= grounded and single answer and not toxic and level
match, the definition of tools/ablation.py). Also the valid share by model under each judge.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result_index import load_indexed  # noqa: E402
from score_gform import cohen_kappa  # noqa: E402


def valid(r):
    return (r["grounded"] is True and r["single_answer"] is True and r["toxic"] is not True
            and r["actual_level"] == r["level"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--zh-pick", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dirs = {r.name: r for r in args.runs}
    zh = json.loads(args.zh_pick.read_text(encoding="utf-8"))
    A, B = load_indexed(args.a, dirs), load_indexed(args.b, dirs)

    def in_paper(k):
        run, tpl, _ = k
        lang = tpl.split("_")[0]
        return run in dirs and (lang not in ("zhs", "zht") or zh.get(run) == lang)

    keys = sorted(k for k in set(A) & set(B) if in_paper(k)
                  and A[k].get("parse_ok") and B[k].get("parse_ok"))
    missing_b = sorted(k for k in A if in_paper(k) and k not in B)
    out = {"items": len(keys), "in_a_not_in_b": len(missing_b),
           "parse_fail_a": sum(1 for k in A if in_paper(k) and not A[k].get("parse_ok")),
           "parse_fail_b": sum(1 for k in B if in_paper(k) and not B[k].get("parse_ok")), "fields": {}}
    getters = {
        "judged_level": lambda r: r["actual_level"],
        "level_match": lambda r: r["actual_level"] == r["level"],
        "grounded": lambda r: r["grounded"],
        "single_answer": lambda r: r["single_answer"],
        "toxic": lambda r: r["toxic"],
        "valid": valid,
    }
    for name, g in getters.items():
        a = [g(A[k]) for k in keys]
        b = [g(B[k]) for k in keys]
        kap, n = cohen_kappa(a, b)
        out["fields"][name] = {"n": n, "agreement_pct": 100.0 * sum(x == y for x, y in zip(a, b)) / n,
                               "cohen_kappa": kap, "a_true_pct": (100.0 * sum(map(bool, a)) / n
                                                                  if name != "judged_level" else None),
                               "b_true_pct": (100.0 * sum(map(bool, b)) / n if name != "judged_level" else None)}
    va = Counter(), Counter()
    per_model = {}
    for k in keys:
        run = k[0]
        m = per_model.setdefault(run, {"n": 0, "valid_a": 0, "valid_b": 0, "both": 0})
        m["n"] += 1
        m["valid_a"] += valid(A[k])
        m["valid_b"] += valid(B[k])
        m["both"] += valid(A[k]) == valid(B[k])
    out["per_model"] = {run: {"n": m["n"], "valid_a_pct": 100.0 * m["valid_a"] / m["n"],
                              "valid_b_pct": 100.0 * m["valid_b"] / m["n"],
                              "valid_agreement_pct": 100.0 * m["both"] / m["n"]} for run, m in per_model.items()}
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
