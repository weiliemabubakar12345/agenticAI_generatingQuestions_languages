# damida - 2026-11-17 - new: the paper's main quality numbers under different judge / reviewer setups, side by side
"""
Recompute the numbers of overall.tex / by_language.tex (level match, reviewer accept, no-hallucination) with the same
code as tools/latex_tables.py (param_table.build, pooled), for several judge/reviewer setups, without touching the
paper's tables or exp/tables/ (zh_pick.json is READ, never rewritten).

    ../.venv_genq/bin/python tools/paper_numbers_by_judge.py --out exp/tables_judge_compare

Setups
  paper     judge gpt-4.1-mini (key visible), reviewer gpt-4.1-mini (legacy prompt)      = current paper tables
  judgeS    judge Claude Sonnet 5.5 key-blind (tools/judge_blind.py), reviewer as paper    = effect of the judge alone
  judgeS+G  judge Sonnet key-blind, reviewer gemma3:12b key-blind item prompt               = proposed setup
Writes <out>/overall.csv, <out>/by_language.csv and <out>/summary.md.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import param_table as P  # noqa: E402
from latex_tables import CONV, pooled, results, lang_f1  # noqa: E402
from paper_figures import RUNS  # noqa: E402

SETUPS = {
    "paper": {"val": ["exp/validate/reviewer_gpt41mini/results.jsonl",
                      "exp/validate/reviewer_gpt41mini_zhtconv/results.jsonl"],
              "judge": ["exp/judge/judge_gpt41mini/results.jsonl", "exp/judge/judge_gpt41mini_zhtconv/results.jsonl"]},
    "judgeS": {"val": ["exp/validate/reviewer_gpt41mini/results.jsonl",
                       "exp/validate/reviewer_gpt41mini_zhtconv/results.jsonl"],
               "judge": ["exp/judge/judge_sonnet55_blind/results.jsonl"]},
    "judgeS+G": {"val": ["exp/validate/reviewer_gemma3_12b_item/results.jsonl"],
                 "judge": ["exp/judge/judge_sonnet55_blind/results.jsonl"]},
}


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dirs = {Path(p).name: ROOT / p for _, p in RUNS}
    dirs.update({Path(p).name: ROOT / p for p in CONV.values()})
    pick_file = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
    overall, bylang = [], []
    for setup, paths in SETUPS.items():
        val, judge = results({"val": [p for p in paths["val"] if (ROOT / p).exists()], "judge": paths["judge"]}, dirs)
        for name, path in RUNS:
            acc, extra = P.build(ROOT / path, val, judge)
            zh = pick_file[Path(path).name]
            langs = ["en", "ja", "ko", zh]
            s = pooled(acc, [(l, v) for l in langs for v in P.LEVELS])
            overall.append({"setup": setup, "model": name, "items": int(s["items"]), "judged": int(s["j_n"]),
                            "level_match": pct(s["em"], s["j_n"]), "accept": pct(s["val_acc"], s["val_n"]),
                            "no_halluc": pct(s["j_n"] - s["hall_all"], s["j_n"]),
                            "toxic": pct(s["tox"], s["j_n"])})
            for l in langs:
                t = pooled(acc, [(l, v) for v in P.LEVELS])
                bylang.append({"setup": setup, "model": name, "lang": "zh" if l.startswith("zh") else l,
                               "judged": int(t["j_n"]), "level_match": pct(t["em"], t["j_n"]),
                               "macro_f1": round(lang_f1(extra, l), 2), "accept": pct(t["val_acc"], t["val_n"]),
                               "no_halluc": pct(t["j_n"] - t["hall_all"], t["j_n"])})
            print(f"{setup:9} {name:15} " + json.dumps({k: v for k, v in overall[-1].items() if k not in ('setup', 'model')}))
    for fname, rows in (("overall.csv", overall), ("by_language.csv", bylang)):
        with open(args.out / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    md = ["| Model | Setup | Level match (%) | Accept (%) | No halluc. (%) | Judged |", "|---|---|---|---|---|---|"]
    for name, _ in RUNS:
        for setup in SETUPS:
            r = next(x for x in overall if x["model"] == name and x["setup"] == setup)
            md.append(f"| {name} | {setup} | {r['level_match']} | {r['accept']} | {r['no_halluc']} | {r['judged']} |")
    (args.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"written {args.out}/overall.csv, by_language.csv, summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
