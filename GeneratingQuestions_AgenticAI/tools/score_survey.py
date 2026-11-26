# damida - 2026-11-21 - new: scores the survey of native speakers / experts against the claimed level, the judge and the key
"""
    python3 tools/score_survey.py --key ../paper_draft/survey/PRIVATE_answer_key.json --responses responses.csv --out report.md

Input: the responses of the single Google Form exported as CSV (one row per rater; a rater answers only the language chosen on page 1, the other
columns stay empty). Columns are found by their titles "EN Item N - Your answer", "EN Item N - How many options are correct?",
"EN Item N - Which level ..." (EN, JA, KO, ZH). Item N = the N-th row of survey_<lang>.csv.
Declared before any rater answered (primary measures, pooled over languages, Wilson 95% intervals; per language only descriptive):
  1. level: rater level == claimed level; rater level == judge level; |rater level - claimed| <= 1; Cohen's kappa rater vs judge
  2. validity: rater valid = answer equals the key AND "exactly one" ; share of items rated valid; agreement with judge_valid and Cohen's kappa
  3. share of the held-out claim: rater level < claimed level (the direction the validator tries to prevent)
With one rater per language every rating is one observation; ratings of the same rater are not independent, so the intervals are optimistic.
With several raters per item, each (rater, item) pair is one row and the report also gives the number of raters per language.
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}) [{100 * lo:.1f}, {100 * hi:.1f}]" if n else "n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True, help="the responses CSV of the single Google Form (one row per rater)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    key = json.loads(a.key.read_text(encoding="utf-8"))
    obs = []
    raters = defaultdict(set)
    rows = list(csv.DictReader(open(a.responses, encoding="utf-8-sig")))
    for r_i, row in enumerate(rows):
        for col, val in row.items():
            m = re.match(r"([A-Z]{2}) Item (\d+) - Your answer", col or "")
            if not m or not (val or "").strip():
                continue
            code, n = m.group(1).lower(), int(m.group(2))
            iid = f"{code.upper()}{n:02d}"
            k = key[iid]
            pre = f"{code.upper()} Item {n} - "
            cnt = next((v for c2, v in row.items() if c2.startswith(pre + "How many")), "")
            lvl = next((v for c2, v in row.items() if c2.startswith(pre + "Which level")), "")
            lm = re.match(r"L(\d)", (lvl or "").strip())
            raters[code].add(r_i)
            obs.append({"lang": code, "rater": r_i, "id": iid, "claimed": k["claimed_level"], "judge": k["judge_level"],
                        "level": int(lm.group(1)) if lm else None,
                        "valid": val.strip()[:1].upper() == k["key_shown"] and (cnt or "").strip() == "Exactly one",
                        "judge_valid": bool(k["judge_valid"])})
    raters = {c: len(v) for c, v in raters.items()}
    lv = [o for o in obs if o["level"] is not None]
    out = [f"### Survey results ({len(obs)} ratings; raters per language: {dict(raters)})\n",
           "| Measure | Pooled |", "|---|---|",
           f"| rater level = claimed level | {fmt(sum(o['level'] == o['claimed'] for o in lv), len(lv))} |",
           f"| rater level = judge level | {fmt(sum(o['level'] == o['judge'] for o in lv), len(lv))} |",
           f"| within one level of the claim | {fmt(sum(abs(o['level'] - o['claimed']) <= 1 for o in lv), len(lv))} |",
           f"| rater level below claimed level | {fmt(sum(o['level'] < o['claimed'] for o in lv), len(lv))} |",
           f"| kappa rater level vs judge level | {kappa([o['level'] for o in lv], [o['judge'] for o in lv]):.2f} |",
           f"| rater says valid (answer = key, exactly one correct) | {fmt(sum(o['valid'] for o in obs), len(obs))} |",
           f"| rater valid = judge valid | {fmt(sum(o['valid'] == o['judge_valid'] for o in obs), len(obs))} |",
           f"| kappa rater valid vs judge valid | {kappa([o['valid'] for o in obs], [o['judge_valid'] for o in obs]):.2f} |", "",
           "Per language (descriptive; small n):\n", "| Language | Ratings | level = claimed | level = judge | rater valid |", "|---|---|---|---|---|"]
    for code in raters:
        s = [o for o in lv if o["lang"] == code]
        t = [o for o in obs if o["lang"] == code]
        out.append(f"| {code} | {len(t)} | {fmt(sum(o['level'] == o['claimed'] for o in s), len(s))} | "
                   f"{fmt(sum(o['level'] == o['judge'] for o in s), len(s))} | {fmt(sum(o['valid'] for o in t), len(t))} |")
    text = "\n".join(out) + "\n"
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
