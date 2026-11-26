# damida - 2026-11-13 - new: scores the human evaluation (Google Form "Item quality review - All languages")
"""
Score the human evaluation and compare it with the LLM judge(s).

    ../.venv_genq/bin/python tools/score_gform.py RESPONSES.csv \
        --key ../paper_draft/gform/answer_key_combined.json \
        --judge2 exp/judge/judge_gemma3_12b/results.jsonl \
        --out exp/human_eval

RESPONSES.csv: Google Forms > Responses > Link to Sheets, then in the sheet File > Download > CSV.
The column headers are the question titles of the form (built by paper_draft/gform/build_combined_form.gs), e.g.
"English - Item 3 - Your answer". Every rater answers the 10 items of ONE path (en, ja, ko, zhs or zht); the path of a
row is the one whose "Item 1 - Your answer" column is filled.

Per item (majority = strictly more than half of the item's raters):
  key confirmed     majority chose the key (answer_key_combined.json "key" = the letter as shown in the form)
  single answer     majority answered "Exactly one" to "How many options are correct?"
  level match       the most frequent level (unique mode) equals the claimed level; a tie counts as no match
  human valid       key confirmed AND single answer AND level match (the LLM-judge "valid" without toxicity, which
                    the form asks once per rater, not per item)
  naturalness, distractors   mean of the 1-5 ratings
Agreement between raters (per path, needs >= 2 raters): Fleiss' kappa (chose the key yes/no, number of correct
options, level) and Krippendorff's alpha (level: ordinal; naturalness and distractors: interval).
Human vs LLM (majority label vs judge label per item): agreement % and Cohen's kappa for
  single answer (judge single_answer), level (judge actual_level), valid (judge grounded and single_answer and level).
The judge in answer_key_combined.json is gpt-4.1-mini; --judge2 adds a second judge results.jsonl (joined on run,
template and position, as everywhere else in the repo).

The sample holds only items the validator accepted, so "human valid" is the precision of the banked items, not the
recall of the validator. Nothing is written into the paper; the outputs go to --out.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PATHS = ["en", "ja", "ko", "zhs", "zht"]
LABEL = {"en": "English", "ja": "Japanese", "ko": "Korean",
         "zhs": "Chinese (Simplified) - 简体中文",
         "zht": "Chinese (Traditional) - 繁體中文"}
SHORT = {"en": "EN", "ja": "JA", "ko": "KO", "zhs": "ZH-S", "zht": "ZH-T"}
COUNT_CHOICES = ["Exactly one", "None", "More than one"]


# ----------------------------------------------------------------------------------------------- agreement statistics
def fleiss_kappa(ratings):
    """ratings: list (items) of lists (one category per rater); every item has the same number of raters >= 2.
    Returns None when undefined (fewer than 2 raters, or every rating in the same category)."""
    if not ratings:
        return None
    n = len(ratings[0])
    if n < 2 or any(len(r) != n for r in ratings):
        return None
    cats = sorted({c for r in ratings for c in r})
    N = len(ratings)
    counts = [[r.count(c) for c in cats] for r in ratings]
    p_j = [sum(row[j] for row in counts) / (N * n) for j in range(len(cats))]
    P_i = [(sum(x * x for x in row) - n) / (n * (n - 1)) for row in counts]
    P_bar = sum(P_i) / N
    P_e = sum(p * p for p in p_j)
    if P_e >= 1:
        return None
    return (P_bar - P_e) / (1 - P_e)


def krippendorff_alpha(units, metric="nominal"):
    """units: list of lists of values given to one unit (missing values simply left out).
    metric: nominal, ordinal (values must be orderable) or interval. Coincidence-matrix form (Krippendorff 2011).
    Returns None when undefined."""
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    values = sorted({v for u in units for v in u})
    if len(values) < 2:
        return None
    o = defaultdict(float)                       # coincidence matrix
    for u in units:
        m = len(u)
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[(a, b)] += 1.0 / (m - 1)
    n_c = {c: sum(o[(c, k)] for k in values) for c in values}
    n = sum(n_c.values())

    def delta2(c, k):
        if metric == "nominal":
            return 0.0 if c == k else 1.0
        if metric == "interval":
            return float(c - k) ** 2
        if metric == "ordinal":
            lo, hi = (c, k) if values.index(c) <= values.index(k) else (k, c)
            between = values[values.index(lo):values.index(hi) + 1]
            return (sum(n_c[g] for g in between) - (n_c[lo] + n_c[hi]) / 2.0) ** 2
        raise ValueError(metric)

    d_o = sum(o[(c, k)] * delta2(c, k) for c in values for k in values) / n
    d_e = sum(n_c[c] * n_c[k] * delta2(c, k) for c in values for k in values) / (n * (n - 1))
    if d_e == 0:
        return None
    return 1.0 - d_o / d_e


def cohen_kappa(a, b):
    """Two label lists of equal length; None values are dropped pairwise. None when undefined."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None, 0
    n = len(pairs)
    cats = sorted({x for p in pairs for x in p}, key=str)
    p_o = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    p_e = sum(ca[c] * cb[c] for c in cats) / (n * n)
    if p_e >= 1:
        return None, n
    return (p_o - p_e) / (1 - p_e), n


def agreement(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return (100.0 * sum(x == y for x, y in pairs) / len(pairs)) if pairs else None


# ----------------------------------------------------------------------------------------------------- reading input
def col(path, n, what):
    return f"{LABEL[path]} - Item {n} - {what}"


LEVEL_COL = "Which level does this item fit best?"
NAT_COL = "How natural and correct is the language of the item (text, question, options)?"
DIS_COL = "How plausible are the wrong options (distractors)?"


def find_col(headers, prefix):
    """Exact header, or the one header that starts with it (the level question title is long)."""
    if prefix in headers:
        return prefix
    hits = [h for h in headers if h.startswith(prefix)]
    if len(hits) != 1:
        raise KeyError(f"column {prefix!r}: {len(hits)} matches in the CSV header")
    return hits[0]


def parse_letter(v):
    m = re.match(r"\s*([A-D])\.\s", v or "")
    if not m:
        raise ValueError(f"cannot read the option letter from {v!r}")
    return m.group(1)


def parse_level(v):
    m = re.match(r"\s*L([1-4]):", v or "")
    if not m:
        raise ValueError(f"cannot read the level from {v!r}")
    return int(m.group(1))


def parse_scale(v):
    x = int(str(v).strip())
    if not 1 <= x <= 5:
        raise ValueError(f"scale value out of range: {v!r}")
    return x


def read_responses(csv_path, key):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("the CSV has no responses")
    headers = list(rows[0].keys())
    raters = []
    for r_no, row in enumerate(rows, start=2):            # row 1 = header
        filled = [p for p in PATHS if col(p, 1, "Your answer") in row and (row[col(p, 1, "Your answer")] or "").strip()]
        if len(filled) != 1:
            print(f"!! CSV row {r_no}: {len(filled)} paths filled ({filled}); row skipped", file=sys.stderr)
            continue
        p = filled[0]
        prof_col = find_col(headers, f"{LABEL[p]} - How would you describe your ")
        rater = {"row": r_no, "path": p, "profile": row[prof_col].strip(),
                 "certificate": row.get(find_col(headers, f"{LABEL[p]} - Certificate"), "").strip(),
                 "inappropriate": row.get("Was any item inappropriate or offensive?", "").strip(),
                 "comment": row.get("Comments (optional; please mention the item number)", "").strip(),
                 "items": {}}
        for it in key[p]:
            n = it["n"]
            rater["items"][n] = {
                "answer": parse_letter(row[col(p, n, "Your answer")]),
                "count": row[col(p, n, "How many options are correct?")].strip(),
                "level": parse_level(row[find_col(headers, col(p, n, LEVEL_COL))]),
                "natural": parse_scale(row[col(p, n, NAT_COL)]),
                "distract": parse_scale(row[col(p, n, DIS_COL)]),
            }
            if rater["items"][n]["count"] not in COUNT_CHOICES:
                raise ValueError(f"row {r_no} item {n}: unexpected answer {rater['items'][n]['count']!r}")
        raters.append(rater)
    return raters


def load_judge2(path):
    out = {}
    if not path:
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("parse_ok") and r.get("idx") is not None:
                out[(r["run"], r["template"], r["idx"])] = r
    return out


# --------------------------------------------------------------------------------------------------------- scoring
def unique_mode(values):
    c = Counter(values).most_common()
    if not c or (len(c) > 1 and c[0][1] == c[1][1]):
        return None
    return c[0][0]


def judge_valid(j, claimed):
    if not j or j.get("actual_level") is None:
        return None
    return bool(j["grounded"]) and bool(j["single_answer"]) and j["actual_level"] == claimed


def score(raters, key, judge2):
    per_item, summary = [], {}
    for p in PATHS:
        rs = [r for r in raters if r["path"] == p]
        s = {"raters": len(rs), "profiles": dict(Counter(r["profile"] for r in rs)),
             "inappropriate_yes": sum(r["inappropriate"].startswith("Yes") for r in rs)}
        if not rs:
            summary[p] = s
            continue
        rows = []
        for it in key[p]:
            n, k = it["n"], it["key"]
            ans = [r["items"][n] for r in rs]
            m = len(ans)
            chose = sum(a["answer"] == k for a in ans)
            one = sum(a["count"] == "Exactly one" for a in ans)
            lvl_mode = unique_mode([a["level"] for a in ans])
            src = it["source"]
            j1 = it.get("judge") or {}
            j2 = judge2.get((src["run"], src["template"], src["idx"]))
            row = {"path": p, "n": n, "item_id": it["item_id"], "run": src["run"], "template": src["template"],
                   "idx": src["idx"], "claimed_level": it["claimed_level"], "raters": m,
                   "chose_key": chose, "key_confirmed": chose * 2 > m,
                   "said_single": one, "single_answer": one * 2 > m,
                   "level_mode": lvl_mode, "level_match": lvl_mode == it["claimed_level"],
                   "level_within_one": lvl_mode is not None and abs(lvl_mode - it["claimed_level"]) <= 1,
                   "natural_mean": sum(a["natural"] for a in ans) / m,
                   "distract_mean": sum(a["distract"] for a in ans) / m,
                   "judge1_level": j1.get("actual_level"), "judge1_single": j1.get("single_answer"),
                   "judge1_valid": judge_valid(j1, it["claimed_level"]),
                   "judge2_level": j2.get("actual_level") if j2 else None,
                   "judge2_single": j2.get("single_answer") if j2 else None,
                   "judge2_valid": judge_valid(j2, it["claimed_level"]) if j2 else None}
            row["human_valid"] = row["key_confirmed"] and row["single_answer"] and row["level_match"]
            rows.append(row)
        per_item += rows
        N = len(rows)
        pct = lambda f: 100.0 * sum(bool(r[f]) for r in rows) / N  # noqa: E731
        s.update({
            "items": N,
            "key_confirmed_pct": pct("key_confirmed"),
            "rater_key_accuracy_pct": 100.0 * sum(r["chose_key"] for r in rows) / sum(r["raters"] for r in rows),
            "single_answer_pct": pct("single_answer"),
            "level_match_pct": pct("level_match"),
            "level_within_one_pct": pct("level_within_one"),
            "level_mode_ties": sum(r["level_mode"] is None for r in rows),
            "human_valid_pct": pct("human_valid"),
            "natural_mean": sum(r["natural_mean"] for r in rows) / N,
            "distract_mean": sum(r["distract_mean"] for r in rows) / N,
            "natural_ge4_pct": 100.0 * sum(r["natural_mean"] >= 4 for r in rows) / N,
            "distract_ge4_pct": 100.0 * sum(r["distract_mean"] >= 4 for r in rows) / N,
        })
        items_ratings = [[r["items"][it["n"]] for r in rs] for it in key[p]]
        keys = [it["key"] for it in key[p]]
        s["fleiss_key"] = fleiss_kappa([[a["answer"] == kk for a in ans] for ans, kk in zip(items_ratings, keys)])
        s["fleiss_count"] = fleiss_kappa([[a["count"] for a in ans] for ans in items_ratings])
        s["fleiss_level"] = fleiss_kappa([[a["level"] for a in ans] for ans in items_ratings])
        s["alpha_level_ordinal"] = krippendorff_alpha([[a["level"] for a in ans] for ans in items_ratings], "ordinal")
        s["alpha_natural_interval"] = krippendorff_alpha([[a["natural"] for a in ans] for ans in items_ratings],
                                                         "interval")
        s["alpha_distract_interval"] = krippendorff_alpha([[a["distract"] for a in ans] for ans in items_ratings],
                                                          "interval")
        summary[p] = s

    # human (majority) vs LLM judges, over all paths together and per path
    def vs(rows, j):
        out = {}
        for name, h, l in (("single_answer", "single_answer", f"{j}_single"),
                           ("level", "level_mode", f"{j}_level"),
                           ("valid", "human_valid", f"{j}_valid")):
            a = [r[h] for r in rows]
            b = [r[l] for r in rows]
            kap, n = cohen_kappa(a, b)
            out[name] = {"n": n, "agreement_pct": agreement(a, b), "cohen_kappa": kap}
        jv = [r for r in rows if r[f"{j}_valid"] is not None]
        out["judge_valid_pct"] = 100.0 * sum(r[f"{j}_valid"] for r in jv) / len(jv) if jv else None
        out["human_valid_pct_same_items"] = 100.0 * sum(r["human_valid"] for r in jv) / len(jv) if jv else None
        return out

    comparison = {"all": {"judge1_gpt-4.1-mini": vs(per_item, "judge1"), "judge2": vs(per_item, "judge2")}}
    for p in PATHS:
        rows = [r for r in per_item if r["path"] == p]
        if rows:
            comparison[p] = {"judge1_gpt-4.1-mini": vs(rows, "judge1"), "judge2": vs(rows, "judge2")}
    return per_item, summary, comparison


def fmt(x, d=1):
    return "--" if x is None else f"{x:.{d}f}"


def latex_table(summary):
    lines = [r"\begin{table}[htbp]", r"\caption{Human evaluation of banked items.}\label{tab:human}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
             r"Path & Raters & Items & Key confirmed (\%) & Single answer (\%) & Level match (\%) & Valid (\%) & "
             r"Naturalness & Distractors & Fleiss' $\kappa$ (key) \\", r"\midrule"]
    for p in PATHS:
        s = summary[p]
        if not s.get("raters"):
            lines.append(f"{SHORT[p]} & 0 & -- & -- & -- & -- & -- & -- & -- & -- \\\\")
            continue
        lines.append(f"{SHORT[p]} & {s['raters']} & {s['items']} & {fmt(s['key_confirmed_pct'])} & "
                     f"{fmt(s['single_answer_pct'])} & {fmt(s['level_match_pct'])} & {fmt(s['human_valid_pct'])} & "
                     f"{fmt(s['natural_mean'], 2)} & {fmt(s['distract_mean'], 2)} & {fmt(s['fleiss_key'], 2)} \\\\")
    lines += [r"\botrule", r"\end{tabular}}",
              r"\tabnote{Majority of raters per item. Valid = key confirmed, exactly one correct option and modal "
              r"level equal to the claimed level. Naturalness and distractors: mean of 1--5 ratings. All items "
              r"were accepted by the validator, so Valid is the precision of the banked items.}",
              r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--judge2", type=Path, default=None, help="second judge results.jsonl (e.g. gemma3:12b)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    key = json.loads(args.key.read_text(encoding="utf-8"))
    raters = read_responses(args.csv, key)
    per_item, summary, comparison = score(raters, key, load_judge2(args.judge2))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps({"per_path": summary, "human_vs_llm": comparison},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    with (args.out / "per_item.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_item[0].keys()))
        w.writeheader()
        w.writerows(per_item)
    (args.out / "table_human.tex").write_text(latex_table(summary), encoding="utf-8")
    print(f"{len(raters)} raters read; outputs in {args.out}")
    for p in PATHS:
        s = summary[p]
        if s.get("raters"):
            print(f"{SHORT[p]:5s} raters={s['raters']} key={fmt(s['key_confirmed_pct'])}% "
                  f"single={fmt(s['single_answer_pct'])}% level={fmt(s['level_match_pct'])}% "
                  f"valid={fmt(s['human_valid_pct'])}% nat={fmt(s['natural_mean'], 2)} "
                  f"kappa_key={fmt(s['fleiss_key'], 2)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
