# damida - 2026-11-23 - edit: --rules 2 adds the language rules of 2026-11-23 (wrong_script_single, blank_after_particle, option_next_to_blank, foreign_option)
# damida - 2026-11-21 - new: effect of the language rules (validator/item_checks.py check 12) on the v4 banks, measured by the language judge and the key-blind judge
"""
    ../.venv_lex/bin/python -W ignore -B tools/language_eval.py              # rules of 2026-11-21 -> exp/check/language_eval_v4.md and .json
    ../.venv_lex/bin/python -W ignore -B tools/language_eval.py --rules 2    # + rules of 2026-11-23 -> exp/check/language_eval_v4_rules2.md and .json

For every bank variant of validator_compare (v1, v2, v2+blind) before and after holding the items the language rules hold:
  bank size, share valid by the key-blind judge (as validator_compare.py), share language_ok by the language judge (tools/judge_language.py).
The language rules were written after the human raters' comments on the v4 bank, so this is a post-hoc measurement on the same data, not a held-out test.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402
from validator.item_checks import check_item, strip_option_labels  # noqa: E402


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def idx(p):
    return {(r["run"], r["template"], r["idx"]): r for r in jl(p)}


def bad(j):
    return j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != j.get("level")


def wilson(k, n):
    if not n:
        return 0.0, 0.0
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = p + z * z / 2 / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return 100 * (c - h) / d, 100 * (c + h) / d


RULES = {1: ("foreign_script", "foreign_word", "unbalanced_brackets"),
         2: ("foreign_script", "foreign_word", "unbalanced_brackets", "wrong_script_single", "blank_after_particle", "option_next_to_blank", "foreign_option")}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", type=int, choices=(1, 2), default=1)
    a = ap.parse_args()
    codes, suffix = RULES[a.rules], ("" if a.rules == 1 else "_rules2")
    bank = {k: {tuple(x) for x in v} for k, v in json.loads((ROOT / "exp/check/bank_v4_variants.json").read_text()).items()}
    J = idx(ROOT / "exp/judge/judge_sonnet55_blind_v4/results.jsonl")
    L = idx(ROOT / "exp/judge/language_sonnet55_v4/results.jsonl")
    held = {}
    for k in set().union(bank["v1"], bank["v2"], bank["v2+blind"]):
        run, template, i = k
        lang = template.split("_")[0]
        it = items_of(ROOT / "exp/fmt" / run, template, lang)[i]
        if a.rules == 2:
            it = json.loads(json.dumps(it))
            strip_option_labels(it)
        held[k] = [x.code for x in check_item(it, lang, int(template.split("_")[1][1]), template.split("_")[2], v2=True, lang_rules=True) if x.code in codes]
    out, lines = {}, ["| Bank | Rules | Bank | Valid (key-blind judge) | Language OK (language judge) |", "|---|---|---|---|---|"]
    for name in ("v1", "v2", "v2+blind"):
        for lab, S in (("without", bank[name]), ("with", {k for k in bank[name] if not held[k]})):
            n = len(S)
            v = sum(1 for k in S if k in J and not bad(J[k]))
            ok = sum(1 for k in S if L.get(k, {}).get("language_ok"))
            vl, vh = wilson(v, n)
            ll, lh = wilson(ok, n)
            out[f"{name}/{lab}"] = {"bank": n, "valid": v, "language_ok": ok}
            lines.append(f"| {name} | {lab} | {n} | {100 * v / n:.1f}% ({vl:.1f}-{vh:.1f}) | {100 * ok / n:.1f}% ({ll:.1f}-{lh:.1f}) |")
    flagged = [k for k in bank["v2+blind"] if held[k]]
    rest = [k for k in bank["v2+blind"] if not held[k]]
    lines.append(f"\nv2+blind bank: the rules hold {len(flagged)} items; the language judge calls {sum(1 for k in flagged if not L[k].get('language_ok'))} of them not OK.")
    miss = [k for k in rest if not L.get(k, {}).get("language_ok")]
    lines.append(f"Language-judge faults the rules do not hold: {len(miss)} of {len(rest)} remaining v2+blind items ({Counter(m.get('type') for k in miss for m in L[k].get('major', []))}).")
    per = Counter(c for k in bank["v2+blind"] for c in set(held[k]))
    per_bad = Counter(c for k in bank["v2+blind"] for c in set(held[k]) if not L.get(k, {}).get("language_ok"))
    lines.append("Per rule on v2+blind (held / of them not OK by the language judge): " + ", ".join(f"{c} {per[c]}/{per_bad[c]}" for c in codes))
    (ROOT / f"exp/check/language_eval_v4{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / f"exp/check/language_eval_v4{suffix}.json").write_text(json.dumps({"results": out, "held": {"|".join(map(str, k)): v for k, v in held.items() if v}}, ensure_ascii=False, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
