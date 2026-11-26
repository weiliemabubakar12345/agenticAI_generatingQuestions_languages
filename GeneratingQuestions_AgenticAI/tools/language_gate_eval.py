# damida - 2026-11-23 - new: before/after table of the language gate (rules of 2026-11-23 + language judge) on the v2+blind bank of run v4
"""
    ../.venv_lex/bin/python -W ignore -B tools/language_gate_eval.py      # -> exp/check/language_gate_v4.md and .json

Variants of the v2+blind bank (354 items of the fresh run v4):
  base        the bank as it is (validator v2 + blind level guess)
  +rules      + the language rules (item_checks check 12 incl. the rules of 2026-11-23; option labels stripped first)
  +rules+LJ   + the strict language judge as a hold (validator/language_judge.py, protocol language-only, on label-stripped items)
  +rules+LJka the same with the key-aware judge prompt (for comparison; not used as the gate)
Columns: bank size (per language), share valid by the key-blind judge, share language_ok by the strict judge, and the 48 survey items:
how many of the 15 items with a language/text fault named by the raters (typos, foreign words, cut-off text, misplaced blank or bracket,
script) are still in the bank, and how many of the other 33 survey items the gate removes.
Caveats: post hoc on the same data the rules were written from; the language_ok column is circular for the +LJ rows (the gate is the judge);
the survey fault list is a summary of rater comments, not a full rating of every item.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402
from validator.item_checks import check_item, strip_option_labels  # noqa: E402

RULES = ("foreign_script", "foreign_word", "unbalanced_brackets", "wrong_script_single", "blank_after_particle", "option_next_to_blank", "foreign_option")
# survey items with a language or text fault in the raters' comments (summary of 2026-11-23); style-only comments are not counted
SURVEY_FAULTS = {"JA08", "JA11", "ZH01", "ZH05", "ZH07", "ZH08", "ZH11", "KO01", "KO03", "KO04", "KO05", "KO07", "KO09", "KO10", "KO11"}


def idx(p):
    return {(r["run"], r["template"], r["idx"]): r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if r.get("parse_ok")}


def bad(j):
    return j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != j.get("level")


def main():
    bank = [tuple(x) for x in json.loads((ROOT / "exp/check/bank_v4_variants.json").read_text())["v2+blind"]]
    J = idx(ROOT / "exp/judge/judge_sonnet55_blind_v4/results.jsonl")
    LJ = idx(ROOT / "exp/judge/language_sonnet55_v4_stripped/results.jsonl")
    KA = idx(ROOT / "exp/judge/language2_sonnet55_v4/results.jsonl")
    held, stripped = {}, 0
    for k in bank:
        run, template, i = k
        lang = template.split("_")[0]
        it = json.loads(json.dumps(items_of(ROOT / "exp/fmt" / run, template, lang)[i]))
        stripped += strip_option_labels(it) > 0
        held[k] = [x.code for x in check_item(it, lang, int(template.split("_")[1][1]), template.split("_")[2], v2=True, lang_rules=True) if x.code in RULES]
    survey = {sid: (v["run"], v["template"], v["idx"]) for sid, v in json.loads((ROOT.parent / "paper_draft/survey/PRIVATE_answer_key.json").read_text()).items()}
    variants = {
        "base": bank,
        "+rules": [k for k in bank if not held[k]],
        "+rules+LJ": [k for k in bank if not held[k] and LJ[k]["language_ok"]],
        "+rules+LJka": [k for k in bank if not held[k] and KA[k]["language_ok"]],
    }
    lines = ["| Variant | Bank | EN | JA | KO | ZH | Valid (key-blind judge) | Language OK (strict judge) | Survey faults left (of 15) | Other survey items removed (of 33) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for name, S in variants.items():
        s = set(S)
        n = len(S)
        per = Counter(k[1].split("_")[0][:2] for k in S)
        v = sum(1 for k in S if k in J and not bad(J[k]))
        ok = sum(1 for k in S if LJ[k]["language_ok"])
        left = sorted(sid for sid in SURVEY_FAULTS if survey[sid] in s)
        removed = sorted(sid for sid, k in survey.items() if sid not in SURVEY_FAULTS and k not in s)
        out[name] = {"bank": n, "per_lang": dict(per), "valid": v, "language_ok": ok, "survey_faults_left": left, "survey_other_removed": removed}
        lines.append(f"| {name} | {n} | {per['en']} | {per['ja']} | {per['ko']} | {per['zh']} | {100 * v / n:.1f}% | {100 * ok / n:.1f}% | "
                     f"{len(left)} ({', '.join(left)}) | {len(removed)} ({', '.join(removed)}) |")
    lines.append(f"\nOption labels stripped (formatting repair, not a hold) in {stripped} of {len(bank)} items.")
    lines.append("Rules hold per code: " + ", ".join(f"{c} {sum(c in v for v in held.values())}" for c in RULES))
    (ROOT / "exp/check/language_gate_v4.md").write_text(__doc__.strip() + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "exp/check/language_gate_v4.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
