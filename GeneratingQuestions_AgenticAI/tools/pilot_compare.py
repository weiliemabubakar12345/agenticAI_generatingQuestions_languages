# damida - 2026-11-24 - edit: third arm, Korean items after fill_shared_blanks() (run p1r)
# damida - 2026-11-23 - new: Qwen3.8-27B pilot vs Qwen2.5-7B (run v4) on the same templates (ko, ja, zht; L1-L4; both sections)
"""
    ../.venv_lex/bin/python -W ignore -B tools/pilot_compare.py        # -> exp/check/pilot_qwen38.md and .json (step 6 of tools/run_qwen38_pilot.sh)

For each generator the items go through the same validator as the paper's revised bank (v2+blind: rules v2, reviewer gemma3:12b prompt item2,
solver claude-haiku-5-5, blind level guess for L3/L4) and then the language gate (language rules with option labels stripped, strict
language judge claude-sonnet-5-5). Valid = the key-blind Sonnet judge as in v4 (grounded, one answer, not toxic, judged level = claimed level).
Reported per language and level: items written (of 10 asked), valid among all written, bank sizes, valid share of the bank, and the yield
(valid final-bank items per 10 written; v4 sometimes wrote more than the 10 items asked), the number that matters when a bank of a given size is needed.
Caveats: 10-12 items per template, so compare per language, not per template; the Qwen3.8 reviewer ran on gemma3:12b in the Mac's Ollama for 85
items and on gemma-3-12b-it through OpenRouter/DeepInfra for the rest and for the blind level (20/20 same verdicts on a check sample;
v4 ran gemma3:12b on the server); the judge is Claude, as is the solver.
"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402
from validator.item_checks import check_item, strip_option_labels  # noqa: E402

LANG_RULES = ("foreign_script", "foreign_word", "unbalanced_brackets", "wrong_script_single", "blank_after_particle", "option_next_to_blank", "foreign_option")
TEMPLATES = [f"{l}_l{v}_{s}" for l in ("ko", "ja", "zht") for v in (1, 2, 3, 4) for s in ("listening", "reading")]
ARMS = {
    "Qwen2.5-7B (v4)": dict(run="qwen2.5_7b_schema_v4", rules="exp/check/rules_v4_v2", solver="exp/check/solver_haiku_v4",
                            rev="exp/validate/reviewer_gemma3_12b_item2_v4", blind="exp/validate/level_blind_gemma3_12b_v4",
                            judge="exp/judge/judge_sonnet55_blind_v4"),
    "Qwen3.8-27B (pilot)": dict(run="qwen3.8_27b_schema_p1", rules="exp/check/solver_haiku_p1", solver="exp/check/solver_haiku_p1",
                                rev="exp/validate/reviewer_gemma3_12b_item2_p1", blind="exp/validate/level_blind_gemma3_12b_p1",
                                judge="exp/judge/judge_sonnet55_blind_p1"),
    # 2026-11-24: Korean only, the same Qwen3.8 items after fill_shared_blanks() (tools/pilot_ko_fill.py); unchanged items keep their p1 results
    "Qwen3.8-27B + shared-blank fill (KO)": dict(run="qwen3.8_27b_schema_p1r", rules="exp/check/solver_haiku_p1r", solver="exp/check/solver_haiku_p1r",
                                                 rev="exp/validate/reviewer_gemma3_12b_item2_p1r", blind="exp/validate/level_blind_gemma3_12b_p1r",
                                                 judge="exp/judge/judge_sonnet55_blind_p1r"),
    # 2026-11-24: Korean L1 only, regenerated with the revised templates of loc/prompts_v5 (GENQ_PROMPTS_OVERRIDE; proposal, not the paper's)
    "Qwen3.8-27B + revised KO L1 templates": dict(run="qwen3.8_27b_schema_p1t", rules="exp/check/solver_haiku_p1t", solver="exp/check/solver_haiku_p1t",
                                                  rev="exp/validate/reviewer_gemma3_12b_item2_p1t", blind="exp/validate/level_blind_gemma3_12b_p1t",
                                                  judge="exp/judge/judge_sonnet55_blind_p1t"),
    # 2026-11-24: JA L1 reading, KO L2 listening and reading, regenerated with the revised templates of loc/prompts_v5 (second pass)
    "Qwen3.8-27B + revised JA L1 / KO L2 templates": dict(run="qwen3.8_27b_schema_p1v", rules="exp/check/solver_haiku_p1v", solver="exp/check/solver_haiku_p1v",
                                                          rev="exp/validate/reviewer_gemma3_12b_item2_p1v", blind="exp/validate/level_blind_gemma3_12b_p1v",
                                                          judge="exp/judge/judge_sonnet55_blind_p1v"),
}
LJ_CACHE = [ROOT / "exp/judge/language_sonnet55_v4_stripped/results.jsonl", ROOT / "exp/judge/language_sonnet55_p1/results.jsonl",
            ROOT / "exp/judge/language_sonnet55_p1r/results.jsonl", ROOT / "exp/judge/language_sonnet55_p1t/results.jsonl",
            ROOT / "exp/judge/language_sonnet55_p1v/results.jsonl"]
LJ_OUT = {"qwen3.8_27b_schema_p1r": LJ_CACHE[2], "qwen3.8_27b_schema_p1t": LJ_CACHE[3], "qwen3.8_27b_schema_p1v": LJ_CACHE[4]}      # new language-judge calls go to the file of their run (default LJ_CACHE[1])
ASKED = 10


def idx(d):
    p = ROOT / d / "results.jsonl"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return {(r["run"], r["template"], r["idx"]): r for r in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip())}


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()] if Path(p).exists() else []


def bad(j, L):
    return j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != L


def language_judge(keys_items):
    """Strict language judge on label-stripped items; cached (the v4 cache already holds the Qwen2.5 bank items)."""
    from validator.language_judge import LanguageJudge
    cache = {}
    for p in LJ_CACHE:
        for r in jl(p):
            if r.get("parse_ok", True) and "language_ok" in r:
                cache[(r["run"], r["template"], r["idx"])] = r["language_ok"]
    todo = [(k, it) for k, it in keys_items if k not in cache]
    if todo:
        judge = LanguageJudge()
        files = {}
        with ThreadPoolExecutor(6) as ex:
            for (k, it), r in zip(todo, ex.map(lambda kv: judge.judge(kv[1], kv[0][1].split("_")[0]), todo)):
                out = LJ_OUT.get(k[0], LJ_CACHE[1])
                out.parent.mkdir(parents=True, exist_ok=True)
                f = files.get(out) or files.setdefault(out, open(out, "a", encoding="utf-8"))
                if r.get("error"):
                    print(f"language judge error on {k}: {r['error']}")
                    continue
                cache[k] = r["language_ok"]
                f.write(json.dumps({"run": k[0], "template": k[1], "idx": k[2], "language_ok": r["language_ok"], "major": r.get("major", []),
                                    "minor": r.get("minor", []), "parse_ok": True, "protocol": "language-only", "stripped": True}, ensure_ascii=False) + "\n")
                f.flush()
        for f in files.values():
            f.close()
        print(f"language judge: {len(todo)} new calls, ~${(judge.usage['prompt_tokens'] * 2 + judge.usage['completion_tokens'] * 10) / 1e6:.2f}")
    return cache


def main():
    rows = []
    for arm, c in ARMS.items():
        rules, solver, rev, blind, judge = (idx(c[x]) for x in ("rules", "solver", "rev", "blind", "judge"))
        for t in TEMPLATES:
            lang, lv, sec = t.split("_")
            L = int(lv[1:])
            items = items_of(ROOT / "exp/fmt" / c["run"], t, lang) if (ROOT / "exp/fmt" / c["run"] / t).exists() else []
            for i, it in enumerate(items):
                k = (c["run"], t, i)
                j = judge.get(k)
                if not j or not j.get("parse_ok", True) or j.get("actual_level") is None:
                    raise SystemExit(f"missing judge result for {k}")
                v = rev.get(k)
                b = blind.get(k)
                bank = ((rules.get(k) or {}).get("rules") == "ok" and v is not None and v["verdict"] == "accept" and not v.get("needs_review")
                        and (solver.get(k) or {}).get("solver_verdict") == "pass"
                        and (L < 3 or (b is not None and (b.get("blind_level") is None or b["blind_level"] >= L))))
                it2 = json.loads(json.dumps(it))
                strip_option_labels(it2)
                lr = [x.code for x in check_item(it2, lang, L, sec, v2=True, lang_rules=True) if x.code in LANG_RULES]
                rows.append(dict(arm=arm, k=k, item=it2, lang={"zht": "zh"}.get(lang, lang), L=L, t=t, bad=bad(j, L), bank=bank, lang_rule=bool(lr)))
    cand = [(r["k"], r["item"]) for r in rows if r["bank"] and not r["lang_rule"]]
    lj = language_judge(cand)
    for r in rows:
        r["final"] = r["bank"] and not r["lang_rule"] and lj.get(r["k"], False)
        r["lang_ok"] = lj.get(r["k"]) if r["bank"] else None

    def stats(sel, n_templates):
        asked = ASKED * n_templates
        n = len(sel)
        v = sum(not r["bad"] for r in sel)
        bk = [r for r in sel if r["bank"]]
        fn = [r for r in sel if r["final"]]
        return dict(asked=asked, written=n, valid_all=v, bank=len(bk), bank_valid=sum(not r["bad"] for r in bk),
                    bank_lang_ok=sum(bool(r["lang_ok"]) for r in bk), final=len(fn), final_valid=sum(not r["bad"] for r in fn))

    def pct(a, b):
        return f"{100 * a / b:.0f}%" if b else "-"

    out, lines = {}, []
    hdr = ("| Group | Generator | Written / asked | Valid of written | Bank (v2+blind) | Valid in bank | Language OK in bank | Final bank (+language gate) "
           "| Valid in final | **Valid final items per 10 written** |")
    for title, key in (("By language", lambda r: r["lang"]), ("By level", lambda r: f"L{r['L']}"), ("By language and level", lambda r: f"{r['lang']} L{r['L']}")):
        lines += [f"\n## {title}\n", hdr, "|" + "---|" * 10]
        groups = sorted({key(r) for r in rows})
        for g in groups + ["all"]:
            for arm in ARMS:
                sel = [r for r in rows if r["arm"] == arm and (g == "all" or key(r) == g)]
                nt = len({r["t"] for r in rows if (g == "all" or key(r) == g)})
                s = stats(sel, nt)
                out[f"{title}|{g}|{arm}"] = s
                lines.append(f"| {g} | {arm} | {s['written']} / {s['asked']} | {pct(s['valid_all'], s['written'])} | {s['bank']} | {pct(s['bank_valid'], s['bank'])} | "
                             f"{pct(s['bank_lang_ok'], s['bank'])} | {s['final']} | {pct(s['final_valid'], s['final'])} | {(10 * s['final_valid'] / s['written']) if s['written'] else 0:.1f} |")
            if title == "By language and level" and g == "all":
                break
    md = __doc__.strip() + "\n" + "\n".join(lines) + "\n"
    (ROOT / "exp/check/pilot_qwen38.md").write_text(md, encoding="utf-8")
    (ROOT / "exp/check/pilot_qwen38.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
