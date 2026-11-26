# damida - 2026-11-24 - edit: language judge paced for OpenRouter's 20 requests/minute (new account) with retries on 429
# damida - 2026-11-24 - new: report of run v5 (Qwen3.8-27B, all 40 templates) next to Qwen2.5-7B of run v4 on the same templates
"""
    bash tools/via_openrouter_claude.sh ../.venv_lex/bin/python -W ignore -B tools/v5_report.py      # -> exp/check/v5_report.md and .json

Bank = rules v2 + reviewer gemma3:12b prompt item2 + solver v1 (+ blind level guess for L3/L4 in the "+blind" columns).
Final = bank + language gate (language rules with option labels stripped, strict language judge). Valid = key-blind Sonnet judge
(grounded, one answer, not toxic, judged level = claimed level). Yield = valid final items per 10 written.
v5 items were repaired before evaluation (tools/v5_repair.py: fill_shared_blanks, strip_option_labels); v4 items only get the label strip.
Caveats: v4 used the original templates and the server's gemma3:12b and Anthropic's Claude; v5 uses the revised templates where they exist
(loc/prompts_v5), gemma-3-12b-it and Claude through OpenRouter. Qwen2.5 wrote only Traditional Chinese in v4 (no zhs row for it).
The judge is Claude, as is the solver; levels are not yet confirmed by native speakers.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402
from validator.item_checks import check_item, strip_option_labels  # noqa: E402

LANG_RULES = ("foreign_script", "foreign_word", "unbalanced_brackets", "wrong_script_single", "blank_after_particle", "option_next_to_blank", "foreign_option")
TEMPLATES = [f"{l}_l{v}_{s}" for l in ("en", "ja", "ko", "zhs", "zht") for v in (1, 2, 3, 4) for s in ("listening", "reading")]
ARMS = {
    "Qwen2.5-7B (v4)": dict(run="qwen2.5_7b_schema_v4", rules="exp/check/rules_v4_v2", solver="exp/check/solver_haiku_v4",
                            rev="exp/validate/reviewer_gemma3_12b_item2_v4", blind="exp/validate/level_blind_gemma3_12b_v4",
                            judge="exp/judge/judge_sonnet55_blind_v4"),
    "Qwen3.8-27B (v5)": dict(run="qwen3.8_27b_schema_v5", rules="exp/check/solver_haiku_v5", solver="exp/check/solver_haiku_v5",
                             rev="exp/validate/reviewer_gemma3_12b_item2_v5", blind="exp/validate/level_blind_gemma3_12b_v5",
                             judge="exp/judge/judge_sonnet55_blind_v5"),
}
LJ_FILES = [ROOT / "exp/judge/language_sonnet55_v4_stripped/results.jsonl", ROOT / "exp/judge/language_sonnet55_p1/results.jsonl",
            ROOT / "exp/judge/language_sonnet55_v5/results.jsonl"]
LJ_OUT = ROOT / "exp/judge/language_sonnet55_v5/results.jsonl"


def jl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def idx(d):
    return {(r["run"], r["template"], r["idx"]): r for r in jl(ROOT / d / "results.jsonl")}


def language_judge(cands):
    from validator.language_judge import LanguageJudge
    cache = {}
    for f in LJ_FILES:
        for r in jl(f):
            if "language_ok" in r:
                cache[(r["run"], r["template"], r["idx"])] = r["language_ok"]
    todo = [(k, it) for k, it in cands if k not in cache]
    if todo:
        import os
        import time
        judge = LanguageJudge()
        LJ_OUT.parent.mkdir(parents=True, exist_ok=True)
        # OpenRouter limits a new account to 20 requests per minute for Sonnet 5.5: one call at a time, >= 3.4 s apart, retry on 429
        gap = float(os.environ.get("LJ_MIN_GAP", "3.4"))

        def call(kv):
            for attempt in range(6):
                t0 = time.time()
                r = judge.judge(kv[1], kv[0][1].split("_")[0])
                time.sleep(max(0.0, gap - (time.time() - t0)))
                if not (r.get("error") and "429" in str(r.get("error"))):
                    return r
                time.sleep(20 * (attempt + 1))
            return r

        with ThreadPoolExecutor(int(os.environ.get("LJ_WORKERS", "1"))) as ex, open(LJ_OUT, "a", encoding="utf-8") as f:
            for (k, it), r in zip(todo, ex.map(call, todo)):
                if r.get("error"):
                    print(f"language judge error on {k}: {r['error']}")
                    continue
                cache[k] = r["language_ok"]
                f.write(json.dumps({"run": k[0], "template": k[1], "idx": k[2], **r, "model": judge.model, "stripped": True}, ensure_ascii=False) + "\n")
                f.flush()
        print(f"language judge: {len(todo)} new calls")
    return cache


def main():
    rows = []
    for arm, c in ARMS.items():
        rules, solver, rev, blind, judge = (idx(c[x]) for x in ("rules", "solver", "rev", "blind", "judge"))
        for t in TEMPLATES:
            lang, lv, sec = t.split("_")
            L = int(lv[1:])
            d = ROOT / "exp/fmt" / c["run"]
            items = items_of(d, t, lang) if (d / t).exists() else []
            for i, it in enumerate(items):
                k = (c["run"], t, i)
                j = judge.get(k)
                if not j or j.get("actual_level") is None:
                    raise SystemExit(f"missing judge result for {k}")
                v = rev.get(k)
                bank = ((rules.get(k) or {}).get("rules") == "ok" and v is not None and v["verdict"] == "accept" and not v.get("needs_review")
                        and (solver.get(k) or {}).get("solver_verdict") == "pass")
                b = blind.get(k)
                blind_ok = L < 3 or (b is not None and (b.get("blind_level") is None or b["blind_level"] >= L))
                it2 = json.loads(json.dumps(it))
                strip_option_labels(it2)
                lr = [x.code for x in check_item(it2, lang, L, sec, v2=True, lang_rules=True) if x.code in LANG_RULES]
                bad = j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != L
                rows.append(dict(arm=arm, k=k, item=it2, lang=lang, L=L, t=t, bad=bad, bank=bank, blind_ok=blind_ok, lang_rule=bool(lr)))
    lj = language_judge([(r["k"], r["item"]) for r in rows if r["bank"] and not r["lang_rule"]])
    for r in rows:
        r["final"] = r["bank"] and not r["lang_rule"] and lj.get(r["k"], False)

    def stats(sel):
        n = len(sel)
        f = [r for r in sel if r["final"]]
        fb = [r for r in f if r["blind_ok"]]
        return dict(written=n, valid=sum(not r["bad"] for r in sel), bank=sum(r["bank"] for r in sel), final=len(f),
                    final_valid=sum(not r["bad"] for r in f), final_blind=len(fb), final_blind_valid=sum(not r["bad"] for r in fb))

    def pct(a, b):
        return f"{100 * a / b:.0f}%" if b else "-"

    hdr = ("| Group | Generator | Written | Valid of written | Final bank | Valid in final | **Valid final per 10 written** | "
           "Final bank +blind | Valid +blind | Per 10 +blind |")
    out, lines = {}, []
    for title, key in (("By language", lambda r: r["lang"]), ("By level", lambda r: f"L{r['L']}"),
                       ("By language and level", lambda r: f"{r['lang']} L{r['L']}")):
        lines += [f"\n## {title}\n", hdr, "|" + "---|" * 10]
        for g in sorted({key(r) for r in rows}) + ["all"]:
            for arm in ARMS:
                sel = [r for r in rows if r["arm"] == arm and (g == "all" or key(r) == g)]
                if not sel:
                    continue
                s = stats(sel)
                out[f"{title}|{g}|{arm}"] = s
                n = s["written"]
                lines.append(f"| {g} | {arm} | {n} | {pct(s['valid'], n)} | {s['final']} | {pct(s['final_valid'], s['final'])} | "
                             f"{10 * s['final_valid'] / n:.1f} | {s['final_blind']} | {pct(s['final_blind_valid'], s['final_blind'])} | "
                             f"{10 * s['final_blind_valid'] / n:.1f} |")
    md = __doc__.strip() + "\n" + "\n".join(lines) + "\n"
    (ROOT / "exp/check/v5_report.md").write_text(md, encoding="utf-8")
    (ROOT / "exp/check/v5_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    # the final bank of v5 (without the blind gate), for the survey sample
    (ROOT / "exp/check/v5_rows.json").write_text(json.dumps([{k: (list(v) if k == "k" else v) for k, v in r.items() if k != "item"} for r in rows]),
                                                 encoding="utf-8")   # per-item rows, for the bootstrap of tools/v5_bootstrap.py
    bank = [list(r["k"]) for r in rows if r["arm"].startswith("Qwen3.8") and r["final"]]
    (ROOT / "exp/check/bank_v5_final.json").write_text(json.dumps(bank), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
