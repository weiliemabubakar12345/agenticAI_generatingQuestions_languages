# damida - 2026-11-30 - edit: V6_TAG=v6r2 reports the replication run (all six generators incl. Qwen3.8 rerun, no pilot); outputs exp/check/<tag>_*
# damida - 2026-11-27 - new: report of run v6 (paper Round 5: five further open-weight generators) next to Qwen3.8-27B (run v5, Round 4)
# damida - 2026-11-27 - edit: screening-pilot items left out of every estimate of a Round 5 model (rule in paper_r5/PLAN_round5.md)
"""
    bash tools/via_openrouter_claude.sh ../.venv_lex/bin/python -W ignore -B tools/v6_report.py      # -> exp/check/v6_report.md, .json, v6_rows.json

Same definitions as tools/v5_report.py:
Bank = rules v2 + reviewer gemma-3-12b prompt item2 + solver v1 (+ blind level guess for L3/L4 in the "+blind" columns).
Final = bank + language gate (language rules with option labels stripped, strict language judge). Valid = key-blind Sonnet judge
(grounded, one answer, not toxic, judged level = claimed level). Yield = valid final items per 10 written.
All runs: 40 templates, 20 items requested per template, revised templates (loc/prompts_v5), repairs of tools/v5_repair.py.
Format = template-valid replies / requests (tools/run_format_subset.sh format_log.jsonl; a request that fails 3 times writes no item).
Caveats: judge and solver are Claude (through OpenRouter); levels not confirmed by native speakers for Round 5; one run per model.
Screening pilot: the 80 pilot items of each Round 5 model (exp/judge/pilot_keys_v6_<slug>.jsonl) are left out of every estimate,
so the screening cannot inflate them (Qwen3.8 had no pilot: all items). "Items written" in the generation table counts all items.
--partial: report the models whose judge is complete and skip the others (for interim looks; the paper uses the full report).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import v5_report  # noqa: E402
from result_index import items_of  # noqa: E402
from validator.item_checks import check_item, strip_option_labels  # noqa: E402

LANG_RULES, TEMPLATES, idx = v5_report.LANG_RULES, v5_report.TEMPLATES, v5_report.idx


import os
TAG = os.environ.get("V6_TAG", "v6")


def arm6(slug, tag=TAG):
    return dict(run=f"{slug}_schema_{tag}", rules=f"exp/check/solver_haiku_{tag}_{slug}", solver=f"exp/check/solver_haiku_{tag}_{slug}",
                rev=f"exp/validate/reviewer_gemma3_12b_item2_{tag}_{slug}", blind=f"exp/validate/level_blind_gemma3_12b_{tag}_{slug}",
                judge=f"exp/judge/judge_sonnet55_blind_{tag}_{slug}")


ARMS = {
    "Qwen3.8-27B": v5_report.ARMS["Qwen3.8-27B (v5)"] if TAG == "v6" else arm6("qwen3.8_27b"),
    "Gemma 4 31B": arm6("gemma4_31b"),
    "Muse Glimmer 30B": arm6("muse_glimmer_30b"),
    "Granite 4.2 8B": arm6("granite4.2_8b"),
    "DeepSeek V4.1 Flash": arm6("deepseek_v4.1_flash"),
    "Motif-3": arm6("motif3"),
}
v5_report.LJ_FILES.append(ROOT / f"exp/judge/language_sonnet55_{TAG}/results.jsonl")
v5_report.LJ_OUT = ROOT / f"exp/judge/language_sonnet55_{TAG}/results.jsonl"


def format_stats(run):
    req = ok = sec = 0
    cost = 0.0
    for f in (ROOT / "exp/fmt" / run).glob("*/format_log.jsonl"):
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                req += 1
                ok += bool(r.get("ok"))
                sec += r.get("seconds") or 0
                cost += ((r.get("usage") or {}).get("cost") or 0)
    return dict(requests=req, valid_replies=ok, seconds=round(sec), cost_usd=round(cost, 3))


def main(partial=False):
    rows, arms, n_all, n_pilot = [], {}, {}, {}
    for arm, c in ARMS.items():
        slug = c["run"].removesuffix("_schema_v6") if c["run"].endswith("_schema_v6") else None
        pf = ROOT / f"exp/judge/pilot_keys_v6_{slug}.jsonl" if slug and TAG == "v6" else None   # run 2 has no pilot
        pilot = ({(r["run"], r["template"], r["idx"]) for r in map(json.loads, filter(str.strip, pf.read_text().splitlines()))}
                 if pf and pf.exists() else set())
        rules, solver, rev, blind, judge = (idx(c[x]) for x in ("rules", "solver", "rev", "blind", "judge"))
        arm_rows, missing = [], 0
        for t in TEMPLATES:
            lang, lv, sec = t.split("_")
            L = int(lv[1:])
            d = ROOT / "exp/fmt" / c["run"]
            items = items_of(d, t, lang) if (d / t).exists() else []
            for i, it in enumerate(items):
                k = (c["run"], t, i)
                j = judge.get(k)
                v = rev.get(k)
                if not j or j.get("actual_level") is None or v is None or k not in solver:
                    missing += 1
                    continue
                bank = ((rules.get(k) or {}).get("rules") == "ok" and v["verdict"] == "accept" and not v.get("needs_review")
                        and (solver.get(k) or {}).get("solver_verdict") == "pass")
                b = blind.get(k)
                blind_ok = L < 3 or (b is not None and (b.get("blind_level") is None or b["blind_level"] >= L))
                it2 = json.loads(json.dumps(it))
                strip_option_labels(it2)
                lr = [x.code for x in check_item(it2, lang, L, sec, v2=True, lang_rules=True) if x.code in LANG_RULES]
                bad = j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != L
                arm_rows.append(dict(arm=arm, k=k, item=it2, lang=lang, L=L, t=t, sec=sec, bad=bad, bank=bank, blind_ok=blind_ok,
                                     lang_rule=bool(lr), judge_problems=j.get("problems") or [], actual_level=j.get("actual_level"),
                                     grounded=j.get("grounded"), single=j.get("single_answer")))
        if missing:
            msg = f"{arm}: {missing} items without judge/reviewer/solver result"
            if not partial:
                raise SystemExit(msg)
            print("skip", msg)
            continue
        n_all[arm] = len(arm_rows)
        n_pilot[arm] = sum(r["k"] in pilot for r in arm_rows)
        rows += [r for r in arm_rows if r["k"] not in pilot]
        arms[arm] = c
    lj = v5_report.language_judge([(r["k"], r["item"]) for r in rows if r["bank"] and not r["lang_rule"]])
    for r in rows:
        r["lj"] = lj.get(r["k"])
        r["final"] = r["bank"] and not r["lang_rule"] and lj.get(r["k"], False)

    def stats(sel):
        n = len(sel)
        f = [r for r in sel if r["final"]]
        fb = [r for r in f if r["blind_ok"]]
        return dict(written=n, valid=sum(not r["bad"] for r in sel), bank=sum(r["bank"] for r in sel), final=len(f),
                    final_valid=sum(not r["bad"] for r in f), final_blind=len(fb), final_blind_valid=sum(not r["bad"] for r in fb))

    def pct(a, b):
        return f"{100 * a / b:.0f}%" if b else "-"

    out, lines = {}, []
    lines += ["\n## Generation\n", "| Generator | Requests | Template-valid replies | Items written | Pilot items (left out) | Items in estimates | Gen. cost US$ | Gen. seconds per item |",
              "|---|---|---|---|---|---|---|---|"]
    for arm, c in arms.items():
        fs = format_stats(c["run"])
        n = n_all[arm]
        out[f"format|{arm}"] = dict(fs, written=n, pilot=n_pilot[arm], in_estimates=n - n_pilot[arm])
        lines.append(f"| {arm} | {fs['requests']} | {pct(fs['valid_replies'], fs['requests'])} | {n} | {n_pilot[arm]} | {n - n_pilot[arm]} | "
                     f"{fs['cost_usd']:.2f} | {fs['seconds'] / max(n, 1):.1f} |")
    hdr = ("| Group | Generator | Written | Valid of written | Final bank | Valid in final | **Valid final per 10 written** | "
           "Final bank +blind | Valid +blind | Per 10 +blind |")
    for title, key in (("All", lambda r: "all"), ("By language", lambda r: r["lang"]), ("By level", lambda r: f"L{r['L']}"),
                       ("By section", lambda r: r["sec"]), ("By language and level", lambda r: f"{r['lang']} L{r['L']}")):
        lines += [f"\n## {title}\n", hdr, "|" + "---|" * 10]
        groups = ["all"] if title == "All" else sorted({key(r) for r in rows})
        for g in groups:
            for arm in arms:
                sel = [r for r in rows if r["arm"] == arm and (g == "all" or key(r) == g)]
                if not sel:
                    continue
                s = stats(sel)
                out[f"{title}|{g}|{arm}"] = s
                n = s["written"]
                lines.append(f"| {g} | {arm} | {n} | {pct(s['valid'], n)} | {s['final']} | {pct(s['final_valid'], s['final'])} | "
                             f"{10 * s['final_valid'] / n:.1f} | {s['final_blind']} | {pct(s['final_blind_valid'], s['final_blind'])} | "
                             f"{10 * s['final_blind_valid'] / n:.1f} |")
    # why written items are not valid (judge), per generator
    lines += ["\n## Judge faults among written items\n", "| Generator | Written | Not grounded | Not one answer | Level below claim | Level above claim |",
              "|---|---|---|---|---|---|"]
    for arm in arms:
        sel = [r for r in rows if r["arm"] == arm]
        n = len(sel)
        lines.append(f"| {arm} | {n} | {pct(sum(r['grounded'] is False for r in sel), n)} | {pct(sum(r['single'] is False for r in sel), n)} | "
                     f"{pct(sum((r['actual_level'] or 0) < r['L'] for r in sel), n)} | {pct(sum((r['actual_level'] or 0) > r['L'] for r in sel), n)} |")
        out[f"faults|{arm}"] = dict(written=n, not_grounded=sum(r['grounded'] is False for r in sel), not_single=sum(r['single'] is False for r in sel),
                                    level_low=sum((r['actual_level'] or 0) < r['L'] for r in sel), level_high=sum((r['actual_level'] or 0) > r['L'] for r in sel),
                                    lang_rule=sum(r['lang_rule'] for r in sel), lj_fail=sum(r['lj'] is False for r in sel),
                                    lj_judged=sum(r['lj'] is not None for r in sel))
    md = __doc__.strip() + "\n" + "\n".join(lines) + "\n"
    (ROOT / f"exp/check/{TAG}_report.md").write_text(md, encoding="utf-8")
    (ROOT / f"exp/check/{TAG}_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / f"exp/check/{TAG}_rows.json").write_text(json.dumps([{k: (list(v) if k == "k" else v) for k, v in r.items() if k != "item"} for r in rows],
                                                            ensure_ascii=False), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main(partial="--partial" in sys.argv)
