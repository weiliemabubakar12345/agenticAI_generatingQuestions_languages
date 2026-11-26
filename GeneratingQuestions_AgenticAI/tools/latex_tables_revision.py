# damida - 2026-11-17 - new: LaTeX tables for the revised validator / judge / human evaluation / template pilot
"""
    ../.venv_genq/bin/python tools/latex_tables_revision.py --out ../paper_draft/tables

Writes four NEW tables (the tables written by latex_tables.py are not touched):
  judge_compare.tex   level match, no-hallucination and reviewer acceptance under the original and the revised judge/reviewer
  residual.tex        share of judged-faulty items left in the bank for each validator configuration
  human.tex           human-valid items vs the verdicts of judges, reviewers, rule checks and solver
  pilot.tex           original vs revised item templates (Qwen2.5-7B, same settings)
Every number is computed from the result files: exp/judge, exp/validate, exp/check, exp/human_eval, exp/tables_judge_compare.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from result_index import load_indexed  # noqa: E402

RUNS = ["qwen2.5_7b_schema", "granite3.3_8b_schema", "aya-expanse_8b_schema", "llama3.1_8b_schema_primary"]
NAMES = {"qwen2.5_7b_schema": "Qwen2.5-7B", "granite3.3_8b_schema": "Granite-3.3-8B",
         "aya-expanse_8b_schema": "Aya-Expanse-8B", "llama3.1_8b_schema_primary": "Llama-3.1-8B"}
ORDER_MODELS = ["Qwen2.5-7B", "Llama-3.1-8B", "Granite-3.3-8B", "Aya-Expanse-8B"]


def pct(a, b, nd=1):
    return f"{100 * a / b:.{nd}f}" if b else "--"


def write(path, text):
    path.write_text(text, encoding="utf-8")
    print("wrote", path)


def judge_compare(out):
    rows = list(csv.DictReader(open(ROOT / "exp/tables_judge_compare/overall.csv", encoding="utf-8")))
    get = lambda m, s: next(r for r in rows if r["model"] == m and r["setup"] == s)
    lines = []
    for m in ORDER_MODELS:
        p, j, g = get(m, "paper"), get(m, "judgeS"), get(m, "judgeS+G")
        lines.append(f"{m} & {p['level_match']} & {j['level_match']} & {p['no_halluc']} & {j['no_halluc']} & "
                     f"{p['accept']} & {g['accept']} \\\\")
    write(out / "judge_compare.tex", r"""\begin{table}[htbp]
\caption{Pooled quality parameters under the original and the revised judge and reviewer.}\label{tab:judgecompare}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Level match (\%)} & \multicolumn{2}{c}{No item error (\%)} & \multicolumn{2}{c}{Accept (\%)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Model & orig. judge & blind judge & orig. judge & blind judge & gpt-4.1-mini & gemma3:12b \\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabular}}
\tabnote{Same items as Table~\ref{tab:overall} (1,167 items; one Chinese script per model). Original judge: gpt-4.1-mini, key shown.
Blind judge: Claude Sonnet 5.5, key hidden. No item error\ = neither the code gate nor the judge finds a wrong or ungrounded key,
more than one defensible answer or an out-of-level word. Accept: original reviewer (gpt-4.1-mini, key shown) and revised
reviewer (gemma3:12b, key hidden).}
\end{table}
""")


def reviewers_blind(out, d):
    J = d["sonnet"]
    bad = lambda k: not (J[k].get("grounded") and J[k].get("single_answer"))
    lines = []
    for name, R in (("Original: gpt-4.1-mini, key shown", d["gptr"]), ("Revised: gemma3:12b, key hidden", d["gem"])):
        c = Counter((not accepted(R, k), bad(k)) for k in J if k in R)
        n = sum(c.values())
        lines.append(f"{name} & {n} & {pct(n - c[(True, True)] - c[(True, False)], n, 0)} & "
                     f"{pct(c[(True, True)], c[(True, True)] + c[(True, False)], 0)} & "
                     f"{pct(c[(True, True)], c[(True, True)] + c[(False, True)], 0)} \\\\")
    write(out / "reviewers_blind.tex", r"""\begin{table}[htbp]
\caption{Original and revised reviewer against the blind judge.}\label{tab:reviewersblind}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrr@{}}
\toprule
Reviewer & Items & Kept (\%) & Rejected items that are invalid (\%) & Invalid items rejected (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabular}}
\tabnote{1,174 items judged by Claude Sonnet 5.5 (key hidden). Kept = accepted and not held for review; rejected = not kept.
The two reviewers differ in model and in prompt.}
\end{table}
""")


def load_all():
    dirs = {r: ROOT / "exp/fmt" / r for r in RUNS}
    d = {"dirs": dirs}
    d["sonnet"] = load_indexed(ROOT / "exp/judge/judge_sonnet55_blind/results.jsonl", dirs)
    d["gptj"] = load_indexed(ROOT / "exp/judge/judge_gpt41mini/results.jsonl", dirs)
    d["gptr"] = load_indexed(ROOT / "exp/validate/reviewer_gpt41mini/results.jsonl", dirs)
    d["gem"] = load_indexed(ROOT / "exp/validate/reviewer_gemma3_12b_item/results.jsonl", dirs)
    d["solver"] = {(x["run"], x["template"], x["idx"]): x
                   for x in map(json.loads, open(ROOT / "exp/check/solver_haiku_bank/results.jsonl", encoding="utf-8"))}
    return d


def accepted(R, k):
    v = R.get(k) or {}
    return v.get("verdict") == "accept" and not v.get("needs_review")


def residual(out, d):
    J = d["sonnet"]
    bad = lambda k: not (J[k].get("grounded") and J[k].get("single_answer"))
    rules_ok = lambda k: (d["solver"].get(k) or {}).get("rules") == "ok"
    solv = lambda k: (d["solver"].get(k) or {}).get("solver_verdict") == "pass"
    setups = [("No filter", lambda k: True),
              ("Original reviewer (gpt-4.1-mini)", lambda k: accepted(d["gptr"], k)),
              ("Revised reviewer (gemma3:12b)", lambda k: accepted(d["gem"], k)),
              ("Rule checks + revised reviewer", lambda k: rules_ok(k) and accepted(d["gem"], k)),
              ("Rule checks + solver", lambda k: rules_ok(k) and solv(k)),
              ("Rule checks + revised reviewer + solver", lambda k: rules_ok(k) and accepted(d["gem"], k) and solv(k))]
    lines = []
    for name, keep in setups:
        cells, tb, tk = [], 0, 0
        for r in RUNS:
            ks = [k for k in J if k[0] == r]
            kept = [k for k in ks if keep(k)]
            b = sum(bad(k) for k in kept)
            tb += b
            tk += len(kept)
            cells.append(f"{pct(len(kept) - b, len(kept), 0)} ({len(kept)})")
        cells.append(f"{pct(tk - tb, tk, 0)} ({tk})")
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    c = Counter((not solv(k), bad(k)) for k in J if rules_ok(k) and "solver_verdict" in d["solver"][k])
    sp = pct(c[(True, True)], c[(True, True)] + c[(True, False)], 0)
    sr = pct(c[(True, True)], c[(True, True)] + c[(False, True)], 0)
    hdr = " & ".join(NAMES[r] for r in RUNS)
    write(out / "residual.tex", r"""\begin{table}[htbp]
\caption{Valid items (\%) in the bank for each validator configuration; kept items in brackets.}\label{tab:residual}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Configuration & """ + hdr + r""" & All \\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabular}}
\tabnote{Invalid = the blind judge (Claude Sonnet 5.5) finds the stimulus insufficient, the key not among the options judged
correct, not exactly one correct option, or a major problem. 1,174 judged items; solver = Claude Haiku 5.5, run on the items
that passed the rule checks. Items held by a rule check or by the solver are counted as not kept.
Among the """ + str(sum(c.values())) + r""" items that passed the rule checks, """ + sp + r"""\% of the items the solver rejects are invalid and the solver rejects """ + sr + r"""\% of the invalid ones.
The judge and the solver are both Claude models, so their agreement is not independent evidence; see Table~\ref{tab:human}.}
\end{table}
""")


def human(out, d):
    rows = list(csv.DictReader(open(ROOT / "exp/human_eval/per_item.csv", encoding="utf-8")))
    items = []
    for r in rows:
        k = (r["run"], r["template"], int(r["idx"]))
        ok = r["key_confirmed"] == "True" and r["single_answer"] == "True"
        s = d["solver"].get(k)
        sol = None if not s or "solver_verdict" not in s else s["solver_verdict"] == "pass"
        j = d["sonnet"].get(k)
        g = d["gptj"].get(k)
        f = {"Original judge (gpt-4.1-mini)": None if not g else bool(g["grounded"] and g["single_answer"]),
             "Blind judge (Claude Sonnet 5.5)": None if not j else bool(j["grounded"] and j["single_answer"]),
             "Revised reviewer (gemma3:12b)": None if k not in d["gem"] else accepted(d["gem"], k),
             "Rule checks": None if not s else s["rules"] == "ok",
             "Rule checks + solver": None if not s else (s["rules"] == "ok" and bool(sol))}
        items.append((ok, f))
    nbad = sum(1 for ok, _ in items if not ok)
    lines = []
    for name in next(iter(items))[1]:
        c = Counter((ok, f[name]) for ok, f in items if f[name] is not None)
        n = sum(c.values())
        bad = c[(False, True)] + c[(False, False)]
        good = c[(True, True)] + c[(True, False)]
        lines.append(f"{name} & {n} & {c[(False, True)]}/{bad} & {c[(True, False)]}/{good} & "
                     f"{pct(c[(True, True)] + c[(False, False)], n, 0)} \\\\")
    write(out / "human.tex", r"""\begin{table}[htbp]
\caption{Verdicts of the automatic checks against the human evaluation.}\label{tab:human}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrr@{}}
\toprule
Check & Items & Invalid items passed & Good items rejected or held & Agreement (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\botrule
\end{tabular}}
\tabnote{50 items of the questionnaire (Section~\ref{sec:humaneval}); """ + str(nbad) + r""" were invalid by the human criterion
(most raters did not choose the key, or most did not find exactly one correct option). All 50 items had been accepted by the
original reviewer (the questionnaire was drawn from its accepted items), so that reviewer cannot be assessed on this sample and has
no row. The blind judge covers only the items of the Chinese script reported for each model.}
\end{table}
""")


def pilot(out, d):
    old, new = "qwen2.5_7b_schema_tplold_ol011", "qwen2.5_7b_schema_tplnew_ol011"
    dirs = {r: ROOT / "exp/fmt" / r for r in (old, new)}
    J = load_indexed(ROOT / "exp/judge/judge_sonnet55_blind_pilot/results.jsonl", dirs)
    G = load_indexed(ROOT / "exp/validate/reviewer_gemma3_12b_item_pilot/results.jsonl", dirs)
    R = [json.loads(l) for l in open(ROOT / "exp/check/rules_pilot/results.jsonl", encoding="utf-8")]
    rv = {(x["run"], x["template"], x["idx"]): x for x in R}
    bad = lambda k: not (J[k].get("grounded") and J[k].get("single_answer"))

    def col(run):
        ks = [k for k in J if k[0] == run]
        rs = [x for x in R if x["run"] == run]
        n = len(rs)
        issue = lambda code: sum(1 for x in rs if any(i["code"] == code for i in x["rule_issues"]))
        kept = [k for k in ks if rv[k]["rules"] == "ok" and accepted(G, k)]
        c = {"items": n, "ok": pct(sum(x["rules"] == "ok" for x in rs), n, 0),
             "copy": issue("copied_template_example"), "script": issue("wrong_script"),
             "endq": issue("text_ends_with_question") + issue("text_is_question") + issue("question_in_text"),
             "bad": pct(len(ks) - sum(bad(k) for k in ks), len(ks), 1),
             "kept": f"{pct(len(kept) - sum(bad(k) for k in kept), len(kept), 1)} ({len(kept)})"}
        for lang in ("en", "ja", "ko", "zhs", "zht"):
            lk = [k for k in ks if k[1].startswith(lang + "_")]
            c[lang] = f"{pct(len(lk) - sum(bad(k) for k in lk), len(lk), 0)} ({len(lk)})"
        return c
    a, b = col(old), col(new)
    row = lambda label, key: f"{label} & {a[key]} & {b[key]} \\\\"
    write(out / "pilot.tex", r"""\begin{table}[htbp]
\caption{Original and revised item templates (Qwen2.5-7B, 10 items per template, same settings).}\label{tab:pilot}
\begin{tabular}{@{}lrr@{}}
\toprule
 & Original templates & Revised templates \\
\midrule
""" + "\n".join([row("Items", "items"), row("Pass all rule checks (\\%)", "ok"),
                 row("Items copying the template example", "copy"), row("Traditional items in Simplified script", "script"),
                 row("Passage ends with or contains the question", "endq"),
                 row("Valid items before filtering (\\%)", "bad"),
                 row("Valid after rule checks + revised reviewer (\\%, kept)", "kept"),
                 r"\midrule", r"\multicolumn{3}{@{}l}{Valid items before filtering by language (\%, items)} \\",
                 row("English", "en"), row("Japanese", "ja"), row("Korean", "ko"),
                 row("Chinese, Simplified", "zhs"), row("Chinese, Traditional", "zht")]) + r"""
\botrule
\end{tabular}
\tabnote{Both runs use the same weights, Ollama version (0.11.10), schema mode and temperature 0.7; the Ollama version differs from
the main runs. Valid = blind judge (Claude Sonnet 5.5) with the level rubric of the original templates for both runs.
A difference of about 5 points in the overall share is within sampling error (about 400 items per run).}
\end{table}
""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load_all()
    judge_compare(args.out)
    # damida 2026-11-17: residual and reviewers_blind are no longer written: the complete validator is in the ablation table
    # (tools/ablation.py --checks-results), under one definition of a valid item
    human(args.out, d)
    pilot(args.out, d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
