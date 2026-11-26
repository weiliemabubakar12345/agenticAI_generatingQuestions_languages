# damida - 2026-11-13 - new: LaTeX table of the judge-dependence check (gpt-4.1-mini judge vs Claude Haiku 5.5 judge)
"""
Inputs (made by tools/compare_judges.py and tools/ablation.py):
  exp/judge/compare_gpt41mini_vs_claude_haiku55.json
  exp/tables/ablation.csv                      (judge gpt-4.1-mini, = Table ablation of the paper)
  exp/tables/ablation_claude_haiku55.csv       (same items and verdicts, judge Claude Haiku 5.5)
Output: tables/judges.tex in ../paper_draft/tables and ../paper_draft/overleaf/tables (do not edit by hand),
and the numbers quoted in the text, printed to the screen.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTS = [ROOT.parent / "paper_draft" / "tables", ROOT.parent / "paper_draft" / "overleaf" / "tables"]
NAMES = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B", "granite": "Granite-3.3-8B", "aya": "Aya-Expanse-8B"}


def abl(path):
    out = {}
    for r in list(csv.reader(open(path, encoding="utf-8")))[1:]:
        if r[1].startswith("V"):
            out[(r[0], r[1][:2])] = {"valid": 100 - float(r[3]), "recall": float(r[4]),
                                     "precision": float(r[5]) if r[5] != "nan" else None}
    return out


def main():
    cmp_ = json.loads((ROOT / "exp/judge/compare_gpt41mini_vs_claude_haiku55.json").read_text())
    g = abl(ROOT / "exp/tables/ablation.csv")
    c = abl(ROOT / "exp/tables/ablation_claude_haiku55.csv")
    f = cmp_["fields"]

    def row(label, key, show_true=True):
        x = f[key]
        a = f"{x['a_true_pct']:.1f}" if show_true else "--"
        b = f"{x['b_true_pct']:.1f}" if show_true else "--"
        return f"{label} & {x['agreement_pct']:.1f} & {x['cohen_kappa']:.2f} & {a} & {b} \\\\"

    lines = [r"\begin{table}[htbp]", r"\caption{Agreement of two judges on the same items.}\label{tab:judges}",
             r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Judgement & Agreement (\%) & Cohen's $\kappa$ & Yes, GPT (\%) & Yes, Claude (\%) \\",
             r"\midrule",
             row("Judged level (L1--L4)", "judged_level", False),
             row("Level equals claimed level", "level_match"),
             row("Key grounded in the stimulus", "grounded"),
             row("Exactly one defensible answer", "single_answer"),
             row("Valid item", "valid"),
             r"\botrule", r"\end{tabular}",
             r"\tabnote{" + f"{cmp_['items']:,} items (all models). GPT = gpt-4.1-mini, Claude = Claude "
             r"Haiku 5.5; the last two columns give the share of items for which each judge answers yes. Valid = key grounded, exactly one defensible answer, not toxic and "
             r"judged level equal to the claimed level. Neither judge marked any item as toxic.}",
             r"\end{table}", "",
             r"\begin{table}[htbp]", r"\caption{Validator effect under two judges.}\label{tab:ablation_judges}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{Judge gpt-4.1-mini (= reviewer model)} & \multicolumn{4}{c}{Judge Claude Haiku 5.5} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Model & V0 valid (\%) & V2 valid (\%) & Gain (pts) & Recall (\%) & V0 valid (\%) & V2 valid (\%) & "
             r"Gain (pts) & Recall (\%) \\", r"\midrule"]
    # damida - 2026-11-13 - 95% CI of the gain (tools/bootstrap_stats.py), shown under the gain
    boot = json.loads((ROOT / "exp/stats/bootstrap.json").read_text())["gain"]
    jname = {"gpt": "gpt-4.1-mini", "claude": "Claude Haiku 5.5"}
    ns = [(NAMES[k], j, boot[NAMES[k]][j]["p"]) for k in NAMES for j in ("gpt", "claude")
          if boot[NAMES[k]][j]["p"] >= 0.05]
    if ns:
        sig_note = ("every gain is significant ($p < 0.05$) except " + "; ".join(
            f"that of {m} under {jname[j]} ($p = {p:.3f}$)" for m, j, p in ns))
    else:
        sig_note = ("every gain is above zero (bootstrap $p \\le "
                    + f"{max(boot[NAMES[k]][j]['p'] for k in NAMES for j in ('gpt', 'claude')):.3f}" + "$)")
    for k in ("qwen", "llama", "granite", "aya"):
        cells = []
        for t, j in ((g, "gpt"), (c, "claude")):
            v0, v2 = t[(k, "V0")]["valid"], t[(k, "V2")]["valid"]
            lo, hi = boot[NAMES[k]][j]["ci"]
            mm = lambda x: f"{x:+.1f}".replace("-", "$-$")   # typographic minus
            gain = r"\withci{" + mm(v2 - v0) + "}{" + f"{mm(lo)}, {mm(hi)}" + "}"
            cells += [f"{v0:.1f}", f"{v2:.1f}", gain, f"{t[(k, 'V2')]['recall']:.1f}"]
        lines.append(f"{NAMES[k]} & " + " & ".join(cells) + r" \\")
    lines += [r"\botrule", r"\end{tabular}}",
              r"\tabnote{Same items and the same validator verdicts; only the judge used as reference differs. "
              r"V0 = every saved item banked, V2 = full validator (Table~\ref{tab:ablation}). Recall = share of the "
              r"items the judge marks invalid that the validator keeps out of the bank. Brackets: 95\% confidence "
              r"interval of the gain, cluster bootstrap over templates (Section~\ref{sec:stats}); " + sig_note + ".}",
              r"\end{table}"]
    macro = r"\providecommand{\withci}[2]{\begin{tabular}[t]{@{}r@{}}#1\\[-2pt]{\scriptsize[#2]}\end{tabular}}"
    tex = macro + "\n" + "\n".join(lines) + "\n"
    for o in OUTS:
        o.mkdir(parents=True, exist_ok=True)
        (o / "judges.tex").write_text(tex, encoding="utf-8")
    print(tex)
    gains = {t: [(c_ if t == "claude" else g)[(k, "V2")]["valid"] - (c_ if t == "claude" else g)[(k, "V0")]["valid"]
                 for k in NAMES] for t, c_ in (("gpt", c), ("claude", c))}
    for t in ("gpt", "claude"):
        tab = g if t == "gpt" else c
        v2 = [tab[(k, "V2")]["valid"] for k in NAMES]
        rec = [tab[(k, "V2")]["recall"] for k in NAMES]
        print(f"{t}: gain {min(gains[t]):.1f}-{max(gains[t]):.1f} pts, V2 valid {min(v2):.1f}-{max(v2):.1f}%, "
              f"recall {min(rec):.1f}-{max(rec):.1f}%")


if __name__ == "__main__":
    main()
