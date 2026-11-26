# damida - 2026-11-13 - new: appendix table, Chinese results of every model in both scripts (ZH-S and ZH-T)
"""
    ../.venv_genq/bin/python -B tools/zh_scripts_table.py
Uses the same data and functions as tools/latex_tables.py (judge gpt-4.1-mini, reviewer gpt-4.1-mini). Writes
tables/zh_scripts.tex in ../paper_draft/tables and ../paper_draft/overleaf/tables (do not edit by hand).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latex_tables as L  # noqa: E402

P, ROOT = L.P, L.ROOT
OUTS = [ROOT.parent / "paper_draft" / "tables", ROOT.parent / "paper_draft" / "overleaf" / "tables"]


def main():
    dirs = {Path(p).name: ROOT / p for _, p in L.RUNS}
    dirs.update({Path(p).name: ROOT / p for p in L.CONV.values()})
    import evalsrc  # damida 2026-11-17: judge/reviewer set (EVAL_SET)
    val, judge = L.results({"val": evalsrc.VAL, "judge": evalsrc.JUDGE}, dirs)
    pick = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())      # written by tools/latex_tables.py
    rows = []
    for name, p in L.RUNS:
        acc, extra = P.build(ROOT / p, val, judge)
        for lang, label in (("zhs", "Simplified (ZH-S)"), ("zht", "Traditional (ZH-T)")):
            if pick[Path(p).name] == lang:
                label += r"$^{\dagger}$"
            s = L.pooled(acc, [(lang, lv) for lv in P.LEVELS])
            script = 100 * s["script_ok"] / s["script_n"] if s["script_n"] else None
            rows.append((name if lang == "zhs" else "", label, 100 * s["final"] / s["calls"], 100 * s["em"] / s["j_n"],
                         L.lang_f1(extra, lang), 100 * s["val_acc"] / s["val_n"],
                         100 - 100 * s["hall_all"] / s["j_n"], script, int(s["j_n"])))
    lines = [r"\begin{table}[htbp]", r"\caption{Chinese results in both scripts.}\label{tab:zhscripts}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
             r"Model & Script & Templ.\ final (\%) & Level match (\%) & Macro-F1 & Accept (\%) & No item error (\%) & "
             r"Requested script (\%) & Items \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i and i % 2 == 0:
            lines.append(r"\midrule")
        lines.append(f"{r[0]} & {r[1]} & {r[2]:.1f} & {r[3]:.1f} & {r[4]:.2f} & {r[5]:.1f} & {r[6]:.1f} & "
                     f"{'--' if r[7] is None else f'{r[7]:.1f}'} & {r[8]} \\\\")
    lines += [r"\botrule", r"\end{tabular}}",
              r"\tabnote{Four levels pooled; columns as in Table~\ref{tab:bylang}. Requested script = share of items "
              r"written entirely in the script that the template asks for. $^{\dagger}$ = the script reported for the "
              r"model in the main tables (Section~\ref{sec:results}).}", r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    for o in OUTS:
        (o / "zh_scripts.tex").write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
