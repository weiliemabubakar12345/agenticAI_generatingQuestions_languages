# damida - 2026-11-13 - new: appendix table of the paired model comparisons (exp/stats/bootstrap.json)
"""
    ../.venv_genq/bin/python -B tools/stats_tables.py
Writes tables/pairs.tex in ../paper_draft/tables and ../paper_draft/overleaf/tables (do not edit by hand).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTS = [ROOT.parent / "paper_draft" / "tables", ROOT.parent / "paper_draft" / "overleaf" / "tables"]
SHORT = {"Qwen2.5-7B": "Qwen", "Llama-3.1-8B": "Llama", "Granite-3.3-8B": "Granite", "Aya-Expanse-8B": "Aya"}
COLS = [("struct1", "Templ.\\ 1st"), ("struct", "Templ.\\ final"), ("level", "Level match"), ("accept", "Accept"),
        ("nohall", "No item error"), ("v2_gpt", "Valid in bank (blind judge)"), ("v2_claude", "Valid in bank (original judge)")]
import evalsrc  # noqa: E402  (damida 2026-11-18: round 2 has no second judge)
if evalsrc.ROUND in ("2", "3"):
    COLS = COLS[:-1]


def r1(x):
    return float(f"{x:.1f}")


def cell(r, pooled, k):
    # damida - 2026-11-13 - difference of the values as displayed in Table overall (one decimal), so that a reader who
    # subtracts the table values gets the same number; the p-value comes from the bootstrap of the exact difference
    diff = r1(pooled[r["a"]][k]["est"]) - r1(pooled[r["b"]][k]["est"])
    star = "$^{*}$" if r["p_holm"] < 0.05 else ""
    p = "<0.001" if r["p_holm"] < 0.001 else f"{r['p_holm']:.3f}"
    sign = "$-$" if diff < 0 else "+"
    return (r"\begin{tabular}[t]{@{}r@{}}" + f"{sign}{abs(diff):.1f}{star}" + r"\\[-2pt]{\scriptsize " + p
            + r"}\end{tabular}")


def main():
    s = json.loads((ROOT / "exp/stats/bootstrap.json").read_text())
    pairs = s["pairs"]
    n = len(pairs[COLS[0][0]])
    lines = [r"\begin{table}[htbp]", r"\caption{Paired differences between the models.}\label{tab:pairs}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}l" + "r" * len(COLS) + "@{}}", r"\toprule",
             "Models & " + " & ".join(h + r" (pts)" for _, h in COLS) + r" \\", r"\midrule"]
    for i in range(n):
        a, b = pairs[COLS[0][0]][i]["a"], pairs[COLS[0][0]][i]["b"]
        assert all(pairs[k][i]["a"] == a and pairs[k][i]["b"] == b for k, _ in COLS)
        lines.append(f"{SHORT[a]} $-$ {SHORT[b]} & " + " & ".join(cell(pairs[k][i], s["pooled"], k) for k, _ in COLS)
                     + r" \\")
    lines += [r"\botrule", r"\end{tabular}}",
              r"\tabnote{Difference of the first minus the second model in percentage points, with the Holm-adjusted "
              r"bootstrap $p$-value below it (6 comparisons per column); $^{*}$ = $p < 0.05$. Paired cluster bootstrap "
              f"over the 32 templates, stratified by language, {s['B']:,} replicates (Section~" + r"\ref{sec:stats}). "
              r"Blind judge = Claude Sonnet 5.5 (key hidden); valid in bank after the first validator (V2).}", r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    for o in OUTS:
        (o / "pairs.tex").write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
