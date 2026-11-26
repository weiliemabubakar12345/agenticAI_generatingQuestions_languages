# damida - 2026-11-13 - new: LaTeX table of the passage-level lexical profile (tools/lexical_profile.py)
"""
Input:  exp/lexical/profile.json (tools/lexical_profile.py)
Output: tables/lexical.tex in ../paper_draft/tables and ../paper_draft/overleaf/tables (do not edit by hand),
and the numbers quoted in the text, printed to the screen.

    python3 -B tools/lexical_table.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTS = [ROOT.parent / "paper_draft" / "tables", ROOT.parent / "paper_draft" / "overleaf" / "tables"]
LANGS = [("en", "EN"), ("ja", "JA"), ("ko", "KO"), ("zh", "ZH")]


def mm(x):
    return f"{x:+.1f}".replace("-", "$-$")


def main():
    P = json.loads((ROOT / "exp/lexical/profile.json").read_text(encoding="utf-8"))
    m = P["main"]
    lines = [r"\begin{table}[htbp]",
             r"\caption{Lexical profile of the stimuli: content words per project band.}\label{tab:lexical}",
             r"\small",
             r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
             r"Lang. & Level & Stimuli & Words & In list (\%) & Band 1 & Band 2 & Band 3 & Band 4 & Above level (\%) \\",
             r"\midrule"]
    for lang, name in LANGS:
        for lv in (1, 2, 3, 4):
            c = m["by_language"][lang][str(lv)]
            above = f"{c[f'above{lv}']:.1f}" if lv < 4 else "--"
            lines.append(f"{name if lv == 1 else ''} & L{lv} & {P['passages_by_language_level'][f'{lang}_L{lv}']} & "
                         f"{c['tokens']:,.0f} & {c['coverage']:.1f} & "
                         + " & ".join(f"{c[f'band{b}']:.1f}" for b in (1, 2, 3, 4)) + f" & {above} \\\\")
        lines.append(r"\midrule")
    for lv in (1, 2, 3, 4):
        c = m["pooled"][str(lv)]
        above = f"{c[f'above{lv}']:.1f}" if lv < 4 else "--"
        lines.append(f"{'Mean' if lv == 1 else ''} & L{lv} & {sum(P['passages_by_language_level'][f'{l}_L{lv}'] for l, _ in LANGS)} & "
                     f"{c['tokens']:,.0f} & {c['coverage']:.1f} & "
                     + " & ".join(f"{c[f'band{b}']:.1f}" for b in (1, 2, 3, 4)) + f" & {above} \\\\")
    lines += [r"\botrule", r"\end{tabular}",
              r"\tabnote{All saved items of the four models; a stimulus shared by several items counts once. Words = "
              r"content words counted (Section~\ref{sec:lexprofile}); In list = share of them found in the level word "
              r"list of the code gate; Band 1--4 = share of the listed words whose easiest listed level lies in the "
              r"range of L1--L4 (Table~\ref{tab:levels}; Band 1 = A1, N5, TOPIK 1, TOCFL Novice; Band 2 = A2, N4, "
              r"TOPIK 2, TOCFL Band A); Above level = share of the listed words above the range of the requested "
              r"level (Band 2--4 at L1, Band 3--4 at L2, Band 4 at L3). Mean = unweighted mean of the four languages.}",
              r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    for o in OUTS:
        o.mkdir(parents=True, exist_ok=True)
        (o / "lexical.tex").write_text(tex, encoding="utf-8")
    print(tex)

    # numbers for the text
    def steps(st):
        # difference of the displayed (rounded) values, so that text and table agree
        return {k: f"{v['lower']:.1f}->{v['upper']:.1f}, {mm(round(v['upper'], 1) - round(v['lower'], 1))} "
                   f"[{mm(v['ci'][0])}, {mm(v['ci'][1])}], "
                   f"p={v['p']:.4f}, p_holm={v['p_holm']:.3f}" for k, v in st.items()}
    for name in ("main", "banked_only", "with_question_options", "out_of_list_as_band4"):
        print(name, json.dumps(steps(P[name]["steps"]), indent=1, ensure_ascii=False))
    for lang, _ in LANGS:
        print(lang, json.dumps(steps(m["steps_by_language"][lang]), indent=1, ensure_ascii=False))
    cells = [m["by_language"][l][str(v)] for l, _ in LANGS for v in (1, 2, 3, 4)]
    print("coverage range", min(c["coverage"] for c in cells), max(c["coverage"] for c in cells))
    for lv in (1, 2, 3, 4):
        print(f"L{lv}", "above own", [round(m["by_language"][l][str(lv)].get(f"above{lv}", float('nan')), 1)
                                      for l, _ in LANGS],
              "band4", [round(m["by_language"][l][str(lv)]["band4"], 1) for l, _ in LANGS],
              "band3", [round(m["by_language"][l][str(lv)]["band3"], 1) for l, _ in LANGS],
              "mean band", round(m["pooled"][str(lv)]["mean_band"], 2))
    print("words total", sum(c["tokens"] for c in cells), "stimuli", P["passages"], "clusters", P["clusters"])


if __name__ == "__main__":
    main()
