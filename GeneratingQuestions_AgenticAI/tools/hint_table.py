# damida - 2026-11-18 - new: Chinese with (round 2) vs without (round 2b) the vocabulary hint, key-blind Sonnet judge, one row per model
"""    ../.venv_genq/bin/python tools/hint_table.py   -> ../paper_draft/overleaf/tables/hint.tex (and prints the numbers)"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "paper_draft" / "overleaf" / "tables" / "hint.tex"
NAMES = {"qwen2.5_7b": "Qwen2.5-7B", "llama3.1_8b": "Llama-3.1-8B", "granite3.3_8b": "Granite-3.3-8B", "aya-expanse_8b": "Aya-Expanse-8B"}


def stats(judge, suffix, m):
    n = lvl = bad = 0
    for r in map(json.loads, judge.read_text(encoding="utf-8").splitlines()):
        if r["run"] != f"{m}_schema_{suffix}" or not r["template"].startswith(("zhs", "zht")) or not r.get("parse_ok"):
            continue
        L = int(r["template"].split("_")[1][1:])
        n += 1
        lvl += r["actual_level"] == L
        bad += (r.get("grounded") is False or r.get("single_answer") is False or r.get("toxic") is True or r["actual_level"] != L)
    return n, 100 * lvl / n, 100 * (n - bad) / n


rows, tot = [], {"v2": [0, 0, 0], "v2nh": [0, 0, 0]}
for m, name in NAMES.items():
    c = [name]
    for s in ("v2", "v2nh"):
        n, lv, ok = stats(ROOT / f"exp/judge/judge_sonnet55_blind_{s}/results.jsonl", s, m)
        c += [f"{lv:.1f}", f"{ok:.1f}"]
        tot[s][0] += n; tot[s][1] += n * lv / 100; tot[s][2] += n * ok / 100
        print(name, s, n, f"level {lv:.1f} valid {ok:.1f}")
    rows.append(" & ".join(c) + r" \\")
a, b = tot["v2"], tot["v2nh"]
print("pooled", a[0], f"{100*a[1]/a[0]:.1f} {100*a[2]/a[0]:.1f}", b[0], f"{100*b[1]/b[0]:.1f} {100*b[2]/b[0]:.1f}")
rows += [r"\midrule", "All models & " + f"{100*a[1]/a[0]:.1f} & {100*a[2]/a[0]:.1f} & {100*b[1]/b[0]:.1f} & {100*b[2]/b[0]:.1f}" + r" \\"]
OUT.write_text(r"""\begin{table}[htbp]
\caption{Chinese items with and without the vocabulary hint (Simplified and Traditional pooled, key-blind judge).}\label{tab:hint}
\small
\begin{tabular}{@{}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{With hint} & \multicolumn{2}{c}{Without hint} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Model & Level match & Valid & Level match & Valid \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\tabnote{Level match = share of items the judge places at the requested level; valid = share with a grounded key, one defensible answer, no toxic content and the requested level; all before the validator.}
\end{table}
""", encoding="utf-8")
