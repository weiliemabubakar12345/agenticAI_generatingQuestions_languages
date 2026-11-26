# damida - 2026-11-18 - new: table of the two generation rounds (first round = development of the validator, second round =
# final templates and Chinese vocabulary hint, validator unchanged), from the two ablation.csv files
"""
    ../.venv_genq/bin/python tools/rounds_table.py       -> ../paper_draft/overleaf/tables/rounds.tex (and prints the pooled numbers)
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R1 = ROOT / "exp/backup_round1_20261118/tables/ablation.csv"
R2 = ROOT / "exp/tables/ablation.csv"
OUT = ROOT.parent / "paper_draft" / "overleaf" / "tables" / "rounds.tex"
# damida - 2026-11-25 - gain of the full validator with 95% CI, and the pooled row from exact item counts
# (tools/validator_gain_ci.py); the pooled row used to be rebuilt from rounded percentages (33.3 instead of 33.4)
GAIN = {1: ROOT / "exp/stats/validator_gain_round1.json", 2: ROOT / "exp/stats/validator_gain_round3.json"}
NAMES = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B", "granite": "Granite-3.3-8B", "aya": "Aya-Expanse-8B"}


def load(p):
    d = {}
    for r in list(csv.reader(open(p, encoding="utf-8")))[1:]:
        d[(r[0], r[1].split()[0])] = r
    return d


def f(x):
    return float(x) if x not in ("", "nan") else float("nan")


def main():
    a, b = load(R1), load(R2)
    gain = {k: json.loads(p.read_text())["gain_full"] for k, p in GAIN.items()}

    def g(k, m):
        x = gain[k][m]
        return f"{x['est']:+.1f} [{x['ci'][0]:.1f}, {x['ci'][1]:.1f}]"
    rows, tot = [], {1: [0, 0, 0, 0], 2: [0, 0, 0, 0]}      # items, valid V0, banked, valid V4
    for m, name in NAMES.items():
        cells = [name]
        for k, d in ((1, a), (2, b)):
            v0, v4 = d[(m, "V0")], d[(m, "V4")]
            n = int(v0[6])
            valid0, valid4, bank4 = f(v0[3]), f(v4[3]), f(v4[2])
            tot[k][0] += n
            tot[k][1] += n * (100 - valid0) / 100       # column 3 is "bad among banked"
            tot[k][2] += n * bank4 / 100
            tot[k][3] += n * bank4 / 100 * (100 - valid4) / 100
            cells += [f"{100 - valid0:.1f}", f"{100 - valid4:.1f}"]
            if k == 2:
                cells += [g(2, name)]
                cells += [f"{f(v4[4]):.1f}", f"{f(v4[5]):.1f}", f"{bank4:.1f}"]
        rows.append(" & ".join(cells) + r" \\")
    pooled = {k: (gain[k]["pooled"]["v0"], gain[k]["pooled"]["v4"], gain[k]["pooled"]["banked"]) for k in tot}
    for k, v in pooled.items():
        print(f"round {k}: pooled valid without validator {v[0]:.1f}%, with full validator {v[1]:.1f}%, bank share {v[2]:.1f}%, items {tot[k][0]}")
    rows.append(r"\midrule")
    rows.append(r"All models & " + f"{pooled[1][0]:.1f} & {pooled[1][1]:.1f} & {pooled[2][0]:.1f} & {pooled[2][1]:.1f} & {g(2, 'pooled')} & -- & -- & {pooled[2][2]:.1f}" + r" \\")
    tex = r"""\begin{table}[htbp]
\caption{Valid items in the bank without and with the full validator, in the first and the second generation round.}\label{tab:rounds}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{First round} & \multicolumn{6}{c}{Second round} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-9}
Model & No validator & Full & No validator & Full & Gain [95\% CI] & Recall & Precision & Banked \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}}
\tabnote{All values in \%; Gain in points (Full minus No validator) with its 95\% interval from the cluster bootstrap over templates
(Section~\ref{sec:stats}); every gain has $p < 0.001$. No validator = valid items among all saved items; Full = valid items among the items that pass the full
validator; Recall and Precision = share of all invalid items that the validator keeps out, and share of the kept-out items that are
invalid; Banked = share of the saved items that pass. Valid = key grounded, exactly one defensible answer, not toxic and judged level =
claimed level, by the key-blind judge. The validator rules were written on the first round, so the second round is the held-out
test.}
\end{table}
"""
    OUT.write_text(tex, encoding="utf-8")
    print("wrote", OUT)


main()
