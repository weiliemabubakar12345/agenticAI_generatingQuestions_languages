# damida - 2026-11-20 - new: LaTeX table of the validator revision on the third run (reads exp/check/validator_compare_v4_final.*)
"""
    python3 tools/latex_validator_table.py ../paper_draft/overleaf/tables/validator_v2.tex
Numbers come only from the compare files written by tools/validator_compare.py (nothing is typed by hand).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
res = json.loads((ROOT / "exp/check/validator_compare_v4_final.json").read_text())
md = (ROOT / "exp/check/validator_compare_v4_final.md").read_text()
delta = {}
for line in md.splitlines():
    m = re.match(r"\| (\S+) \| ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \| ([\d.]+) \| ([\d.]+) \|", line)
    if m:
        delta[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
ROWS = [("v1", "V1 validator of the main results"), ("rules2", "V1 with revised rule checks"),
        ("review2", "V1 with revised reviewer prompt"), ("v2", "V2 (both revisions)"),
        ("v2+blind", "V2 + blind level guess")]
out = ["\\begin{table}[htbp]",
       "\\caption{Revised validator on the third run (1,322 items). Valid = key-blind judge: key grounded, one defensible answer, not toxic, judged level = claimed level. "
       "$\\Delta$ = difference in the valid share against V1 (paired cluster bootstrap over model and template, 95\\% interval).}\\label{tab:v2}",
       "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
       "Validator & Bank items & Valid in bank (\\%) & Wrong level (\\%) & Bank vs V1 & $\\Delta$ valid (points) \\\\", "\\midrule"]
base = res["v1"]["bank"]
for key, label in ROWS:
    r = res[key]
    d = "--" if key == "v1" else f"{delta[key][0]:+.1f} [{delta[key][1]:+.1f}, {delta[key][2]:+.1f}]"
    out.append(f"{label} & {r['bank']} & {r['valid']:.1f} [{r['ci'][0]:.1f}, {r['ci'][1]:.1f}] & {r['lvl']:.1f} & {r['bank'] / base:.2f} & {d} \\\\")
out += ["\\botrule", "\\end{tabular}}", "\\end{table}", ""]
Path(sys.argv[1]).write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
