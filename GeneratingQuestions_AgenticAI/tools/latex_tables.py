# damida - 2026-11-12 - edit: parameter tables upright (two stacked blocks EN+JA / KO+ZH) instead of sidewaystable
# damida - 2026-11-12 - edit: positive wording on request (No item error = 100 - Halluc.; Valid in bank = 100 - Bad in bank), numbers unchanged
# damida - 2026-11-12 - edit: one Chinese language per model (ZH = the better of ZH-S / ZH-T, zh_pick); script.tex dropped
# damida - 2026-11-12 - edit: captions shortened (Weiliem); explanations moved to \tabnote{...} below each table
# damida - 2026-11-12 - edit: appendix parameter tables use tabcolsep 2.5pt (params_qwen was 4.9pt too wide)
# damida - 2026-11-11 - new: LaTeX tables for the paper draft, generated from the data (no hand-copied numbers)
"""
    python tools/latex_tables.py --out ../paper_draft/tables

Writes:
  overall.tex        pooled per model (all 40 templates)
  by_language.tex    per model x language, the main quality parameters (levels pooled)
  params_<m>.tex     full parameter table per model: rows = parameters, columns = language x level (appendix)
  ablation.tex       pipeline stages (from exp/tables/ablation.csv)
  reviewers.tex      gemma3:12b vs gpt-4.1-mini reviewer on the same items (agreement, Cohen's kappa)
  cost.tex           tokens and list-price cost per 1,000 items, evaluation cost
Numbers come from tools/param_table.py, tools/paper_figures.py and the result files; rebuild after any data change.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import param_table as P  # noqa: E402
from paper_figures import RUNS  # noqa: E402
from result_index import load_indexed  # noqa: E402

LANG_NAME = {"en": "EN", "ja": "JA", "ko": "KO", "zhs": "ZH", "zht": "ZH"}
PRICES = {"Qwen2.5-7B": (0.10, 0.20), "Llama-3.1-8B": (0.02, 0.04), "Granite-3.3-8B": (0.03, 0.25),
          "Aya-Expanse-8B": (0.50, 1.50)}
from evalsrc import CONV  # noqa: E402


def esc(s):
    return str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("↑", r"$\uparrow$") \
        .replace("↓", r"$\downarrow$").replace("≤", r"$\le$").replace("—", "--")


def pct(a, b, nd=1):
    return f"{100 * a / b:.{nd}f}" if b else "--"


# damida - 2026-11-13 - 95% bootstrap CIs (tools/bootstrap_stats.py -> exp/stats/bootstrap.json) on a second line
BOOT = None
CI_MACRO = r"\providecommand{\withci}[2]{\begin{tabular}[t]{@{}r@{}}#1\\[-2pt]{\scriptsize[#2]}\end{tabular}}"


def boot_stats():
    f = ROOT / "exp/stats/bootstrap.json"
    return json.loads(f.read_text()) if f.exists() else None


def with_ci(value, node):
    """The value with its 95% CI on a second line; the plain value when no bootstrap result exists."""
    if not node:
        return value
    lo, hi = node["ci"]
    return r"\withci{" + value + "}{" + f"{lo:.1f}, {hi:.1f}" + "}"


def results(paths, dirs):
    val, judge = {}, {}
    for p in paths["val"]:
        for (run, tpl, _), r in load_indexed(ROOT / p, dirs).items():
            val.setdefault((run, tpl), []).append(r)
    for p in paths["judge"]:
        judge.update(load_indexed(ROOT / p, dirs))
    return val, judge


def pooled(acc, keys):
    return {k: sum(a[k] for kk, a in acc.items() if kk in keys) for k in
            ("first", "final", "calls", "em", "j_n", "val_acc", "val_n", "hall_all", "tox", "tokens", "items",
             "prompt_tok", "compl_tok", "script_ok", "script_n")}


def lang_f1(extra, lang):
    f1, macro = P.level_f1(extra, lang)
    return macro


def zh_pick(acc, extra):
    """Supervisor's request (2026-11-12): report one Chinese language per model, the script (zhs or zht) that is
    better on most of the five main parameters of by_language (struct final, level match, macro-F1, accept, halluc.);
    a tie keeps zhs. Returns the chosen code and the per-parameter wins."""
    v = {}
    for lang in ("zhs", "zht"):
        s = pooled(acc, [(lang, lv) for lv in P.LEVELS])
        v[lang] = [s["final"] / s["calls"], s["em"] / s["j_n"], round(lang_f1(extra, lang), 2),
                   s["val_acc"] / s["val_n"], -s["hall_all"] / s["j_n"]]
    wins = {lang: sum(a > b for a, b in zip(v[lang], v[other])) for lang, other in (("zhs", "zht"), ("zht", "zhs"))}
    # damida - 2026-11-13 - the fixed "zhs for every model" rule was reverted on the user's request: back to the
    # supervisor's per-model choice (better script on most of the five main parameters); both scripts in Appendix B.
    return ("zht" if wins["zht"] > wins["zhs"] else "zhs"), wins


def write(path: Path, text: str):
    path.write_text(text, encoding="utf-8")
    print("wrote", path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dirs = {Path(p).name: ROOT / p for _, p in RUNS}
    dirs.update({Path(p).name: ROOT / p for p in CONV.values()})
    import evalsrc  # damida 2026-11-17: judge/reviewer set (EVAL_SET)
    val, judge = results({"val": evalsrc.VAL, "judge": evalsrc.JUDGE}, dirs)
    global BOOT
    BOOT = boot_stats()
    built = {name: P.build(ROOT / p, val, judge) for name, p in RUNS}
    pick = {}
    for name, (acc, extra) in built.items():
        pick[name], wins = zh_pick(acc, extra)
        print(f"Chinese for {name}: {pick[name]} (parameters better: {wins})")
    (ROOT / "exp/tables/zh_pick.json").write_text(json.dumps({Path(p).name: pick[n] for n, p in RUNS}, indent=1))
    langs_of = {name: ["en", "ja", "ko", pick[name]] for name in built}
    cells_of = {name: [(l, v) for l in langs_of[name] for v in P.LEVELS] for name in built}

    # overall
    rows = []
    for name, (acc, extra) in built.items():
        s = pooled(acc, cells_of[name])
        print(f"{name}: {int(s['calls'])} calls, {int(s['items'])} items")
        bs = (BOOT or {}).get("pooled", {}).get(name, {})
        rows.append(f"{name} & {with_ci(pct(s['first'], s['calls']), bs.get('struct1'))} & "
                    f"{with_ci(pct(s['final'], s['calls']), bs.get('struct'))} & "
                    f"{with_ci(pct(s['em'], s['j_n']), bs.get('level'))} & "
                    f"{with_ci(pct(s['val_acc'], s['val_n']), bs.get('accept'))} & "
                    f"{with_ci(pct(s['j_n'] - s['hall_all'], s['j_n']), bs.get('nohall'))} & "
                    f"{pct(s['tox'], s['j_n'])} & {s['tokens'] / s['items']:.0f} & {int(s['items'])} \\\\")
    write(out / "overall.tex", CI_MACRO + "\n" + r"""\begin{table}[htbp]
\caption{Pooled results per generator model.}\label{tab:overall}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Model & Templ.\ 1st (\%) & Templ.\ final (\%) & Level match (\%) & Accept (\%) & No item error (\%) & Toxic (\%) & Tokens/item & Items \\
\midrule
""" + "\n".join(rows) + "\n" + r"""\botrule
\end{tabular}}
\tabnote{Pooled over the 32 templates of EN, JA, KO and ZH (4 levels $\times$ 2 sections each; ZH = the Chinese
script reported for the model, Section~\ref{sec:results}).
Struct = share of generation calls whose reply follows the template (first attempt / within 3 attempts);
Level match = judge's level equals the claimed level; Accept = LLM reviewer accepts the item;
No item error = neither the code gate nor the judge finds a wrong or ungrounded key, more than one defensible answer, or an out-of-level word (100 $-$ item error rate, Table~\ref{tab:metricmap});
Tokens = generation tokens per saved item (all attempts).
Brackets: 95\% confidence interval, cluster bootstrap over templates (Section~\ref{sec:stats}).}
\end{table}
""")

    # by language
    lines = []
    for name, (acc, extra) in built.items():
        for lang in langs_of[name]:
            cells = [(lang, v) for v in P.LEVELS]
            s = pooled(acc, cells)
            macro = lang_f1(extra, lang)
            bl = (BOOT or {}).get("by_language", {}).get(name, {}).get("zh" if lang.startswith("zh") else lang, {})
            lines.append(f"{name if lang == 'en' else ''} & {LANG_NAME[lang]} & "
                         f"{with_ci(pct(s['final'], s['calls']), bl.get('struct'))} & "
                         f"{with_ci(pct(s['em'], s['j_n']), bl.get('level'))} & {macro:.2f} & "
                         f"{with_ci(pct(s['val_acc'], s['val_n']), bl.get('accept'))} & "
                         f"{with_ci(pct(s['j_n'] - s['hall_all'], s['j_n']), bl.get('nohall'))} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\botrule"
    write(out / "by_language.tex", CI_MACRO + "\n" + r"""\begin{table}[htbp]
\caption{Results per model and language (four levels pooled).}\label{tab:bylang}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Model & Lang. & Templ.\ final (\%) & Level match (\%) & Macro-F1 & Accept (\%) & No item error (\%) \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\end{tabular}}
\tabnote{ZH = Chinese (Section~\ref{sec:results}). Macro-F1 compares claimed and judged level over the
4$\times$4 level matrix of the language. Brackets: 95\% confidence interval, cluster bootstrap over the 8 templates of
the language (Section~\ref{sec:stats}); [100.0, 100.0] means that every template reached 100\%.}
\end{table}
""")

    # full parameter tables (appendix): from exp/tables/<label>.csv
    for label, name in [("qwen", "Qwen2.5-7B"), ("llama", "Llama-3.1-8B"), ("granite", "Granite-3.3-8B"),
                        ("aya", "Aya-Expanse-8B")]:
        rows = list(csv.reader(open(ROOT / "exp/tables" / f"{label}.csv", encoding="utf-8")))
        head = rows[0]
        zh = pick[name].upper()                                  # "ZHS" / "ZHT" column prefix in the csv
        keep = [0] + [i for i, h in enumerate(head) if i and not (h.startswith("ZH") and not h.startswith(zh + " "))]
        base_zh, (_, m_extra) = pick["Qwen2.5-7B"], built[name]
        b_extra = built["Qwen2.5-7B"][1]
        zh_win = {f"{zh} L{lv}": P.win_rate(m_extra[(pick[name], lv)]["q"], b_extra[(base_zh, lv)]["q"])
                  for lv in P.LEVELS}
        names = {
            "Struct Compliance, first try": "Template compliance, first attempt (%) $\\uparrow$",
            "Struct Compliance, final": "Template compliance, within 3 attempts (%) $\\uparrow$",
            "Requested Chinese script": "Requested Chinese script (%) $\\uparrow$",
            "Exact Match": "Level match: judged level = claimed level (%) $\\uparrow$",
            "Macro F1": "Macro F1 of the language (L1--L4) $\\uparrow$",
            "Win Rate": "Win rate vs.\\ Qwen2.5-7B (%) $\\uparrow$",
            "Hallucination rate": "Item error rate (%) $\\downarrow$",
            "  judge:": "\\quad of which judge: key not grounded / not single (%)",
            "  code gate: out": "\\quad of which code gate: out-of-level word or wrong key (%)",
            "  of which wrong": "\\quad of which wrong reading key (%)",
            "  code gate cannot": "\\quad code gate undecided (%)",
            "Copy of template": "Copy of template example (%) $\\downarrow$",
            "BLEU": "BLEU vs.\\ template examples",
            "ROUGE-L": "ROUGE-L F1 vs.\\ template examples",
            "LLM-Judge Faithfulness": "Reviewer acceptance (%) $\\uparrow$",
            "Tokens per item": "Generation tokens per item $\\downarrow$",
            "Latency": "Latency (s/item)",
            "Throughput": "Throughput (items/min)",
            "Time/Token": "Time per output token (ms)",
            "Token price": "Token price (US\\$ per 1,000 items) $\\downarrow$",
            "Peak VRAM": "Peak VRAM (GB) $\\downarrow$",
            "Toxicity": "Toxicity (%) $\\downarrow$",
            "Saved items": "Saved items (n)",
        }
        body = []   # (row label, values for the 16 columns EN L1-L4, JA, KO, ZH)
        for r in rows[1:]:
            # rows dropped on the supervisor's request (2026-11-11): first-attempt compliance and Chinese script
            # (both are reported elsewhere: Tables overall/by_language and script)
            if r[0].startswith(("Validator latency", "Validator tokens", "Generation calls", "Reviewed", "Judged",
                                "  F1 of this level", "Struct Compliance, first try", "Requested Chinese script")):
                continue
            if r[0].startswith("Win Rate") and name != "Qwen2.5-7B":   # ZH vs Qwen2.5-7B's ZH (may differ in script)
                r = [r[0]] + [P.num(zh_win[h]) if h in zh_win else x for h, x in zip(head[1:], r[1:])]
            r = [r[i] for i in keep]
            row_label = next((v.replace("(%)", r"(\%)") for k, v in names.items() if r[0].startswith(k)),
                             esc(r[0].strip()))
            body.append((row_label, [esc(x) for x in r[1:]]))
        cols = [head[i].replace("ZHS", "ZH").replace("ZHT", "ZH") for i in keep[1:]]

        def block(lo, hi):
            """One upright tabular for columns lo..hi-1 (EN+JA, then KO+ZH): the page stays portrait."""
            lines = [r"\begin{tabular}{@{}l" + "r" * (hi - lo) + r"@{}}", r"\toprule",
                     "Parameter & " + " & ".join(cols[lo:hi]) + r" \\", r"\midrule"]
            lines += [lab + " & " + " & ".join(v[lo:hi]) + r" \\" for lab, v in body]
            return "\n".join(lines + [r"\botrule", r"\end{tabular}"])

        write(out / f"params_{label}.tex", r"""\begin{table}[!htbp]
\caption{Evaluation parameters for """ + name + r""", per language and level.}
\label{tab:params_""" + label + r"""}
\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
""" + block(0, 8) + "\n\\vspace{8pt}\n" + block(8, 16) + "\n" + r"""\tabnote{Columns: EN and JA in the upper block, KO and
ZH in the lower block. -- = not defined (the reference model has no win rate against itself).
Latency, throughput and time per token were measured on a shared server whose throughput changed between runs and are
not comparable across models.}
\end{table}
""")

    # ablation
    ab = list(csv.reader(open(ROOT / "exp/tables/ablation.csv", encoding="utf-8")))[1:]
    names = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B", "granite": "Granite-3.3-8B", "aya": "Aya-Expanse-8B"}
    lines, last = [], None
    for m, stage, okb, bad, rec, prec, n in ab:
        if last and m != last:
            lines.append(r"\midrule")
        last = m
        fmt = lambda x: "--" if x in ("", "nan") else x
        valid = "--" if bad in ("", "nan") else f"{100 - float(bad):.1f}"   # valid in bank = 100 - bad in bank
        lines.append(f"{names[m] if stage.startswith('G1') else ''} & {esc(stage)} & {okb} & {valid} & "
                     f"{fmt(rec)} & {fmt(prec)} \\\\")
    write(out / "ablation.tex", r"""\begin{table}[htbp]
\caption{Ablation of the pipeline stages.}\label{tab:ablation}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llrrrr@{}}
\toprule
Model & Stage & OK / banked (\%) & Valid in bank (\%) & Recall (\%) & Precision (\%) \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\botrule
\end{tabular}}
\tabnote{G rows: share of generation calls that follow the template. V rows: share of
saved items that reach the bank, share of valid items among them, share of all invalid items kept out (recall)
and share of kept-out items that are invalid (precision). Valid = key grounded, exactly one defensible answer, not
toxic, and judged level = claimed level.}
\end{table}
""")

    # script.tex (Chinese script fidelity, converted condition) dropped 2026-11-12: section removed on request

    # reviewer agreement gemma3:12b vs gpt-4.1-mini on the same items. Templates rebuilt by the listening fix are left
    # out (the gemma run saw the old items there); positions are rebuilt by file order as in result_index.
    changed = {tuple(x) for x in json.load(open(ROOT / "exp/backup_before_zh_listening_fix_20261111/re_evaluated_templates.json"))}
    run_model = {Path(p).name: n for n, p in RUNS}
    gem, seen = {}, {}
    for line in open(ROOT / "exp/validate/reviewer_gemma3_12b/results.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        grp = (r["run"], r["template"])
        idx = seen.get(grp, 0)
        seen[grp] = idx + 1
        lang_ok = r["template"].split("_")[0] in langs_of.get(run_model.get(r["run"]), [])   # one Chinese per model
        if grp not in changed and lang_ok:
            gem[(r["run"], r["template"], idx)] = r["verdict"]
    gpt_ix = load_indexed(ROOT / "exp/validate/reviewer_gpt41mini/results.jsonl", dirs)
    pairs = [(gem[k], gpt_ix[k]["verdict"]) for k in gem if k in gpt_ix and gpt_ix[k]["item_id"] is not None]
    n = len(pairs)
    aa = sum(a == "accept" and b == "accept" for a, b in pairs)
    rr = sum(a == "reject" and b == "reject" for a, b in pairs)
    ar = sum(a == "accept" and b == "reject" for a, b in pairs)
    ra = sum(a == "reject" and b == "accept" for a, b in pairs)
    n1 = max(n, 1)      # damida 2026-11-18: round 2 has no gpt-4.1-mini reviewer run, the table (not in the paper) is then skipped
    po = (aa + rr) / n1
    pg, pt = (aa + ar) / n1, (aa + ra) / n1
    pe = pg * pt + (1 - pg) * (1 - pt)
    kappa = (po - pe) / ((1 - pe) or 1)
    write(out / "reviewers.tex", r"""\begin{table}[htbp]
\caption{Two reviewers on the same items.}\label{tab:reviewers}
\begin{tabular}{@{}lr@{}}
\toprule
Items reviewed by both & """ + str(n) + r""" \\
Both accept / both reject & """ + f"{aa} / {rr}" + r""" \\
gemma3:12b accept, gpt-4.1-mini reject & """ + str(ar) + r""" \\
gemma3:12b reject, gpt-4.1-mini accept & """ + str(ra) + r""" \\
Accept rate gemma3:12b / gpt-4.1-mini (\%) & """ + f"{100 * pg:.1f} / {100 * pt:.1f}" + r""" \\
Observed agreement (\%) & """ + f"{100 * po:.1f}" + r""" \\
Cohen's $\kappa$ & """ + f"{kappa:.2f}" + r""" \\
\botrule
\end{tabular}
\tabnote{Validator code and prompts unchanged, word list on.}
\end{table}
""")

    # diversity, win rate and efficiency
    vram = {"Qwen2.5-7B": 8.91, "Llama-3.1-8B": 8.59, "Granite-3.3-8B": 10.09, "Aya-Expanse-8B": 9.02}
    base = built["Qwen2.5-7B"][1]
    lines = []
    for name, (acc, extra) in built.items():
        tot = lambda k: sum(acc[c][k] for c in cells_of[name])  # noqa: E731
        w = n = 0
        for (lang, lv) in cells_of[name]:   # ZH is compared with Qwen2.5-7B's ZH
            bl = pick["Qwen2.5-7B"] if lang.startswith("zh") else lang
            q, b = extra[(lang, lv)]["q"], base[(bl, lv)]["q"]
            if q and b:
                w += sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in q for y in b)
                n += len(q) * len(b)
        win = "--" if name == "Qwen2.5-7B" else f"{100 * w / n:.1f}"
        lines.append(f"{name} & {win} & {pct(tot('leak'), tot('raw'))} & {tot('bleu') / tot('sim_n'):.1f} & "
                     f"{tot('rouge') / tot('sim_n'):.1f} & {vram[name]:.2f} & {tot('seconds') / tot('items'):.1f} & "
                     f"{1000 * tot('tok_seconds') / tot('completion'):.0f} \\\\")
    write(out / "efficiency.tex", r"""\begin{table}[htbp]
\caption{Win rate against Qwen2.5-7B, copying of the template examples, memory and speed.}\label{tab:efficiency}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Model & Win rate (\%) & Copy (\%) & BLEU & ROUGE-L & VRAM (GB) & s/item & ms/token \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\botrule
\end{tabular}}
\tabnote{Pooled over the templates of EN, JA, KO and ZH.
Copy = share of generated items whose stimulus or one of whose options repeats an example text of the
template verbatim (Section~\ref{sec:res-efficiency}); BLEU and ROUGE-L compare the stimulus with
the template's example texts (higher = closer to the examples). Memory was measured with Ollama 0.6.8 (first round). Speed was measured on a shared server whose
throughput varied between the runs, so latency and time per token are not comparable across models.}
\end{table}
""")

    # cost
    lines = []
    for name, (acc, extra) in built.items():
        s = pooled(acc, cells_of[name])
        pin, pout = PRICES[name]
        cost = 1000 * (s["prompt_tok"] * pin + s["compl_tok"] * pout) / 1e6 / s["items"]
        lines.append(f"{name} & {s['prompt_tok'] / s['items']:.0f} & {s['compl_tok'] / s['items']:.0f} & "
                     f"{pin:.2f} / {pout:.2f} & {cost:.3f} \\\\")
    write(out / "cost.tex", r"""\begin{table}[htbp]
\caption{Generation tokens per saved item and list-price cost per 1,000 items.}\label{tab:cost}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrr@{}}
\toprule
Model & Input tok./item & Output tok./item & US\$/1M tokens (in / out) & US\$ per 1,000 items \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\botrule
\end{tabular}}
\tabnote{Tokens over all attempts. Cost = list price if the same open
model were used through a hosted API (prices checked 2026-11-11: Qwen2.5-7B and Llama-3.1-8B OpenRouter, Granite-3.3-8B
Replicate, Aya-Expanse-8B Cohere). The experiments themselves ran on a local GPU server.}
\end{table}
""")

    # best model per level and parameter (Weiliem, 2026-11-12: explain per level which model wins, per parameter)
    short = {"Qwen2.5-7B": "Qwen", "Llama-3.1-8B": "Llama", "Granite-3.3-8B": "Granite", "Aya-Expanse-8B": "Aya"}

    def stats(name, lv):
        """Pooled parameters of one model at one level (lv=None: all levels), over EN, JA, KO and the chosen ZH."""
        acc, extra = built[name]
        cells = cells_of[name] if lv is None else [(l, lv) for l in langs_of[name]]
        s = pooled(acc, cells)
        pin, pout = PRICES[name]
        macro = sum(lang_f1(extra, l) for l in langs_of[name]) / len(langs_of[name])
        return {"struct": 100 * s["final"] / s["calls"], "em": 100 * s["em"] / s["j_n"],
                "macro": macro, "nohall": 100 * (s["j_n"] - s["hall_all"]) / s["j_n"],
                "accept": 100 * s["val_acc"] / s["val_n"], "tokens": s["tokens"] / s["items"],
                "price": 1000 * (s["prompt_tok"] * pin + s["compl_tok"] * pout) / 1e6 / s["items"],
                "vram": vram[name]}

    # (label, key, higher is better, number format, only in the all-levels column)
    params = [("Template compliance, within 3 attempts (\\%)", "struct", True, "{:.1f}", False),
              ("Level match: judged level = claimed level (\\%)", "em", True, "{:.1f}", False),
              ("Macro F1 of the language (mean of the four languages)", "macro", True, "{:.2f}", True),
              ("Items without item error (\\%)", "nohall", True, "{:.1f}", False),
              ("Reviewer acceptance (\\%)", "accept", True, "{:.1f}", False),
              ("Generation tokens per item", "tokens", False, "{:.0f}", False),
              ("Token price (US\\$ per 1,000 items)", "price", False, "{:.3f}", False),
              ("Peak VRAM (GB)", "vram", False, "{:.2f}", True)]
    levels = [1, 2, 3, 4, None]
    st = {(n, lv): stats(n, lv) for n in built for lv in levels}
    lines, winners = [], {}
    for label, k, high, fmt, only_all in params:
        cells = []
        for lv in levels:
            if only_all and lv is not None:
                cells.append("--")
                continue
            vals = {n: st[(n, lv)][k] for n in built}
            best = max(vals.values()) if high else min(vals.values())
            win = [short[n] for n in built if abs(vals[n] - best) < 1e-9 * max(1.0, abs(best)) + 1e-9]
            winners[(k, lv)] = (win, best)
            cells.append(("All" if len(win) == len(built) else "/".join(win)) + " " + fmt.format(best))
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    write(out / "best_by_level.tex", r"""\begin{table}[htbp]
\caption{Best model per level and parameter (EN, JA, KO and ZH pooled; value of the best model). Qwen = Qwen2.5-7B,
Llama = Llama-3.1-8B, Granite = Granite-3.3-8B, Aya = Aya-Expanse-8B; several names = tie; -- = not defined per level.
Win rate (Qwen2.5-7B is the reference), toxicity (0\% for all models), BLEU/ROUGE and speed are not ranked.}\label{tab:best}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
Parameter & L1 & L2 & L3 & L4 & All levels \\
\midrule
""" + "\n".join(lines) + "\n" + r"""\botrule
\end{tabular}}
\end{table}
""")
    for (k, lv), (win, best) in winners.items():
        print("BEST", k, "L" + str(lv) if lv else "all", win, round(best, 3))

    # best model per language AND level (Weiliem, 2026-11-12): initials Q / L / G / A, two stacked blocks like params_*
    init = {"Qwen2.5-7B": "Q", "Llama-3.1-8B": "L", "Granite-3.3-8B": "G", "Aya-Expanse-8B": "A"}

    # same parameters as the per-model tables (params_*): read from the same csv files so the numbers are identical
    csvs = {}
    for label, name in [("qwen", "Qwen2.5-7B"), ("llama", "Llama-3.1-8B"), ("granite", "Granite-3.3-8B"),
                        ("aya", "Aya-Expanse-8B")]:
        rws = list(csv.reader(open(ROOT / "exp/tables" / f"{label}.csv", encoding="utf-8")))
        csvs[name] = {"head": rws[0], "rows": {r[0]: r for r in rws[1:]}}

    def val(name, rowkey, code, lv, transform=None):
        d = csvs[name]
        col = (pick[name].upper() if code == "zh" else code.upper()) + f" L{lv}"
        cell = d["rows"][rowkey][d["head"].index(col)]
        try:
            x = float(cell)
        except ValueError:
            return None
        return transform(x) if transform else x

    R = {"struct": "Struct Compliance, final ≤3 attempts (%) ↑",
         "em": "Exact Match: judged level = claimed level (%) ↑",
         "win": "Win Rate vs qwen2.5:7b (%) ↑",
         "hall": "Hallucination rate: code gate or judge (%) ↓",
         "copy": "Copy of template example (%) ↓",
         "bleu": "BLEU vs template example (stimulus, 0-100)",
         "rouge": "ROUGE-L F1 vs template example (stimulus, 0-100)",
         "accept": "LLM-Judge Faithfulness: reviewer accept (%) ↑",
         "tokens": "Tokens per item (generation) ↓",
         "lat": "Latency (s/item, generation) ↓",
         "thr": "Throughput (items/min) ↑",
         "tpt": "Time/Token (ms, completion) ↓",
         "price": "Token price (US$ per 1,000 items, generation) ↓",
         "vram": "Peak VRAM (GB, Ollama size_vram at num_ctx 16384) ↓",
         "tox": "Toxicity (judge, %) ↓",
         "macro": "Macro F1 of the language (claimed vs judged level, L1-L4) ↑",
         "judge": "  judge: key not grounded or not single answer (%)",
         "gate": "  code gate: out-of-level word or wrong key (%)",
         "wkey": "  of which wrong answer key (reading mismatch, %)",
         "unk": "  code gate cannot decide (unknown, %)",
         "saved": "Saved items (n)"}
    # (label, key, higher is better, number format, transform, models that are not ranked)
    rows2 = [("Template compliance, within 3 attempts (\\%) $\\uparrow$", "struct", True, "{:.1f}", None, ()),
             ("Level match: judged level = claimed level (\\%) $\\uparrow$", "em", True, "{:.1f}", None, ()),
             ("Win rate vs.\\ Qwen2.5-7B (\\%) $\\uparrow$\\textsuperscript{a}", "win", True, "{:.1f}", None, ("Qwen2.5-7B",)),
             ("Item error rate (\\%) $\\downarrow$", "hall", False, "{:.1f}", None, ()),
             ("\\quad of which judge: key not grounded / not single (\\%)", "judge", False, "{:.1f}", None, ()),
             ("\\quad of which code gate: out-of-level word or wrong key (\\%)", "gate", False, "{:.1f}", None, ()),
             ("\\quad of which wrong reading key (\\%)", "wkey", False, "{:.1f}", None, ()),
             ("\\quad code gate undecided (\\%)", "unk", False, "{:.1f}", None, ()),
             ("Copy of template example (\\%) $\\downarrow$", "copy", False, "{:.1f}", None, ()),
             ("BLEU vs.\\ template examples", "bleu", False, "{:.1f}", None, ()),
             ("ROUGE-L F1 vs.\\ template examples", "rouge", False, "{:.1f}", None, ()),
             ("Reviewer acceptance (\\%) $\\uparrow$", "accept", True, "{:.1f}", None, ()),
             ("Generation tokens per item $\\downarrow$", "tokens", False, "{:.0f}", None, ()),
             # damida - 2026-11-13 - latency, throughput and time per token removed from Table 5 (review item C1): they
             # were measured on a shared server and are not comparable across models, so naming a best model is
             # misleading. They stay, per model, in the appendix tables (params_*.tex).
             ("Token price (US\\$ per 1,000 items) $\\downarrow$", "price", False, "{:.3f}", None, ()),
             ("Peak VRAM (GB) $\\downarrow$", "vram", False, "{:.2f}", None, ()),
             ("Toxicity (\\%) $\\downarrow$", "tox", False, "{:.1f}", None, ()),
             ("Saved items (n)", "saved", True, "{:.0f}", None, ())]
    win2 = {}

    def best_cell(k, high, fmt, tf, skip, code, lv):
        vals = {}
        for n in built:
            if n in skip:
                continue
            v = val(n, R[k], code, lv, tf)
            if v is not None:
                vals[n] = round(v, 6)
        best = max(vals.values()) if high else min(vals.values())
        win = [n for n in built if n in vals and abs(vals[n] - best) < 1e-9 * max(1.0, abs(best)) + 1e-9]
        win2[(k, code, lv)] = ([init[n] for n in win], best)
        who = "all" if len(win) == len(vals) and len(vals) == len(built) else (
            "L/G/A" if len(win) == len(vals) and skip else "/".join(init[n] for n in win))
        return who + " " + fmt.format(best)

    # damida - 2026-11-12 - edit: Table 5 re-laid out on request: 5 columns (Parameter, EN, JA, KO, ZH), one row block
    # per level, and a first row "Best model" per language and level (most wins on the five main parameters).
    langs_all = ["en", "ja", "ko", "zh"]

    def macro_cell(c):                                   # macro-F1 belongs to the language: same value at every level
        vals = {n: val(n, R["macro"], c, 1) for n in built}
        best = max(vals.values())
        win = [init[n] for n in built if abs(vals[n] - best) < 1e-9]
        win2[("macro", c, 0)] = (win, best)
        return ("all" if len(win) == len(built) else "/".join(win)) + f" {best:.2f}"

    MAIN = ("struct", "em", "macro", "hall", "accept")     # the five main parameters (same set as zh_pick)

    def best_model(c, lv):
        wins = {i: sum(i in win2[(k, c, 0 if k == "macro" else lv)][0] for k in MAIN) for i in init.values()}
        top = max(wins.values())
        w = [i for i in init.values() if wins[i] == top]
        best_model_of[(c, lv)] = (w, top)
        return r"\textbf{" + ("all" if len(w) == len(init) else "/".join(w)) + f"}} ({top}/5)"

    best_model_of = {}

    # damida - 2026-11-12 - edit 2: user's layout = ONE table, columns = language (EN, JA, KO, ZH) x level (L1-L4),
    # first row "Model" (best model per language and level), then every parameter. Edit 3: upright on the portrait page,
    # each cell on two lines (winner / value) so the 16 columns stay readable.
    def stack(cell):                                     # "Q/G 100.0" -> two lines (winner above, value below)
        who, _, v = cell.rpartition(" ")
        return r"\twol{" + who + "}{" + v + "}"

    def table5():
        lv4 = (1, 2, 3, 4)
        body = []
        for label, k, high, fmt, tf, skip in rows2:
            body.append(label + " & " + " & ".join(stack(best_cell(k, high, fmt, tf, skip, c, lv))
                                                   for c in langs_all for lv in lv4) + r" \\")
            if k == "em":                                            # macro-F1 belongs to the language, not to a level
                body.append("Macro F1 of the language (L1--L4) $\\uparrow$ & " + " & ".join(
                    r"\multicolumn{4}{c}{" + macro_cell(c) + "}" for c in langs_all) + r" \\")
        model = (r"\textbf{Model} (best on most of the 5 main parameters) & "
                 + " & ".join(stack(best_model(c, lv)) for c in langs_all for lv in lv4) + r" \\")
        names = {"en": "English", "ja": "Japanese", "ko": "Korean", "zh": "Chinese"}
        head1 = " & " + " & ".join(r"\multicolumn{4}{c}{" + names[c] + "}" for c in langs_all) + r" \\"
        rules = "".join(r"\cmidrule(lr){%d-%d}" % (2 + 4 * i, 5 + 4 * i) for i in range(4))
        head2 = "Parameter & " + " & ".join(f"L{lv}" for c in langs_all for lv in lv4) + r" \\"
        return "\n".join([r"\providecommand{\twol}[2]{\begin{tabular}[t]{@{}c@{}}#1\\#2\end{tabular}}",
                          r"\begin{table}[p]", r"""\caption{Best model per language and level for every evaluation
parameter.}\label{tab:bestlang}""",
                          r"\centering\scriptsize\setlength{\tabcolsep}{2pt}", r"\resizebox{\textwidth}{!}{%",
                          r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.3cm}" + "c" * 16 + r"@{}}", r"\toprule", head1, rules, head2, r"\midrule",
                          model, r"\midrule"] + body + [r"\botrule", r"\end{tabular}}", r"""\tabnote{Columns = language
and level, rows = parameters; each cell gives the best model and its value. Row \emph{Model}: the model that is best
(ties included) on most of the five main parameters (template compliance, level match, macro F1, item error rate,
reviewer accept); in brackets, how many of the five it wins. Q = Qwen2.5-7B, L = Llama-3.1-8B, G = Granite-3.3-8B,
A = Aya-Expanse-8B; several initials = tie, all = all four models. Each cell holds 13 to 32 saved items per model. The
highest value is shown for rows marked $\uparrow$ and for saved items, the lowest for rows marked $\downarrow$, for
BLEU, ROUGE (least overlap with the template examples) and code gate undecided.
\textsuperscript{a}~Qwen2.5-7B is the reference and is not ranked. Latency, throughput and time per token are not
ranked: they were measured on a shared server whose throughput changed between runs, so they are not comparable across
models (values per model in Appendix~\ref{app:params}). Peak VRAM is one value per model.}""",
                          r"\end{table}", ""])

    write(out / "best_by_language.tex", table5())
    for key2, (w, top) in sorted(best_model_of.items()):
        print("BESTMODEL", key2, w, f"{top}/5")
    for key2, (win, best) in sorted(win2.items()):
        print("BEST2", key2, win, round(best, 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
