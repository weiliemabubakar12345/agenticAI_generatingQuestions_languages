# damida - 2026-12-01 - review 12: panel title "Hallucination (%)" -> "Item error (%)" (same numbers; matches the paper text)
# damida - 2026-11-30 - review 9: 'Valid share' label, half-up rounding of displayed numbers, in-figure footers removed (captions carry them)
# damida - 2026-11-30 - figure footers: 'Round 5' -> 'Screening-pilot', macro F1 note (paper review fixes)
# damida - 2026-11-27 - new: Round 5 map per language x level (parameters of tools/param_table.py, judge-based), leader per cell with a
# significance test, and two confusion matrices (claimed x judged level; pipeline decision x judge)
"""
    ../.venv_genq/bin/python -B tools/v6_mapping.py      # (needs numpy + matplotlib) after tools/v6_report.py -> exp/check/v6_mapping.md, .json, exp/check/figures_v6/

Data: exp/check/v6_rows.json (tools/v6_report.py: Round 5 pilot items already left out; Qwen3.8 = all its items), reviewer results,
generation format logs. A cell = one language x one level, listening + reading together (about 25 items per model).

Parameters per cell (higher is better unless marked):
  struct     template-valid replies / requests (format logs, all requests of the two templates)
  valid      valid of written: judge says grounded, one answer, not toxic, judged level = claimed level
  level      judged level = claimed level (Exact Match)
  f1         F1 of the claimed level as a class, in the 4x4 claimed x judged matrix of that language (macro F1 = mean of the 4)
  halluc     (lower better) judge: key not grounded or not exactly one defensible answer
  accept     reviewer gemma-3-12b accepts the item (Faithfulness)
  yield      valid final items per 10 written
  tok        (lower better) generation tokens per written item (all attempts, prompt + completion)

Leader of a cell = best value. "Clear leader" = the leader beats the runner-up in an item bootstrap within the cell (2,000 resamples,
seed 20261127; requests for struct), two-sided p, Holm over the 20 cells of that parameter, adjusted p < 0.05. Otherwise the cell is a
tie between the leader and every model not clearly below it. Items of one template are not independent, so these p-values are
optimistic; read them as a screen, not as the paper's inference (that is tools/v6_bootstrap.py, clustered over templates).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _r0(x):
    """Half-up rounding for displayed numbers (Python rounds exact halves to even: 17.5 -> 18 but 82.5 -> 82)."""
    return str(int(np.floor(float(x) + 0.5)))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "exp/check"
FIG = OUT / "figures_v6"
LANGS = ["en", "ja", "ko", "zhs", "zht"]
LEVELS = [1, 2, 3, 4]
REF_REV = "exp/validate/reviewer_gemma3_12b_item2_v5"   # Qwen3.8 reviewer (tools/v5_report.py ARMS)
PARAMS = [("struct", "Struct compliance (%)", True), ("valid", "Valid share (%)", True), ("level", "Level exact match (%)", True),
          ("f1", "Level F1 (per language)", True), ("halluc", "Item error (%)", False), ("accept", "Reviewer accept (%)", True),
          ("yield", "Yield (valid final per 10 written)", True), ("tok", "Generation tokens per item", False)]
rng = np.random.default_rng(20261127)


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def f1_level(claimed, judged, L):
    tp = sum(c == L and j == L for c, j in zip(claimed, judged))
    fp = sum(c != L and j == L for c, j in zip(claimed, judged))
    fn = sum(c == L and j != L for c, j in zip(claimed, judged))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    import v6_report
    rows = json.loads((OUT / "v6_rows.json").read_text())
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    # reviewer verdicts and format logs per arm
    acc, fmt = {}, defaultdict(lambda: defaultdict(list))
    for arm in arms:
        c = v6_report.ARMS[arm]
        for r in jl(ROOT / c["rev"] / "results.jsonl"):
            acc[(r["run"], r["template"], r["idx"])] = r.get("verdict") == "accept" and not r.get("needs_review")
        for f in (ROOT / "exp/fmt" / c["run"]).glob("*/format_log.jsonl"):
            t = f.parent.name
            lang, lv, _ = t.split("_")
            for x in jl(f):
                u = x.get("usage") or {}
                fmt[arm][(lang, int(lv[1:]))].append((bool(x.get("ok")), (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)))
    # per-item values
    cell = defaultdict(lambda: defaultdict(list))   # (arm, lang, L) -> param -> list of 0/1 or numbers
    lang_items = defaultdict(list)                 # (arm, lang) -> [(claimed, judged)]
    for r in rows:
        k = (r["arm"], r["lang"], r["L"])
        d = cell[k]
        d["valid"].append(0 if r["bad"] else 1)
        d["level"].append(int(r["actual_level"] == r["L"]))
        d["halluc"].append(int(r["grounded"] is False or r["single"] is False))
        d["accept"].append(int(acc.get(tuple(r["k"]), False)))
        d["yield"].append(10 * int(r["final"] and not r["bad"]))
        lang_items[(r["arm"], r["lang"])].append((r["L"], r["actual_level"]))
    for arm in arms:
        for lang in LANGS:
            for L in LEVELS:
                reqs = fmt[arm][(lang, L)]
                cell[(arm, lang, L)]["struct"] = [int(ok) for ok, _ in reqs]
                n = len(cell[(arm, lang, L)]["valid"])
                cell[(arm, lang, L)]["tok_total"] = sum(t for _, t in reqs)
                cell[(arm, lang, L)]["n_written"] = n

    def value(arm, lang, L, p, idx=None):
        d = cell[(arm, lang, L)]
        if p == "tok":
            return d["tok_total"] / max(d["n_written"], 1)
        if p == "f1":
            items = lang_items[(arm, lang)]
            if idx is not None:
                items = [items[i] for i in idx]
            c, j = zip(*items)
            return f1_level(c, j, L)
        v = d[p] if idx is None else [d[p][i] for i in idx]
        m = float(np.mean(v)) if len(v) else float("nan")
        return m * 100 if p not in ("yield",) else m

    def boot(arm, lang, L, p, B=2000):
        if p == "f1":
            n = len(lang_items[(arm, lang)])
        else:
            n = len(cell[(arm, lang, L)][p])
        return np.array([value(arm, lang, L, p, rng.integers(0, n, n)) for _ in range(B)])

    out = {"params": {}, "cells_n": {}, "notes": __doc__.strip()}
    lines = [__doc__.strip(), ""]
    for arm in arms:
        out["cells_n"][arm] = {f"{lang} L{L}": cell[(arm, lang, L)]["n_written"] for lang in LANGS for L in LEVELS}
    for p, title, hib in PARAMS:
        table = {arm: {f"{lang} L{L}": value(arm, lang, L, p) for lang in LANGS for L in LEVELS} for arm in arms}
        leaders, ps = [], []
        for lang in LANGS:
            for L in LEVELS:
                vals = sorted(((table[a][f"{lang} L{L}"], a) for a in arms), reverse=hib)
                lead, run = vals[0][1], vals[1][1]
                if p == "tok":
                    pval = 0.0   # deterministic cost measure, no sampling test
                else:
                    d = boot(lead, lang, L, p) - boot(run, lang, L, p)
                    d = d if hib else -d
                    pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
                leaders.append((f"{lang} L{L}", lead, run))
                ps.append(pval)
        adj = holm(np.array(ps)) if p != "tok" else np.zeros(len(ps))
        res = {}
        for (c, lead, run), pa in zip(leaders, adj):
            res[c] = dict(leader=lead, runner_up=run, p_holm=round(float(pa), 4), clear=bool(pa < 0.05))
        out["params"][p] = dict(title=title, higher_is_better=hib, values=table, leaders=res)
        lines += [f"\n## {title}{'' if hib else ' (lower is better)'}\n",
                  "| Model | " + " | ".join(f"{lang} L{L}" for lang in LANGS for L in LEVELS) + " |", "|---|" + "---|" * 20]
        for a in arms:
            cells = []
            for lang in LANGS:
                for L in LEVELS:
                    v = table[a][f"{lang} L{L}"]
                    s = f"{v:.0f}" if p not in ("f1", "yield") else f"{v:.2f}" if p == "f1" else f"{v:.1f}"
                    lr = res[f"{lang} L{L}"]
                    if lr["leader"] == a:
                        s = f"**{s}**" + ("*" if lr["clear"] else "")
                    cells.append(s)
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        clear = [c for c, r in res.items() if r["clear"]]
        lines.append(f"\nBold = leader of the cell; * = clear leader (Holm p < 0.05 vs runner-up). Clear: {len(clear)} of 20"
                     + (" (" + ", ".join(c + ": " + res[c]["leader"] for c in clear) + ")" if clear and p != "tok" else "") + ".")
        # count of cells led per model
        cnt = defaultdict(lambda: [0, 0])
        for r in res.values():
            cnt[r["leader"]][0] += 1
            cnt[r["leader"]][1] += r["clear"]
        lines.append("Cells led (clear): " + ", ".join(f"{a} {cnt[a][0]} ({cnt[a][1]})" for a in arms if cnt[a][0]) + ".")

    # damida - 2026-11-27 - by language and by level (pooled, ~105 / ~190 items per model), cluster bootstrap over templates
    for r in rows:
        r["accept"] = int(acc.get(tuple(r["k"]), False))
    req_t = defaultdict(list)   # (arm, template) -> [ok]
    for arm in arms:
        for f in (ROOT / "exp/fmt" / v6_report.ARMS[arm]["run"]).glob("*/format_log.jsonl"):
            req_t[(arm, f.parent.name)] = [int(bool(x.get("ok"))) for x in jl(f)]
    item_val = {"valid": lambda r: 0 if r["bad"] else 1, "level": lambda r: int(r["actual_level"] == r["L"]),
                "halluc": lambda r: int(r["grounded"] is False or r["single"] is False), "accept": lambda r: r["accept"],
                "yield": lambda r: 10 * int(r["final"] and not r["bad"])}
    by_t = defaultdict(lambda: defaultdict(list))   # (arm, template) -> param -> values
    for r in rows:
        for p, fn in item_val.items():
            by_t[(r["arm"], r["t"])][p].append(fn(r))
    for (arm, t), v in req_t.items():
        by_t[(arm, t)]["struct"] = v
    templates = sorted({t for _, t in by_t})
    out["marginal"] = {}
    for gname, gkey, groups in (("language", lambda t: t.split("_")[0], LANGS), ("level", lambda t: int(t.split("_")[1][1:]), LEVELS)):
        lines.append(f"\n## By {gname} (pooled; cluster bootstrap over templates, 4,000 resamples; Holm over all comparisons of a parameter)\n")
        lines.append("Top group = the leader and every model not significantly below it (Holm p >= 0.05). Values: % (yield: per 10).\n")
        lines += ["| Parameter | " + " | ".join(str(g) if gname == "language" else f"L{g}" for g in groups) + " |", "|---|" + "---|" * len(groups)]
        for p, title, hib in [x for x in PARAMS if x[0] in ("struct", "valid", "halluc", "yield", "accept", "level")]:
            pv, tests = {}, []
            for g in groups:
                ts = [t for t in templates if gkey(t) == g]

                def stat(arm, sample):
                    v = [x for t in sample for x in by_t[(arm, t)][p]]
                    return (np.mean(v) * (1 if p == "yield" else 100)) if v else np.nan
                pt = {a: stat(a, ts) for a in arms}
                draws = {a: np.array([stat(a, rng.choice(ts, len(ts))) for _ in range(4000)]) for a in arms}
                lead = (max if hib else min)(arms, key=lambda a: pt[a])
                pv[g] = (pt, lead)
                for a in arms:
                    if a == lead:
                        continue
                    d = draws[lead] - draws[a]
                    d = d if hib else -d
                    d = d[~np.isnan(d)]
                    tests.append((g, a, min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
            adj = holm(np.array([x[2] for x in tests]))
            top = {g: [pv[g][1]] for g in groups}
            for (g, a, _), pa in zip(tests, adj):
                if pa >= 0.05:
                    top[g].append(a)
            out["marginal"][f"{gname}|{p}"] = {str(g): dict(values={a: round(float(pv[g][0][a]), 2) for a in arms}, leader=pv[g][1],
                                                            top_group=top[g]) for g in groups}
            short = {a: a.split()[0].replace("Qwen3.8-27B", "Qwen3.8") for a in arms}
            cells = []
            for g in groups:
                pt, lead = pv[g]
                fmtv = (lambda x: f"{x:.1f}") if p == "yield" else (lambda x: f"{x:.0f}")
                others = [short[a] for a in top[g][1:]]
                cells.append(f"**{short[lead]} {fmtv(pt[lead])}**" + (" ~ " + ", ".join(others) if others else " (alone)"))
            lines.append(f"| {title}{'' if hib else ' (lower better)'} | " + " | ".join(cells) + " |")

    # confusion matrices
    lines.append("\n## Confusion matrix A: claimed level x judged level (rows claimed L1-L4, columns judged L1-L4; macro F1 per language averaged)\n")
    out["confusion_level"], out["confusion_filter"] = {}, {}
    for arm in arms:
        m = np.zeros((4, 4), int)
        for r in rows:
            if r["arm"] == arm and r["actual_level"] in LEVELS:
                m[r["L"] - 1][r["actual_level"] - 1] += 1
        mf = np.mean([np.mean([f1_level(*zip(*lang_items[(arm, lang)]), L) for L in LEVELS]) for lang in LANGS])
        out["confusion_level"][arm] = dict(matrix=m.tolist(), macro_f1=round(float(mf), 4))
        lines.append(f"**{arm}** (macro F1 {mf:.2f}): " + " / ".join("L%d: [%s]" % (i + 1, ", ".join(map(str, m[i]))) for i in range(4)))
    lines += ["\n## Confusion matrix B: pipeline decision x judge\n",
              "| Model | Valid, kept (TP) | Not valid, kept (FP, leak) | Valid, dropped (FN) | Not valid, dropped (TN) | Precision of the bank | Recall of valid items | Leak rate |",
              "|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        s = [r for r in rows if r["arm"] == arm]
        tp = sum(r["final"] and not r["bad"] for r in s)
        fp = sum(r["final"] and r["bad"] for r in s)
        fn = sum(not r["final"] and not r["bad"] for r in s)
        tn = sum(not r["final"] and r["bad"] for r in s)
        out["confusion_filter"][arm] = dict(tp=tp, fp=fp, fn=fn, tn=tn)
        lines.append(f"| {arm} | {tp} | {fp} | {fn} | {tn} | {100 * tp / (tp + fp):.0f}% | {100 * tp / (tp + fn):.0f}% | {100 * fp / (fp + tn):.0f}% |")
    (OUT / "v6_mapping.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "v6_mapping.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    figures(out, arms)
    print("\n".join(lines))


def figures(out, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    FIG.mkdir(parents=True, exist_ok=True)
    blue = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    ink, muted = "#2b2b28", "#6b6b66"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5})
    cols = [f"{lang} L{L}" for lang in LANGS for L in LEVELS]
    show = ["valid", "yield", "level", "halluc"]
    titles = {"valid": "Valid share (%)", "yield": "Yield (% of written items that end as valid final items)",
              "level": "Level exact match (%)", "halluc": "Item error (%)"}
    # damida - 2026-12-01 - full-page portrait figure, every cell a percentage (yield per 10 written x 10)
    fig, axes = plt.subplots(len(show), 1, figsize=(7.8, 8.5))
    LNAME = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese (S)", "zht": "Chinese (T)"}
    for k, (ax, p) in enumerate(zip(axes, show)):
        P = out["params"][p]
        M = np.array([[P["values"][a][c] for c in cols] for a in arms])
        if p == "yield":
            M = M * 10
        hib = P["higher_is_better"]
        # Fixed percentage scales: the same shade has the same meaning in
        # all higher-is-better panels; item error uses the reversed scale.
        shade = M / 100 if hib else 1 - M / 100
        ax.imshow(M, cmap=blue if hib else blue.reversed(), vmin=0, vmax=100, aspect="auto")
        for i, a in enumerate(arms):
            for j, c in enumerate(cols):
                v = M[i, j]
                lr = P["leaders"][c]
                txt = _r0(v)
                bold = lr["leader"] == a
                ax.text(j, i, txt + ("*" if bold and lr["clear"] else ""), ha="center", va="center", fontsize=8.6,
                        color="white" if shade[i, j] > 0.55 else ink, fontweight="bold" if bold else "normal")
        for x in (3.5, 7.5, 11.5, 15.5):
            ax.axvline(x, color="white", linewidth=1.5)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels(arms, color=ink, fontsize=8.6)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c.split(" ")[1] for c in cols], rotation=0, fontsize=7.6, color=ink)
        ax.tick_params(axis="x", pad=1)
        if k in (0, len(show) - 1):   # language names once on top and once at the bottom
            for g, lg in enumerate(LANGS):
                ax.text(g * 4 + 1.5, -0.95 if k == 0 else 6.2 + (0.55 if k else 0), LNAME[lg], ha="center", va="bottom" if k == 0 else "top", fontsize=8.4, color=ink, fontweight="bold", clip_on=False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(titles[p] + ("" if hib else " - lower is better"), loc="left", fontsize=9.6, color=ink, pad=(22 if k == 0 else 3))
    fig.subplots_adjust(left=0.22, right=0.99, top=0.92, bottom=0.20, hspace=0.44)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    for x, cmap, label in [(0.24, blue, "Valid share / yield / level match (%)"),
                           (0.64, blue.reversed(), "Item error (%) - lower is better")]:
        cax = fig.add_axes([x, 0.085, 0.32, 0.013])
        cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 100), cmap=cmap), cax=cax, orientation="horizontal")
        cb.set_ticks([0, 25, 50, 75, 100])
        cb.set_ticklabels(["0", "25", "50", "75", "100"])
        cb.ax.tick_params(labelsize=7, length=2, pad=2)
        cb.set_label(label, fontsize=7, labelpad=3)
        cb.outline.set_visible(False)
    fig.savefig(FIG / "map_language_level.png", dpi=250)
    fig.savefig(FIG / "map_language_level.pdf")
    plt.close(fig)
    # confusion matrices, percentages only: per model one block = [claimed x judged level | judge x pipeline], row shares.
    # Axes placed by hand in inches so that nothing overlaps.
    FW, FH = 7.1, 7.8
    fig = plt.figure(figsize=(FW, FH))
    def box(x, y, w, h):
        return fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    COLW, ROWH = 3.5, 2.3
    LV, FL = 1.35, 0.9           # side of the level matrix / of the pipeline matrix
    for i, a in enumerate(arms):
        rr, cc = divmod(i, 2)
        x0 = 0.1 + cc * COLW
        ytop = FH - 0.1 - rr * ROWH
        fig.text(x0 / FW, (ytop - 0.2) / FH, a, fontsize=11.5, fontweight="bold", color=ink, ha="left", va="center")
        m = np.array(out["confusion_level"][a]["matrix"], float)
        r = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax = box(x0 + 0.45, ytop - 0.45 - LV, LV, LV)
        ax.imshow(r, cmap=blue, vmin=0, vmax=1)
        for y in range(4):
            for x in range(4):
                ax.text(x, y, _r0(100 * r[y, x]) + "%", ha="center", va="center", fontsize=8.6,
                        color="white" if r[y, x] > 0.55 else ink)
        ax.set_xticks(range(4), [f"L{k}" for k in LEVELS])
        ax.set_yticks(range(4), [f"L{k}" for k in LEVELS])
        ax.tick_params(length=0, labelsize=9, pad=2)
        ax.set_xlabel("judged level", fontsize=9, color=muted, labelpad=2)
        ax.set_ylabel("claimed level", fontsize=9, color=muted, labelpad=2)
        ax.set_title(f"macro F1 {out['confusion_level'][a]['macro_f1']:.2f}", fontsize=9, color=muted, pad=3)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        c = out["confusion_filter"][a]
        m2 = np.array([[c["tp"], c["fn"]], [c["fp"], c["tn"]]], float)
        r2 = m2 / m2.sum(1, keepdims=True)
        ax = box(x0 + 0.45 + LV + 0.55, ytop - 0.45 - LV + (LV - FL) / 2, FL, FL)
        ax.imshow(r2, cmap=blue, vmin=0, vmax=1)
        for y in range(2):
            for x in range(2):
                pct = _r0(100 * r2[y, 0]) if x == 0 else 100 - int(_r0(100 * r2[y, 0]))
                ax.text(x, y, f"{pct}%", ha="center", va="center", fontsize=10, color="white" if r2[y, x] > 0.55 else ink)
        ax.set_xticks(range(2), ["kept", "dropped"])
        ax.set_yticks(range(2), ["valid", "not valid"], rotation=90, va="center")
        ax.tick_params(length=0, labelsize=8.4, pad=2)
        ax.set_xlabel("pipeline", fontsize=9, color=muted, labelpad=2)
        ax.set_ylabel("judge", fontsize=9, color=muted, labelpad=2)
        ax.set_title("final bank", fontsize=9, color=muted, pad=3)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    cax = box(1.6, 0.55, FW - 3.2, 0.16)
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=blue, aspect="auto", extent=[0, 100, 0, 1])
    cax.set_yticks([])
    cax.set_xticks([0, 25, 50, 75, 100])
    cax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8)
    cax.tick_params(length=2, pad=2)
    cax.set_xlabel("Share of row (%); rounded values may not sum to 100%", fontsize=8.5, color=ink, labelpad=3)
    for s_ in cax.spines.values():
        s_.set_visible(False)
    fig.savefig(FIG / "confusion.png", dpi=250)
    fig.savefig(FIG / "confusion.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    main()
