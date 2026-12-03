# damida - 2026-11-30 - new: analyses declared in paper_r5/PLAN_round5.md, addendum 2026-11-30 (points 1-4)
"""
    ../.venv_lex/bin/python -B tools/v6r2_analysis.py [--part judge2,repeat,designer,run2]   -> exp/check/v6r2_analysis.md, .json

judge2   : second judge (gpt-6.1-terra) on the 3,332 run-1 items of the main results (exp/check/v6_rows.json): agreement with Sonnet on
           validity, valid share and yield per model, paired bootstrap vs. the reference (Holm), precision of bank (S3) and final bank
           (S4) under each judge, Kendall tau of the model ranking.
repeat   : 400 run-1 items judged twice by Sonnet: agreement on validity and on the judged level.
designer : 46 designer-written template examples: share rated valid by each judge, reasons of every rejection.
run2     : replication run v6r2 (exp/check/v6r2_rows.json from V6_TAG=v6r2 tools/v6_report.py): valid share and yield per model in
           both runs, run-2 minus run-1 with a template-bootstrap interval, Kendall tau, and the declared confirmatory test
           (Muse yield vs. Qwen3.8, paired by template, seed 20261130, two-sided, alpha 0.05, no correction) plus the secondary tests.
Validity rule of both judges: grounded, exactly one option judged correct, not toxic, judged level = claimed level.
"""
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "exp/judge"
REF = "Qwen3.8-27B"
ORDER = ["Qwen3.8-27B", "Gemma 4 31B", "Muse Glimmer 30B", "Granite 4.2 8B", "DeepSeek V4.1 Flash", "Motif-3"]


def load(f):
    out = {}
    for line in Path(f).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["run"], r["template"], r["idx"])] = r
    return out


def bad(j, L):
    return j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True or j.get("actual_level") != L


def ok(j):
    return j is not None and j.get("actual_level") is not None


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def kappa_multi(a, b, cats=(1, 2, 3, 4)):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe))


def kendall(x, y):
    n = len(x)
    s = 0
    for i, j in combinations(range(n), 2):
        s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return float(s / (n * (n - 1) / 2))


def paired_boot(per_arm_template, measures, seed, B=10000, ref=REF):
    """per_arm_template: {arm: {template: np.array([n, m1, m2, ...])}}; returns point (%), and diff vs ref with CI, p, Holm."""
    arms = [a for a in ORDER if a in per_arm_template]
    templates = sorted(set.intersection(*[set(per_arm_template[a]) for a in arms]))
    langs = defaultdict(list)
    for i, t in enumerate(templates):
        langs[t.split("_")[0]].append(i)
    lang_idx = [np.array(v) for v in langs.values()]
    M = {a: np.array([per_arm_template[a][t] for t in templates], float) for a in arms}

    def stat(a, w):
        s = (M[a] * w[:, None]).sum(0)
        return s[1:] / s[0]
    rng = np.random.default_rng(seed)
    draws = {a: np.zeros((B, len(measures))) for a in arms}
    for b in range(B):
        w = np.zeros(len(templates))
        for li in lang_idx:
            np.add.at(w, rng.choice(li, len(li)), 1)
        for a in arms:
            draws[a][b] = stat(a, w)
    one = np.ones(len(templates))
    out = {"templates": len(templates), "point": {a: [round(100 * x, 1) for x in stat(a, one)] for a in arms}, "vs_ref": {}}
    for m, name in enumerate(measures):
        res = []
        for a in arms:
            if a == ref:
                continue
            d = draws[a][:, m] - draws[ref][:, m]
            pt = stat(a, one)[m] - stat(ref, one)[m]
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            lo, hi = np.percentile(d, [2.5, 97.5])
            res.append([a, pt, lo, hi, p])
        order = sorted(range(len(res)), key=lambda i: res[i][4])
        k, running, adj = len(res), 0.0, [None] * len(res)
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (k - rank) * res[i][4]))
            adj[i] = running
        for (a, pt, lo, hi, p), pa in zip(res, adj):
            out["vs_ref"].setdefault(a, {})[name] = {"diff": round(100 * pt, 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
                                                      "p": round(float(p), 4), "p_holm": round(float(pa), 4)}
    return out


def part_judge2(rep, md):
    rows = json.loads((ROOT / "exp/check/v6_rows.json").read_text())
    j2 = load(J / "judge_gpt61terra_blind_round5/results.jsonl")
    miss = [r for r in rows if not ok(j2.get(tuple(r["k"])))]
    md += ["\n## Second judge (gpt-6.1-terra) on the run-1 items\n",
           f"Items: {len(rows)}; without a usable judge-2 verdict: {len(miss)} (left out of every judge-2 figure below)."]
    rows = [dict(r, bad2=bad(j2[tuple(r['k'])], r["L"])) for r in rows if ok(j2.get(tuple(r["k"])))]
    md += ["\n| Generator | n | Valid (Sonnet) | Valid (judge 2) | Agree | kappa | Yield/10 (Sonnet) | Yield/10 (judge 2) | S3 bank prec. S/J2 | Final prec. S/J2 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    v1s, v2s, y1s, y2s = [], [], [], []
    for a in ORDER + ["all"]:
        sel = [r for r in rows if a == "all" or r["arm"] == a]
        if not sel:
            continue
        n = len(sel)
        v1 = np.array([not r["bad"] for r in sel])
        v2 = np.array([not r["bad2"] for r in sel])
        fin = np.array([r["final"] for r in sel])
        bank = np.array([r["bank"] for r in sel])
        d = dict(n=n, valid_sonnet=100 * v1.mean(), valid_j2=100 * v2.mean(), agree=100 * (v1 == v2).mean(), kappa=kappa(v1, v2),
                 yield_sonnet=10 * (v1 & fin).mean(), yield_j2=10 * (v2 & fin).mean(),
                 bank_prec_s=100 * v1[bank].mean(), bank_prec_j2=100 * v2[bank].mean(),
                 final_prec_s=100 * v1[fin].mean(), final_prec_j2=100 * v2[fin].mean(),
                 both_valid=int((v1 & v2).sum()), only_sonnet=int((v1 & ~v2).sum()), only_j2=int((~v1 & v2).sum()), neither=int((~v1 & ~v2).sum()))
        out[a] = d
        if a != "all":
            v1s.append(d["valid_sonnet"]); v2s.append(d["valid_j2"]); y1s.append(d["yield_sonnet"]); y2s.append(d["yield_j2"])
        md.append(f"| {a} | {n} | {d['valid_sonnet']:.1f} | {d['valid_j2']:.1f} | {d['agree']:.1f} | {d['kappa']:.2f} | {d['yield_sonnet']:.2f} | "
                  f"{d['yield_j2']:.2f} | {d['bank_prec_s']:.1f} / {d['bank_prec_j2']:.1f} | {d['final_prec_s']:.1f} / {d['final_prec_j2']:.1f} |")
    out["kendall_valid"] = kendall(v1s, v2s)
    out["kendall_yield"] = kendall(y1s, y2s)
    md.append(f"\nKendall tau of the six-model ranking, Sonnet vs judge 2: valid {out['kendall_valid']:.2f}, yield {out['kendall_yield']:.2f}.")
    # language-gate gain (S3 -> S4 precision) pooled over the five new models, under each judge
    new = [r for r in rows if r["arm"] != REF]
    for lab, key in (("Sonnet", "bad"), ("judge 2", "bad2")):
        b = [not r[key] for r in new if r["bank"]]
        f = [not r[key] for r in new if r["final"]]
        out[f"langgate_{lab}"] = dict(s3=100 * np.mean(b), s4=100 * np.mean(f), gain=100 * (np.mean(f) - np.mean(b)))
        md.append(f"Language gate, five new models, {lab}: precision S3 {100 * np.mean(b):.1f}% -> S4 {100 * np.mean(f):.1f}% "
                  f"({100 * (np.mean(f) - np.mean(b)):+.1f} points).")
    pat = defaultdict(dict)
    for a in ORDER:
        for t in sorted({r["t"] for r in rows}):
            sel = [r for r in rows if r["arm"] == a and r["t"] == t]
            if sel:
                pat[a][t] = np.array([len(sel), sum(not r["bad2"] for r in sel), sum((not r["bad2"]) and r["final"] for r in sel)])
    bt = paired_boot(pat, ["valid", "yield"], seed=20261130)
    out["boot_j2"] = bt
    md += ["\nJudge 2, paired-by-template bootstrap vs Qwen3.8-27B (10,000 resamples, seed 20261130, Holm over five):\n",
           "| Generator | Valid diff [95% CI] | p_Holm | Yield diff per 100 [95% CI] | p_Holm |", "|---|---|---|---|---|"]
    for a, v in bt["vs_ref"].items():
        md.append(f"| {a} | {v['valid']['diff']:+.1f} [{v['valid']['ci95'][0]}, {v['valid']['ci95'][1]}] | {v['valid']['p_holm']:.4f} | "
                  f"{v['yield']['diff']:+.1f} [{v['yield']['ci95'][0]}, {v['yield']['ci95'][1]}] | {v['yield']['p_holm']:.4f} |")
    rep["judge2"] = out


def part_repeat(rep, md):
    keys = [tuple(json.loads(l).values()) for l in (J / "keys_sonnet_repeat_round5.jsonl").read_text().splitlines() if l.strip()]
    first = {}
    for f in list(J.glob("judge_sonnet55_blind_v6_*/results.jsonl")) + [J / "judge_sonnet55_blind_v5/results.jsonl"]:
        first.update(load(f))
    second = load(J / "judge_sonnet55_blind_repeat_round5/results.jsonl")
    pairs = [(first[k], second[k]) for k in keys if ok(first.get(k)) and ok(second.get(k))]
    L = [a["level"] for a, _ in pairs]
    v1 = np.array([not bad(a, l) for (a, _), l in zip(pairs, L)])
    v2 = np.array([not bad(b, l) for (_, b), l in zip(pairs, L)])
    l1 = [a["actual_level"] for a, _ in pairs]
    l2 = [b["actual_level"] for _, b in pairs]
    out = dict(n=len(pairs), of=len(keys), valid_first=100 * v1.mean(), valid_second=100 * v2.mean(), agree=100 * (v1 == v2).mean(),
               kappa=kappa(v1, v2), level_agree=100 * np.mean(np.array(l1) == np.array(l2)), level_kappa=kappa_multi(l1, l2),
               flips_valid_to_invalid=int((v1 & ~v2).sum()), flips_invalid_to_valid=int((~v1 & v2).sum()))
    rep["repeat"] = out
    md += ["\n## Sonnet judged twice (consistency)\n",
           f"{out['n']} of {out['of']} items with two verdicts. Valid: first {out['valid_first']:.1f}%, second {out['valid_second']:.1f}%; "
           f"same verdict {out['agree']:.1f}% (kappa {out['kappa']:.2f}; {out['flips_valid_to_invalid']} valid->invalid, "
           f"{out['flips_invalid_to_valid']} invalid->valid). Judged level the same: {out['level_agree']:.1f}% (kappa {out['level_kappa']:.2f})."]


def part_designer(rep, md):
    out = {}
    md += ["\n## Designer-written template examples\n"]
    items = {}
    for f in (ROOT / "exp/fmt/designer_examples").glob("*/*_items.json"):
        for i, it in enumerate(json.loads(f.read_text())["items"]):
            items[("designer_examples", f.parent.name, i)] = it
    for lab, d in (("Sonnet", "judge_sonnet55_blind_designer"), ("judge 2", "judge_gpt61terra_blind_designer")):
        rs = load(J / d / "results.jsonl")
        got = [(k, rs[k]) for k in items if ok(rs.get(k))]
        rej = [(k, r) for k, r in got if bad(r, r["level"])]
        out[lab] = dict(n=len(got), of=len(items), valid=len(got) - len(rej), valid_pct=100 * (len(got) - len(rej)) / max(len(got), 1),
                        content_valid=sum(not (r.get("grounded") is False or r.get("single_answer") is False) for _, r in got),
                        rejections=[dict(item="/".join(map(str, k[1:])), level=r["level"], judged=r["actual_level"],
                                         grounded=r.get("grounded"), single=r.get("single_answer"), note=r.get("note")) for k, r in rej])
        md.append(f"**{lab}**: {out[lab]['valid']} of {out[lab]['n']} valid ({out[lab]['valid_pct']:.0f}%); content-valid (key grounded, one answer) "
                  f"{out[lab]['content_valid']} of {out[lab]['n']}. Rejections:")
        for x in out[lab]["rejections"]:
            md.append(f"- {x['item']}: claimed L{x['level']}, judged L{x['judged']}, grounded {x['grounded']}, one answer {x['single']}: {str(x['note'])[:160]}")
    rep["designer"] = out


def part_run2(rep, md):
    r1 = json.loads((ROOT / "exp/check/v6_rows.json").read_text())
    r2 = json.loads((ROOT / "exp/check/v6r2_rows.json").read_text())
    out = {}

    def agg(rows):
        pat = defaultdict(dict)
        for r in rows:
            v = not r["bad"]
            pat[r["arm"]].setdefault(r["t"], np.zeros(3))
            pat[r["arm"]][r["t"]] += [1, v, v and r["final"]]
        return pat
    p1, p2 = agg(r1), agg(r2)
    md += ["\n## Replication run (run 2) vs run 1\n", "| Generator | Written r1 / r2 | Valid r1 | Valid r2 | r2-r1 [95% CI] | Yield r1 | Yield r2 | r2-r1 [95% CI] |",
           "|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(20261130)
    vals = {}
    for a in ORDER:
        ts = sorted(set(p1[a]) & set(p2[a]))
        A = np.array([p1[a][t] for t in ts])
        Bm = np.array([p2[a][t] for t in ts])
        langs = defaultdict(list)
        for i, t in enumerate(ts):
            langs[t.split("_")[0]].append(i)
        li = [np.array(v) for v in langs.values()]
        dv, dy = [], []
        for _ in range(10000):
            w = np.zeros(len(ts))
            for x in li:
                np.add.at(w, rng.choice(x, len(x)), 1)
            s1, s2 = (A * w[:, None]).sum(0), (Bm * w[:, None]).sum(0)
            dv.append(s2[1] / s2[0] - s1[1] / s1[0])
            dy.append(s2[2] / s2[0] - s1[2] / s1[0])
        s1, s2 = A.sum(0), Bm.sum(0)
        n1 = sum(v[0] for v in p1[a].values())
        n2 = sum(v[0] for v in p2[a].values())
        tot1 = np.sum([v for v in p1[a].values()], 0)
        tot2 = np.sum([v for v in p2[a].values()], 0)
        d = dict(written1=int(n1), written2=int(n2), valid1=100 * tot1[1] / tot1[0], valid2=100 * tot2[1] / tot2[0],
                 yield1=10 * tot1[2] / tot1[0], yield2=10 * tot2[2] / tot2[0],
                 dvalid=100 * (s2[1] / s2[0] - s1[1] / s1[0]), dvalid_ci=[float(100 * x) for x in np.percentile(dv, [2.5, 97.5])],
                 dyield=10 * (s2[2] / s2[0] - s1[2] / s1[0]), dyield_ci=[float(10 * x) for x in np.percentile(dy, [2.5, 97.5])],
                 shared_templates=len(ts))
        out[a] = d
        vals[a] = d
        md.append(f"| {a} | {d['written1']} / {d['written2']} | {d['valid1']:.1f} | {d['valid2']:.1f} | {d['dvalid']:+.1f} [{d['dvalid_ci'][0]:+.1f}, "
                  f"{d['dvalid_ci'][1]:+.1f}] | {d['yield1']:.2f} | {d['yield2']:.2f} | {d['dyield']:+.2f} [{d['dyield_ci'][0]:+.2f}, {d['dyield_ci'][1]:+.2f}] |")
    out["kendall_valid"] = kendall([vals[a]["valid1"] for a in ORDER], [vals[a]["valid2"] for a in ORDER])
    out["kendall_yield"] = kendall([vals[a]["yield1"] for a in ORDER], [vals[a]["yield2"] for a in ORDER])
    md.append(f"\nKendall tau run 1 vs run 2: valid {out['kendall_valid']:.2f}, yield {out['kendall_yield']:.2f} "
              "(differences over the templates both runs share; run 1 without its pilot items).")
    bt = paired_boot(p2, ["valid", "yield"], seed=20261130)
    out["boot_run2"] = bt
    conf = bt["vs_ref"]["Muse Glimmer 30B"]["yield"]
    out["confirmatory"] = dict(conf, test="Muse yield vs Qwen3.8 in run 2, paired by template, two-sided, alpha 0.05, no correction",
                               significant=conf["p"] < 0.05)
    md += ["\nRun 2, paired-by-template bootstrap vs Qwen3.8-27B (seed 20261130):\n",
           "| Generator | Valid r2 | Valid diff [95% CI] | p | p_Holm | Yield/100 diff [95% CI] | p | p_Holm |", "|---|---|---|---|---|---|---|---|"]
    for a, v in bt["vs_ref"].items():
        md.append(f"| {a} | {bt['point'][a][0]} | {v['valid']['diff']:+.1f} [{v['valid']['ci95'][0]}, {v['valid']['ci95'][1]}] | {v['valid']['p']:.4f} | "
                  f"{v['valid']['p_holm']:.4f} | {v['yield']['diff']:+.1f} [{v['yield']['ci95'][0]}, {v['yield']['ci95'][1]}] | {v['yield']['p']:.4f} | {v['yield']['p_holm']:.4f} |")
    md.append(f"\n**Declared confirmatory test** (Muse yield vs Qwen3.8, run 2, unadjusted two-sided p): diff {conf['diff']:+.1f} per 100 written "
              f"[{conf['ci95'][0]}, {conf['ci95'][1]}], p = {conf['p']:.4f} -> {'significant' if conf['p'] < 0.05 else 'not significant'} at 0.05.")
    rep["run2"] = out


def main():
    parts = sys.argv[sys.argv.index("--part") + 1].split(",") if "--part" in sys.argv else ["judge2", "repeat", "designer", "run2"]
    f = ROOT / "exp/check/v6r2_analysis.json"
    rep = json.loads(f.read_text()) if f.exists() else {}
    md = [__doc__.strip()]
    for p in parts:
        {"judge2": part_judge2, "repeat": part_repeat, "designer": part_designer, "run2": part_run2}[p](rep, md)
    f.write_text(json.dumps(rep, indent=1, default=float))
    (ROOT / f"exp/check/v6r2_analysis_{'_'.join(parts)}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
