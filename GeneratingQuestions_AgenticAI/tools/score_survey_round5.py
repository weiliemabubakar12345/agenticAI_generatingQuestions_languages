# damida - 2026-11-30 - new: scoring of Survey 4 (human check of Round 5, tools/make_survey_round5.py); implements the analysis that
# paper_r5/survey4/README.md declares BEFORE any response (analyses 1-6). Written before the first response was read.
# Reading of the export and the statistics are reused from tools/score_survey_round2.py (same form build).
"""
    python3 tools/score_survey_round5.py --key ../paper_r5/survey4/PRIVATE_answer_key.json \
        --responses "<Google Forms export .xlsx/.ods/.csv>" [...] --out ../paper_r5/survey4/PRIVATE_results

Definitions (README, "Analysis declared before data collection"):
  content-valid (human)  the rater chose the key and said exactly one option is correct
  valid (human)          content-valid and the rater's level = claimed level
  content-valid (judge)  key grounded and exactly one defensible answer and not toxic
Groups: stronger (Gemma 4 31B, Muse Glimmer 30B, DeepSeek V4.1 Flash) vs weaker (Granite 4.2 8B, Motif-3).
Primary rater of a set = first complete response (by timestamp); later complete responses = extra raters (agreement only).
Analysis 6 = analyses 1-3 again without EN04 (verbatim copy of a template example).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_survey_round2 as S  # noqa: E402

S.SEED = 20261130            # README: seed 20261130, 10,000 resamples
SETS = ("en", "ja", "ko", "zhs", "zht")
SENS_DROP = ("EN04",)


def rows_of(primary, key):
    rows = []
    for iid, k in key.items():
        if k["set"] not in primary:
            continue
        rt = primary[k["set"]]["ratings"].get(iid)
        if rt:
            rows.append({"id": iid, "set": k["set"], "group": k["group"], "model": k["model"], "banked": k["banked"],
                         "claimed": k["claimed_level"], "k": k, **S.norm(rt, k), "judge_cv": S.judge_content(k),
                         "judge_level": k["judge"].get("level")})
    return rows


def analyse(rows, p, out, tag):
    st = [r for r in rows if r["group"] == "stronger"]
    wk = [r for r in rows if r["group"] == "weaker"]
    o = out.setdefault(tag, {"n": len(rows)})
    # 1. primary
    p(f"\n## 1. Primary: human-valid share, stronger vs weaker group ({tag}; n = {len(rows)})\n")
    for name, f in (("content-valid", lambda r: r["content_valid"]), ("valid incl. level", lambda r: r["valid"])):
        a, b = S.share(st, f), S.share(wk, f)
        lo, hi, pv = S.boot(rows, lambda X: (S.share([r for r in X if r["group"] == "stronger"], f) or 0) -
                            (S.share([r for r in X if r["group"] == "weaker"], f) or 0), lambda r: (r["set"], r["group"]))
        o[f"primary_{name}"] = {"stronger": a, "weaker": b, "diff": a - b, "ci": [lo, hi], "p": pv,
                                "k_stronger": sum(f(r) for r in st), "n_stronger": len(st), "k_weaker": sum(f(r) for r in wk), "n_weaker": len(wk)}
        p(f"- Human {name}: stronger {a:.1f}% ({sum(f(r) for r in st)}/{len(st)}), weaker {b:.1f}% ({sum(f(r) for r in wk)}/{len(wk)}); "
          f"difference {a - b:+.1f} points, 95% CI [{lo:+.1f}, {hi:+.1f}], p = {pv:.4f}")
    js, jw = S.share(st, lambda r: r["judge_cv"]), S.share(wk, lambda r: r["judge_cv"])
    jv = lambda r: r["judge_cv"] and r["judge_level"] == r["claimed"]
    o["judge_same_items"] = {"content_valid": [js, jw], "valid_incl_level": [S.share(st, jv), S.share(wk, jv)]}
    p(f"- Judge on the same items: content-valid stronger {js:.1f}%, weaker {jw:.1f}% (difference {js - jw:+.1f}); "
      f"valid incl. level stronger {S.share(st, jv):.1f}%, weaker {S.share(wk, jv):.1f}%")
    # 2. human vs judge
    p(f"\n## 2. Agreement of the rater with the judge on content validity ({tag})\n")
    h, j = [r["content_valid"] for r in rows], [r["judge_cv"] for r in rows]
    agree = 100 * sum(x == y for x, y in zip(h, j)) / len(h)
    kp = S.kappa(h, j)
    lo, hi, _ = S.boot(rows, lambda X: S.kappa([r["content_valid"] for r in X], [r["judge_cv"] for r in X]), lambda r: r["set"])
    o["human_vs_judge"] = {"agree": agree, "kappa": kp, "ci": [lo, hi], "n": len(rows),
                           "both_valid": sum(x and y for x, y in zip(h, j)), "human_only": sum(x and not y for x, y in zip(h, j)),
                           "judge_only": sum(y and not x for x, y in zip(h, j)), "neither": sum(not x and not y for x, y in zip(h, j))}
    hj = o["human_vs_judge"]
    p(f"- Agreement {agree:.1f}%, Cohen's kappa {S.fmt(kp)} [{S.fmt(lo)}, {S.fmt(hi)}]; both valid {hj['both_valid']}, "
      f"only human {hj['human_only']}, only judge {hj['judge_only']}, neither {hj['neither']}")
    for g, R in (("stronger", st), ("weaker", wk), ("all", rows)):
        JV = [r for r in R if r["judge_cv"]]
        JI = [r for r in R if not r["judge_cv"]]
        o[f"judge_valid_confirmed_{g}"] = {"k": sum(r["content_valid"] for r in JV), "n": len(JV),
                                            "judge_invalid_human_valid": sum(r["content_valid"] for r in JI), "n_judge_invalid": len(JI)}
        p(f"  - {g}: of the judge-valid items the rater calls valid {sum(r['content_valid'] for r in JV)}/{len(JV)}"
          f" ({S.share(JV, lambda r: r['content_valid']) or 0:.1f}%); of the judge-invalid items the rater calls valid "
          f"{sum(r['content_valid'] for r in JI)}/{len(JI)}")
    # 3. levels
    p(f"\n## 3. Levels ({tag})\n")
    for ref, getter in (("claimed level", lambda r: r["claimed"]), ("judge's level", lambda r: r["judge_level"])):
        for g, R in (("all", rows), ("stronger", st), ("weaker", wk)):
            P = [(r["rlevel"], getter(r)) for r in R if r["rlevel"] and getter(r)]
            if not P:
                continue
            ex = 100 * sum(x == y for x, y in P) / len(P)
            w1 = 100 * sum(abs(x - y) <= 1 for x, y in P) / len(P)
            lw = 100 * sum(x < y for x, y in P) / len(P)
            hi_ = 100 * sum(x > y for x, y in P) / len(P)
            q = S.wkappa([x for x, _ in P], [y for _, y in P])
            o[f"level_vs_{ref}_{g}"] = {"n": len(P), "exact": ex, "within1": w1, "rater_lower": lw, "rater_higher": hi_, "wkappa": q}
            p(f"- Rater vs {ref}, {g} (n = {len(P)}): exact {ex:.1f}%, within one {w1:.1f}%, rater lower {lw:.1f}%, "
              f"rater higher {hi_:.1f}%, weighted kappa {S.fmt(q)}")
    P = [(r["claimed"], r["rlevel"]) for r in rows if r["rlevel"]]
    p("\n  Claimed (rows) x rater's level (columns):\n\n  | claimed | L1 | L2 | L3 | L4 |\n  |---|---|---|---|---|")
    c = Counter(P)
    for a in (1, 2, 3, 4):
        p(f"  | L{a} | " + " | ".join(str(c[(a, b)]) for b in (1, 2, 3, 4)) + " |")
    o["level_matrix_claimed_x_rater"] = {f"L{a}": [c[(a, b)] for b in (1, 2, 3, 4)] for a in (1, 2, 3, 4)}


def main():
    ap = __import__("argparse").ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--responses", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    key = json.loads(a.key.read_text(encoding="utf-8"))
    sets = S.parse(S.read_tables(a.responses), key)
    L, out = [], {}
    p = L.append
    p("# Survey 4 (Round 5 generators): scored responses (generated)\n")
    primary = {s: v[0] for s, v in sets.items() if v and v[0]["complete"]}
    p("Responses per set (complete / all): " + ", ".join(f"{s.upper()} {sum(x['complete'] for x in v)}/{len(v)}" for s, v in sorted(sets.items())))
    p("Primary rater (first complete): " + ", ".join(f"{s.upper()} {v['ts']} ({v['profile']})" for s, v in sorted(primary.items())))
    for s, v in sorted(sets.items()):
        inc = [x for x in v if not x["complete"]]
        if inc:
            p(f"- {s.upper()}: {len(inc)} incomplete response(s) not used (items answered: " +
              ", ".join(str(len(x["ratings"])) for x in inc) + ")")
    missing = [s.upper() for s in SETS if s not in primary]
    out["missing_sets"] = missing
    if missing:
        p(f"**No complete response for: {', '.join(missing)}** (left out below).")
    rows = rows_of(primary, key)
    out["n_primary"] = len(rows)
    if not rows:
        print("\n".join(L))
        return
    analyse(rows, p, out, "all items")
    # 4. descriptive
    p("\n## 4. Descriptive (small numbers, no tests)\n")
    p("| Set | n | human content-valid stronger | weaker | judge content-valid stronger | weaker | rater = claimed level |")
    p("|---|---|---|---|---|---|---|")
    f = lambda X, g: f"{sum(g(r) for r in X)}/{len(X)}"
    for s in SETS:
        R = [r for r in rows if r["set"] == s]
        if R:
            s_, w_ = [r for r in R if r["group"] == "stronger"], [r for r in R if r["group"] == "weaker"]
            p(f"| {s.upper()} | {len(R)} | {f(s_, lambda r: r['content_valid'])} | {f(w_, lambda r: r['content_valid'])} | "
              f"{f(s_, lambda r: r['judge_cv'])} | {f(w_, lambda r: r['judge_cv'])} | {f(R, lambda r: r['rlevel'] == r['claimed'])} |")
    p("\n| Model | group | n | human content-valid | human valid incl. level | judge content-valid | rater = claimed level |")
    p("|---|---|---|---|---|---|---|")
    for m in sorted({r["model"] for r in rows}, key=lambda m: (rows[[r["model"] for r in rows].index(m)]["group"] != "stronger", m)):
        R = [r for r in rows if r["model"] == m]
        p(f"| {m} | {R[0]['group']} | {len(R)} | {f(R, lambda r: r['content_valid'])} | {f(R, lambda r: r['valid'])} | "
          f"{f(R, lambda r: r['judge_cv'])} | {f(R, lambda r: r['rlevel'] == r['claimed'])} |")
    p("\n| Validator | group | n | human content-valid | judge content-valid |")
    p("|---|---|---|---|---|")
    for bk in (True, False):
        for g in ("stronger", "weaker"):
            R = [r for r in rows if r["banked"] is bk and r["group"] == g]
            if R:
                p(f"| {'banked' if bk else 'not banked'} | {g} | {len(R)} | {f(R, lambda r: r['content_valid'])} | {f(R, lambda r: r['judge_cv'])} |")
    # 5. between raters
    p("\n## 5. Agreement between raters (only sets with a second complete response)\n")
    pairs = []
    for s, resp in sets.items():
        if s not in primary:
            continue
        for extra in [x for x in resp[1:] if x["complete"]]:
            for iid, k in key.items():
                if k["set"] == s and iid in extra["ratings"] and iid in primary[s]["ratings"]:
                    pairs.append((S.norm(primary[s]["ratings"][iid], k), S.norm(extra["ratings"][iid], k)))
    if pairs:
        cv1, cv2 = [x["content_valid"] for x, _ in pairs], [y["content_valid"] for _, y in pairs]
        out["between_raters"] = {"n": len(pairs), "agree_validity": 100 * sum(x == y for x, y in zip(cv1, cv2)) / len(pairs),
                                 "kappa_validity": S.kappa(cv1, cv2),
                                 "agree_level": 100 * sum(x["rlevel"] == y["rlevel"] for x, y in pairs) / len(pairs),
                                 "wkappa_level": S.wkappa([x["rlevel"] for x, _ in pairs], [y["rlevel"] for _, y in pairs])}
        br = out["between_raters"]
        p(f"- {len(pairs)} items rated twice: validity agreement {br['agree_validity']:.0f}%, kappa {S.fmt(br['kappa_validity'])}; "
          f"same level {br['agree_level']:.0f}%, weighted kappa {S.fmt(br['wkappa_level'])}")
    else:
        p("- No set has a second complete response.")
    # 6. sensitivity
    p(f"\n# 6. Sensitivity: analyses 1-3 without {', '.join(SENS_DROP)}")
    analyse([r for r in rows if r["id"] not in SENS_DROP], p, out, "without EN04")
    out["per_item"] = [{k: v for k, v in r.items() if k != "k"} for r in rows]
    Path(str(a.out) + ".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    Path(str(a.out) + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
