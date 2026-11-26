# damida - 2026-11-26 - new: scoring of the survey of the main results (tools/make_survey_round2.py); implements the analysis that
# paper_draft/survey_r2/README.md declares BEFORE any response. Standard library only.
# damida - 2026-11-26 - edit: several export files (--responses a b ...), timestamps of all formats normalised to ISO so the order of responses is right
# damida - 2026-11-26 - edit: short form (3 questions per item; no 'enough information' and 'language errors' questions, no repeats, no overlap)
"""
    python3 tools/score_survey_round2.py --key ../paper_draft/survey_r2/PRIVATE_answer_key.json \
        --responses "<Google Forms export .xlsx, .ods or .csv>" ["<second export of the same form>" ...] --out ../paper_draft/survey_r2/PRIVATE_results

Definitions (see README.md, "Analysis declared before data collection"):
  content-valid (human)  the rater chose the key and said exactly one option is correct
  valid (human)          content-valid and the rater's level = claimed level
  content-valid (judge)  judge: key grounded and exactly one defensible answer, not toxic (the judge's "valid" of the paper adds the level)
Primary rater of a set = the first complete response for that set (by timestamp); later responses for the same set (also from another export file) count as extra
raters (agreement only). Primary analysis = base items rated by the primary rater of their own set (no repeats, no overlap copies).
Writes <out>.md (report) and <out>.json (numbers). Prints the report.
"""
import argparse
import csv
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from pathlib import Path

B, SEED = 10_000, 20261126
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SETQ = "Which language or script would you like to review?"
NAMES = {"English": "en", "Japanese": "ja", "Korean": "ko", "Chinese - Simplified (简体)": "zhs", "Chinese - Traditional (繁體)": "zht"}
NAME_WORD = {"en": "English", "ja": "Japanese", "ko": "Korean"}
FIELDS = {"Your answer": "answer", "How many options are correct?": "n_correct", "Which level does this item fit best?": "level"}


# ---------- reading the export ----------
def _col(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path):
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for r in sheet.find("m:sheetData", NS):
        row = {}
        for c in r:
            v, t = c.find("m:v", NS), c.get("t")
            if t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter("{%s}t" % NS["m"]))
            elif v is None:
                continue
            elif t == "s":
                val = ss[int(v.text)]
            else:
                val = v.text
            row[_col(c.get("r"))] = val
        rows.append(row)
    width = max(max(r) for r in rows if r) + 1
    return [[r.get(i, "") for i in range(width)] for r in rows]


def read_ods(path):
    """First sheet of an OpenDocument spreadsheet (Google Forms / Sheets export as .ods). Dates are kept as ISO text (sortable)."""
    T = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
    O = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    X = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
    root = ET.fromstring(zipfile.ZipFile(path).read("content.xml"))
    sheet = next(root.iter(f"{{{T}}}table"))
    rows = []
    for r in sheet.iter(f"{{{T}}}table-row"):
        row = []
        for c in r:
            if c.tag not in (f"{{{T}}}table-cell", f"{{{T}}}covered-table-cell"):
                continue
            n = int(c.get(f"{{{T}}}number-columns-repeated", "1"))
            val = c.get(f"{{{O}}}date-value") or "\n".join("".join(p.itertext()) for p in c.findall(f"{{{X}}}p"))
            row += [val] * min(n, 2000)
        while row and row[-1] == "":
            row.pop()
        rep_rows = int(r.get(f"{{{T}}}number-rows-repeated", "1"))
        if not row:
            continue
        rows += [row] * min(rep_rows, 1)
    width = max(len(r) for r in rows)
    return [r + [""] * (width - len(r)) for r in rows]


def read_table(path):
    if str(path).lower().endswith(".xlsx"):
        return read_xlsx(path)
    if str(path).lower().endswith(".ods"):
        return read_ods(path)
    return list(csv.reader(open(path, encoding="utf-8-sig")))


def iso_ts(ts):
    """Timestamp of any export as sortable ISO text: xlsx serial day number, Google Forms text 'MM/DD/YYYY HH:MM:SS', or ISO (ods)."""
    ts = str(ts).strip()
    try:
        return (datetime(1899, 12, 30) + timedelta(days=float(ts))).strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError:
        pass
    for fmt in ("%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt).strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            pass
    return ts[:19]


def read_tables(paths):
    """Rows of several exports of the same form as one table; every file must have the header of the first."""
    tables = [read_table(p) for p in paths]
    head = [h.strip() for h in tables[0][0]]
    rows = list(tables[0][1:])
    for p, t in zip(paths[1:], tables[1:]):
        if [h.strip() for h in t[0]] != head:
            raise SystemExit(f"{p}: the columns differ from those of {paths[0]}; the files are not exports of the same form")
        rows += t[1:]
    return [tables[0][0]] + rows


def parse(table, key):
    head, rows = table[0], table[1:]
    col = {h.strip(): i for i, h in enumerate(head)}
    sets = defaultdict(list)            # set -> list of (timestamp, ratings{id: {...}}, profile)
    for r in rows:
        if not any(x.strip() for x in r):
            continue
        s = NAMES.get(r[col[SETQ]].strip())
        if s is None:
            continue
        tag = s.upper()
        ratings = {}
        for h, i in col.items():
            m = re.match(rf"^{tag} Item (\d+) - (.+?)(?: \(the level.*\))?$", h)
            if not m or not str(r[i]).strip():
                continue
            field = FIELDS.get(m.group(2).strip())
            if field:
                ratings.setdefault(f"{tag}{int(m.group(1)):02d}", {})[field] = str(r[i]).strip()
        ts_key = iso_ts(r[col["Timestamp"]]) if "Timestamp" in col else ""
        pq = f"{tag} - How would you describe your {'Chinese' if s.startswith('zh') else NAME_WORD[s]}?"
        prof = r[col[pq]] if pq in col else ""
        complete = all(len(ratings.get(i, {})) == len(FIELDS) for i, v in key.items() if v["set"] == s)
        sets[s].append({"ts": ts_key, "ratings": ratings, "profile": prof, "complete": complete})
    for s in sets:
        sets[s].sort(key=lambda x: (not x["complete"], x["ts"]))
    return sets


def norm(rt, k):
    """One rating -> booleans/ints."""
    ans = rt.get("answer", "")[:1].upper()
    lv = re.match(r"L(\d)", rt.get("level", ""))
    out = {"answer": ans, "key_chosen": ans == k["key_shown"], "one": rt.get("n_correct") == "Exactly one",
           "rlevel": int(lv.group(1)) if lv else None}
    out["content_valid"] = out["key_chosen"] and out["one"]
    out["valid"] = out["content_valid"] and out["rlevel"] == k["claimed_level"]
    return out


def judge_content(k):
    j = k["judge"]
    return j["grounded"] is True and j["single_answer"] is True and j.get("toxic") is not True


# ---------- statistics ----------
def kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def wkappa(a, b, k=4):
    """Quadratic weighted kappa for levels 1..k."""
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    n = len(pairs)
    if n == 0:
        return None
    w = lambda i, j: (i - j) ** 2 / (k - 1) ** 2
    obs = sum(w(x, y) for x, y in pairs) / n
    ma, mb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    exp = sum(ma[i] * mb[j] * w(i, j) for i in range(1, k + 1) for j in range(1, k + 1)) / n ** 2
    return None if exp == 0 else 1 - obs / exp


def boot(rows, stat, strata):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for r in rows:
        groups[strata(r)].append(r)
    vals = []
    for _ in range(B):
        sample = [rng.choice(g) for g in groups.values() for _ in g]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals:
        return None, None, None
    lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
    p = 2 * min(sum(v <= 0 for v in vals), sum(v >= 0 for v in vals)) / len(vals)
    return lo, hi, max(min(p, 1.0), 1 / len(vals))


def fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


def share(rows, f):
    return 100 * sum(f(r) for r in rows) / len(rows) if rows else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--responses", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    key = json.loads(a.key.read_text(encoding="utf-8"))
    sets = parse(read_tables(a.responses), key)
    L, out = [], {}

    def p(x=""):
        L.append(x)

    p("# Survey of the main results: scored responses (generated)\n")
    primary = {s: v[0] for s, v in sets.items() if v and v[0]["complete"]}
    p("Responses per set (complete / all): " + ", ".join(f"{s.upper()} {sum(x['complete'] for x in v)}/{len(v)}" for s, v in sorted(sets.items())))
    p("Self-description of the primary raters: " + ", ".join(f"{s.upper()}: {v['profile']}" for s, v in sorted(primary.items())))
    missing = [s.upper() for s in ("en", "ja", "ko", "zhs", "zht") if s not in primary]
    if missing:
        p(f"**No complete response yet for: {', '.join(missing)}** (left out below).")
    # primary rows
    rows = []
    for iid, k in key.items():
        if k["role"] != "base" or k["set"] not in primary:
            continue
        rt = primary[k["set"]]["ratings"].get(iid)
        if rt:
            rows.append({"id": iid, "set": k["set"], "group": k["group"], "claimed": k["claimed_level"], "k": k, **norm(rt, k),
                         "judge_cv": judge_content(k), "judge_level": k["judge"]["level"]})
    out["n_primary"] = len(rows)
    if not rows:
        print("\n".join(L))
        return
    bank = [r for r in rows if r["group"] == "banked"]
    drop = [r for r in rows if r["group"] == "dropped"]
    # 1. primary
    p("\n## 1. Primary: do the banked items have more human-valid items than the dropped items?\n")
    for name, f in (("content-valid", lambda r: r["content_valid"]), ("valid incl. level", lambda r: r["valid"])):
        sb, sd = share(bank, f), share(drop, f)
        lo, hi, pv = boot(rows, lambda S: (share([r for r in S if r["group"] == "banked"], f) or 0) -
                          (share([r for r in S if r["group"] == "dropped"], f) or 0), lambda r: (r["set"], r["group"]))
        out[f"primary_{name}"] = {"banked": sb, "dropped": sd, "diff": sb - sd, "ci": [lo, hi], "p": pv, "n_banked": len(bank), "n_dropped": len(drop)}
        p(f"- Human {name}: banked {sb:.1f}% ({sum(f(r) for r in bank)}/{len(bank)}), dropped {sd:.1f}% ({sum(f(r) for r in drop)}/{len(drop)}); "
          f"difference {sb - sd:+.1f} points, 95% CI [{lo:+.1f}, {hi:+.1f}], p = {pv:.4f}")
    jb, jd = share(bank, lambda r: r["judge_cv"]), share(drop, lambda r: r["judge_cv"])
    p(f"- For comparison, the judge's content-valid share on the same items: banked {jb:.1f}%, dropped {jd:.1f}%")
    # 2. human vs judge
    p("\n## 2. Agreement of the rater with the judge (base items)\n")
    h, j = [r["content_valid"] for r in rows], [r["judge_cv"] for r in rows]
    agree = 100 * sum(x == y for x, y in zip(h, j)) / len(h)
    kp = kappa(h, j)
    lo, hi, _ = boot(rows, lambda S: kappa([r["content_valid"] for r in S], [r["judge_cv"] for r in S]), lambda r: r["set"])
    out["human_vs_judge"] = {"agree": agree, "kappa": kp, "ci": [lo, hi], "n": len(rows),
                             "both_valid": sum(x and y for x, y in zip(h, j)), "human_only": sum(x and not y for x, y in zip(h, j)),
                             "judge_only": sum(y and not x for x, y in zip(h, j)), "neither": sum(not x and not y for x, y in zip(h, j))}
    p(f"- Content validity: agreement {agree:.1f}%, Cohen's kappa {fmt(kp)} [{fmt(lo)}, {fmt(hi)}] (n = {len(rows)}); "
      f"both valid {out['human_vs_judge']['both_valid']}, only human {out['human_vs_judge']['human_only']}, "
      f"only judge {out['human_vs_judge']['judge_only']}, neither {out['human_vs_judge']['neither']}")
    # 3. levels
    p("\n## 3. Levels (rater's level, chosen from the framework descriptors)\n")
    for ref, getter in (("claimed level", lambda r: r["claimed"]), ("judge's level", lambda r: r["judge_level"])):
        P = [(r["rlevel"], getter(r)) for r in rows if r["rlevel"] and getter(r)]
        exact = 100 * sum(x == y for x, y in P) / len(P)
        within = 100 * sum(abs(x - y) <= 1 for x, y in P) / len(P)
        below = 100 * sum(x < y for x, y in P) / len(P)
        wk = wkappa([x for x, _ in P], [y for _, y in P])
        out[f"level_vs_{ref}"] = {"n": len(P), "exact": exact, "within1": within, "rater_lower": below, "wkappa": wk}
        p(f"- Rater vs {ref} (n = {len(P)}): exact {exact:.1f}%, within one level {within:.1f}%, rater lower {below:.1f}%, "
          f"quadratic weighted kappa {fmt(wk)}")
    for grp in ("banked", "dropped"):
        P = [(r["rlevel"], r["claimed"]) for r in rows if r["group"] == grp and r["rlevel"]]
        p(f"  - {grp}: rater = claimed level {100 * sum(x == y for x, y in P) / len(P):.1f}% (n = {len(P)})")
    # 4. consistency and agreement between raters
    p("\n## 4. Agreement between raters (only where a set has a second complete response)\n")
    same_cv, same_ans, same_lv, n_rep = 0, 0, 0, 0
    for iid, k in key.items():
        if k["role"] != "repeat" or k["set"] not in primary:
            continue
        rr = primary[k["set"]]["ratings"]
        if iid in rr and k["repeat_of"] in rr:
            x, y = norm(rr[iid], k), norm(rr[k["repeat_of"]], key[k["repeat_of"]])
            n_rep += 1
            same_cv += x["content_valid"] == y["content_valid"]
            same_ans += x["key_chosen"] == y["key_chosen"]
            same_lv += x["rlevel"] == y["rlevel"]
    if n_rep:
        out["repeats"] = {"n": n_rep, "same_validity": 100 * same_cv / n_rep, "same_key_choice": 100 * same_ans / n_rep, "same_level": 100 * same_lv / n_rep}
        p(f"- Repeated items ({n_rep} pairs): same validity verdict {100 * same_cv / n_rep:.0f}%, same choice of the key {100 * same_ans / n_rep:.0f}%, "
          f"same level {100 * same_lv / n_rep:.0f}%")
    pairs = []                                   # (home rating, other rating) on the Chinese overlap items, plus extra raters of any set
    for iid, k in key.items():
        if k["role"] == "overlap" and k["set"] in primary and k["home_set"] in primary:
            home_id = next((i for i, v in key.items() if v["set"] == k["home_set"] and v["role"] == "base" and
                            (v["run"], v["template"], v["idx"]) == (k["run"], k["template"], k["idx"])), None)
            a1, a2 = primary[k["home_set"]]["ratings"].get(home_id), primary[k["set"]]["ratings"].get(iid)
            if a1 and a2:
                pairs.append((norm(a1, key[home_id]), norm(a2, k)))
    for s, resp in sets.items():
        for extra in [x for x in resp[1:] if x["complete"]]:
            for iid, k in key.items():
                if k["set"] == s and k["role"] != "repeat" and iid in extra["ratings"] and iid in primary[s]["ratings"]:
                    pairs.append((norm(primary[s]["ratings"][iid], k), norm(extra["ratings"][iid], k)))
    if pairs:
        cv1, cv2 = [x["content_valid"] for x, _ in pairs], [y["content_valid"] for _, y in pairs]
        out["between_raters"] = {"n": len(pairs), "agree_validity": 100 * sum(x == y for x, y in zip(cv1, cv2)) / len(pairs),
                                 "kappa_validity": kappa(cv1, cv2), "agree_level": 100 * sum(x["rlevel"] == y["rlevel"] for x, y in pairs) / len(pairs),
                                 "wkappa_level": wkappa([x["rlevel"] for x, _ in pairs], [y["rlevel"] for _, y in pairs])}
        br = out["between_raters"]
        p(f"- Two raters on the same items ({len(pairs)}): validity agreement {br['agree_validity']:.0f}%, kappa {fmt(br['kappa_validity'])}; "
          f"same level {br['agree_level']:.0f}%, weighted kappa {fmt(br['wkappa_level'])}")
    # 5. descriptive
    p("\n## 5. Descriptive (per set; small numbers)\n")
    p("| Set | n | human content-valid banked | dropped | judge content-valid banked | dropped | rater = claimed level |")
    p("|---|---|---|---|---|---|---|")
    for s in ("en", "ja", "ko", "zhs", "zht"):
        R = [r for r in rows if r["set"] == s]
        if not R:
            continue
        b_, d_ = [r for r in R if r["group"] == "banked"], [r for r in R if r["group"] == "dropped"]
        f = lambda X, g: f"{sum(g(r) for r in X)}/{len(X)}"
        p(f"| {s.upper()} | {len(R)} | {f(b_, lambda r: r['content_valid'])} | {f(d_, lambda r: r['content_valid'])} | "
          f"{f(b_, lambda r: r['judge_cv'])} | {f(d_, lambda r: r['judge_cv'])} | {f(R, lambda r: r['rlevel'] == r['claimed'])} |")
    p("\nDropped items by validator outcome, human content-valid: " + ", ".join(
        f"{st} {sum(r['content_valid'] for r in drop if r['k']['validator_status'] == st)}/{sum(r['k']['validator_status'] == st for r in drop)}"
        for st in sorted({r['k']['validator_status'] for r in drop})))
    out["per_item"] = [{k: v for k, v in r.items() if k != "k"} for r in rows]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(a.out) + ".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    Path(str(a.out) + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
