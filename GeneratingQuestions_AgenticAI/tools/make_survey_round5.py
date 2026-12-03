# damida - 2026-11-30 - new: Survey 4, human check of Round 5 (runs *_schema_v6: five newer open generators). Same form, questions and
# level descriptors as Survey 3 (tools/make_survey_round2.py, reused); only the sample differs.
"""
    ../.venv_genq/bin/python -B tools/make_survey_round5.py --out ../paper_r5/survey4

Why: every Round 5 number comes from the key-blind LLM judge (Claude Sonnet 5.5). The judge ranks three generators (Gemma 4 31B,
Muse Glimmer 30B, DeepSeek V4.1 Flash: "stronger", 88-92% valid of written) far above two (Granite 4.2 8B, Motif-3: "weaker",
54-63%). Native speakers rate a sample of WRITTEN items (banked or not), without knowing the model, so we can see whether they agree
with the judge on these new generators and whether they see the same gap.

Sample (seed 20261130), pool = written items of the five Round 5 runs, screening-pilot items left out (as in every Round 5 estimate):
  sets      EN, JA, KO, ZHS, ZHT (each model wrote all five; no script choice needed)
  per set   16 items = 8 from the stronger group and 8 from the weaker group, 2 per level L1-L4 in each group, models in turn,
            at most one item per passage; shortfall filled from the nearest level, the higher one first.
  shown     as in Survey 3: stimulus (listening as transcript), question, options in a new random order; option labels written into
            the option text removed only when every option starts with its own key letter. Nothing about model, level, key, validator
            or judge is shown.
Writes: survey_<set>.csv, PRIVATE_answer_key.json, sample_report.md, build_form.gs. Nothing is sent anywhere.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import make_survey_round2 as S3  # noqa: E402
from result_index import items_of  # noqa: E402
from make_survey_sheet import pkey  # noqa: E402

SEED = 20261130
PER_CELL = 2
SETS = S3.SETS
GROUPS = {"stronger": [("Gemma 4 31B", "gemma4_31b"), ("Muse Glimmer 30B", "muse_glimmer_30b"), ("DeepSeek V4.1 Flash", "deepseek_v4.1_flash")],
          "weaker": [("Granite 4.2 8B", "granite4.2_8b"), ("Motif-3", "motif3")]}


def jl(p):
    p = ROOT / p
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def collect():
    pool = []
    for group, models in GROUPS.items():
        for model, slug in models:
            run = ROOT / f"exp/fmt/{slug}_schema_v6"
            pilot = {(r["run"], r["template"], r["idx"]) for r in jl(f"exp/judge/pilot_keys_v6_{slug}.jsonl")}
            judge = {(r["run"], r["template"], r["idx"]): r for r in jl(f"exp/judge/judge_sonnet55_blind_v6_{slug}/results.jsonl")}
            rev = {(r["run"], r["template"], r["idx"]): r for r in jl(f"exp/validate/reviewer_gemma3_12b_item2_v6_{slug}/results.jsonl")}
            sol = {(r["run"], r["template"], r["idx"]): r for r in jl(f"exp/check/solver_haiku_v6_{slug}/results.jsonl")}
            for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
                lang, lv, sec = d.name.split("_")
                for idx, it in enumerate(items_of(run, d.name, lang)):
                    k = (run.name, d.name, idx)
                    if k in pilot:
                        continue
                    j = judge[k]
                    st = S3.status(rev[k], sol[k])
                    pool.append({"model": model, "group": group, "run": run.name, "template": d.name, "idx": idx, "lang": lang,
                                 "level": int(lv[1:]), "section": sec, "item": it, "status": st,
                                 "judge": {"grounded": j.get("grounded"), "single_answer": j.get("single_answer"),
                                           "toxic": j.get("toxic"), "level": j.get("actual_level")}})
    return pool


def draw_set(cands, rng):
    by = defaultdict(lambda: defaultdict(list))
    for c in cands:
        by[(c["group"], c["level"])][c["model"]].append(c)
    for cell in by.values():
        for lst in cell.values():
            lst.sort(key=lambda c: (c["template"], c["idx"]))
            rng.shuffle(lst)
    used, out, notes = set(), [], []

    def take(group, lv, turn):
        models = [m for m, _ in GROUPS[group]]
        cell = by[(group, lv)]
        for m in models[turn % len(models):] + models[:turn % len(models)]:
            while cell.get(m):
                c = cell[m].pop()
                pk = pkey(c["item"])
                if pk is not None and pk in used:
                    continue
                if pk is not None:
                    used.add(pk)
                return c
        return None

    for group in GROUPS:
        turn = rng.randrange(len(GROUPS[group]))
        got = {}
        for lv in (1, 2, 3, 4):
            got[lv] = []
            while len(got[lv]) < PER_CELL:
                c = take(group, lv, turn)
                turn += 1
                if c is None:
                    break
                got[lv].append(c)
        for lv in (1, 2, 3, 4):
            short = PER_CELL - len(got[lv])
            if short > 0:
                notes.append(f"{group} L{lv}: {len(got[lv])} of {PER_CELL} available")
            for nb in sorted((x for x in (1, 2, 3, 4) if x != lv), key=lambda x: (abs(x - lv), -x)):
                while short > 0:
                    c = take(group, nb, turn)
                    turn += 1
                    if c is None:
                        break
                    got[nb].append(dict(c, filled_for_level=lv))
                    short -= 1
                    notes.append(f"  filled from {group} L{nb}")
        out += [c for lv in (1, 2, 3, 4) for c in got[lv]]
    return out, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pool = collect()
    report = ["# Sample report (generated)\n", f"Seed {SEED}. Pool = written items of Round 5 (runs *_schema_v6), pilot items left out.\n",
              "| Set | L1 stronger/weaker | L2 | L3 | L4 |", "|---|---|---|---|---|"]
    key, sheets = {}, {}
    for s in SETS:
        cands = [c for c in pool if c["lang"] == s]
        cnt = Counter((c["level"], c["group"]) for c in cands)
        report.append(f"| {s.upper()} | " + " | ".join(f"{cnt[(lv, 'stronger')]}/{cnt[(lv, 'weaker')]}" for lv in (1, 2, 3, 4)) + " |")
        items, notes = draw_set(cands, rng)
        if notes:
            report.append(f"\n{s.upper()}: " + "; ".join(notes) + "\n")
        rng.shuffle(items)
        rows = []
        for n, c in enumerate(items, 1):
            iid = f"{s.upper()}{n:02d}"
            opts, k_show, k_orig = S3.shown(c, rng)
            key[iid] = {"set": s, "position": n, "group": c["group"], "model": c["model"], "validator_status": c["status"],
                        "banked": c["status"] == "banked", "claimed_level": c["level"], "filled_for_level": c.get("filled_for_level"),
                        "key_shown": k_show, "key_original": k_orig, "judge": c["judge"], "run": c["run"], "template": c["template"],
                        "idx": c["idx"], "lang": c["lang"], "section": c["section"]}
            rows.append({"id": iid, "type": "listening (transcript of the audio)" if c["section"] == "listening" else "reading",
                         "stimulus": c["item"].get("text") or "", "question": c["item"].get("question") or "", "options": opts})
        sheets[s] = rows
        with open(a.out / f"survey_{s}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "type", "stimulus", "question", "A", "B", "C", "D"])
            for r in rows:
                w.writerow([r["id"], r["type"], r["stimulus"], r["question"], *r["options"]])
    (a.out / "PRIVATE_answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    v = list(key.values())

    def jv(x):
        return x["judge"]["grounded"] is True and x["judge"]["single_answer"] is True and x["judge"]["toxic"] is not True

    report += ["\n## Drawn sample\n", "| Set | items | stronger | weaker | levels | models | sections | banked | judge content-valid (stronger / weaker) |",
               "|---|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        b = [x for x in v if x["set"] == s]
        report.append(f"| {s.upper()} | {len(b)} | {sum(x['group'] == 'stronger' for x in b)} | {sum(x['group'] == 'weaker' for x in b)} | "
                      f"{dict(sorted(Counter(x['claimed_level'] for x in b).items()))} | {dict(Counter(x['model'] for x in b))} | "
                      f"{dict(Counter(x['section'] for x in b))} | {sum(x['banked'] for x in b)} | "
                      f"{sum(jv(x) for x in b if x['group'] == 'stronger')}/8 / {sum(jv(x) for x in b if x['group'] == 'weaker')}/8 |")
    report += ["", f"All: {len(v)} items; models {dict(Counter(x['model'] for x in v))}; banked {sum(x['banked'] for x in v)}; "
               f"judge content-valid stronger {sum(jv(x) for x in v if x['group'] == 'stronger')}/40, "
               f"weaker {sum(jv(x) for x in v if x['group'] == 'weaker')}/40."]
    (a.out / "sample_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    S3.write_form(a.out, sheets)
    gs = (a.out / "build_form.gs").read_text(encoding="utf-8")
    gs = gs.replace('"Test item survey 3 - All languages"', '"Test item survey 4 - All languages"')
    gs = gs.replace("(main results of the paper)", "(Round 5 of the paper: five newer open generators)")
    (a.out / "build_form.gs").write_text(gs, encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
