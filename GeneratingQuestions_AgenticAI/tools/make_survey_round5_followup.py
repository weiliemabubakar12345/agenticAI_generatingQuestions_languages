# damida - 2026-12-01 - new: Survey 5, follow-up of Survey 4 (paper_r5). Closes two gaps of the native-speaker check:
# (1) the reference generator Qwen3.8-27B was not in Survey 4, so its comparison with the new generators rested on the judges only;
# (2) no human rated the distractors or factual accuracy. Reuses the form code of Survey 3/4 (tools/make_survey_round2.py).
"""
    python3 tools/make_survey_round5_followup.py --out ../paper_r5/survey5

Per set (EN, JA, KO, ZHS, ZHT) 16 items, shown in a random order (seed 20261201):
  A  8 NEW items of Qwen3.8-27B (data_release/round4.jsonl: all its written items, no pilot), 2 per level L1-L4, sections in turn,
     at most one item per passage. Questions: the three of Survey 4 (answer; how many options are correct; level) + Q4 + Q5.
  B  the 8 items of the stronger group (Gemma, Muse, DeepSeek) of the same set in Survey 4, shown exactly as in Survey 4 (same text and
     option order). Questions: Q4 + Q5 only (they were already answered and levelled in Survey 4).
  Q4 "How plausible are the wrong options?"  All plausible / Some plausible / None plausible (obviously wrong) / Cannot judge
  Q5 "Does the text, question or any option state something factually wrong or misleading?"
     No / Yes, a minor inaccuracy / Yes, a clear factual error / Not applicable (no factual content)
Nothing about model, level, key, validator or judge is shown. Writes survey_<set>.csv, PRIVATE_answer_key.json, sample_report.md,
build_form.gs. Nothing is sent anywhere.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import make_survey_round2 as S3  # noqa: E402
from make_survey_sheet import pkey  # noqa: E402

SEED = 20261201
SETS = S3.SETS
S4 = ROOT.parent / "paper_r5/survey4"
Q4 = ["All plausible", "Some plausible", "None plausible (obviously wrong)", "Cannot judge"]
Q5 = ["No", "Yes, a minor inaccuracy", "Yes, a clear factual error", "Not applicable (no factual content)"]


def qwen_pool():
    pool = []
    for line in (ROOT / "data_release/round4.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["model"] != "Qwen3.8-27B":
            continue
        j = r["judge"]
        pool.append({"model": r["model"], "group": "reference", "run": r["run"], "template": r["template"], "idx": int(r["idx"]),
                     "lang": r["template"].split("_")[0], "level": int(r["level"]), "section": r["section"], "item": r["item"],
                     "banked": bool(r["banked_final"]), "judge": {"grounded": j.get("grounded"), "single_answer": j.get("single_answer"),
                                                                  "toxic": j.get("toxic"), "level": j.get("actual_level")}})
    return pool


def draw(cands, rng):
    by = defaultdict(lambda: defaultdict(list))
    for c in cands:
        by[c["level"]][c["section"]].append(c)
    for d in by.values():
        for lst in d.values():
            lst.sort(key=lambda c: (c["template"], c["idx"]))
            rng.shuffle(lst)
    used, out = set(), []
    for lv in (1, 2, 3, 4):
        secs = ["reading", "listening"]
        rng.shuffle(secs)
        got = 0
        for sec in secs * 4:
            if got == 2:
                break
            while by[lv][sec]:
                c = by[lv][sec].pop()
                pk = pkey(c["item"])
                if pk is not None and pk in used:
                    continue
                if pk is not None:
                    used.add(pk)
                out.append(c)
                got += 1
                break
        assert got == 2, (cands[0]["lang"], lv)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pool = qwen_pool()
    key4 = json.loads((S4 / "PRIVATE_answer_key.json").read_text(encoding="utf-8"))
    key, sheets, report = {}, {}, ["# Survey 5 sample report (generated)\n", f"Seed {SEED}. Part A: Qwen3.8-27B (round4.jsonl); part B: "
                                                                            "stronger-group items of Survey 4, shown as there.\n"]
    for s in SETS:
        A = draw([c for c in pool if c["lang"] == s], rng)
        rows4 = {r["id"]: r for r in csv.DictReader(open(S4 / f"survey_{s}.csv", encoding="utf-8-sig"))}
        B = [iid for iid, k in key4.items() if k["set"] == s and k["group"] == "stronger"]
        assert len(B) == 8, (s, len(B))
        entries = [("A", c) for c in A] + [("B", iid) for iid in B]
        rng.shuffle(entries)
        rows = []
        for n, (part, x) in enumerate(entries, 1):
            iid = f"{s.upper()}{n:02d}"
            if part == "A":
                opts, k_show, k_orig = S3.shown(x, rng)
                key[iid] = {"set": s, "position": n, "part": "A", "group": "reference", "model": x["model"], "banked": x["banked"],
                            "claimed_level": x["level"], "key_shown": k_show, "key_original": k_orig, "judge": x["judge"], "run": x["run"],
                            "template": x["template"], "idx": x["idx"], "lang": x["lang"], "section": x["section"]}
                rows.append({"id": iid, "full": True, "type": "listening (transcript of the audio)" if x["section"] == "listening" else "reading",
                             "stimulus": x["item"].get("text") or "", "question": x["item"].get("question") or "", "options": opts})
            else:
                k4, r4 = key4[x], rows4[x]
                key[iid] = {"set": s, "position": n, "part": "B", "survey4_item": x, **{f: k4[f] for f in (
                    "group", "model", "banked", "claimed_level", "key_shown", "key_original", "judge", "run", "template", "idx", "lang",
                    "section")}}
                rows.append({"id": iid, "full": False, "type": r4["type"], "stimulus": r4["stimulus"], "question": r4["question"],
                             "options": [r4[c] for c in "ABCD" if r4.get(c, "") != ""]})
        sheets[s] = rows
        with open(a.out / f"survey_{s}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "part", "type", "stimulus", "question", "A", "B", "C", "D"])
            for r in rows:
                w.writerow([r["id"], "A (full)" if r["full"] else "B (Q4, Q5 only)", r["type"], r["stimulus"], r["question"], *r["options"]])
        jv = lambda k: k["judge"]["grounded"] is True and k["judge"]["single_answer"] is True and k["judge"]["toxic"] is not True
        ks = [v for v in key.values() if v["set"] == s]
        report.append(f"- {s.upper()}: part A Qwen levels {dict(sorted(Counter(v['claimed_level'] for v in ks if v['part'] == 'A').items()))}, "
                      f"sections {dict(Counter(v['section'] for v in ks if v['part'] == 'A'))}, judge content-valid "
                      f"{sum(jv(v) for v in ks if v['part'] == 'A')}/8, banked {sum(v['banked'] for v in ks if v['part'] == 'A')}/8; "
                      f"part B {sum(v['part'] == 'B' for v in ks)} items of Survey 4")
    (a.out / "PRIVATE_answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out / "sample_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_form(a.out, sheets)
    print("\n".join(report))


def write_form(out, sheets):
    gs = S3.APPS_SCRIPT
    old_item = gs[gs.index("function addItem_(form, code, i) {"):gs.index("function step3_finish() {")]
    new_item = r"""function addItem_(form, code, i) {
  const name = NAMES[code], lang = LANGW[code], items = DATA[code], it = items[i];
  const letters = ['A', 'B', 'C', 'D'];
  const n = i + 1, t = code.toUpperCase() + ' Item ' + n;
  const body = '[' + it.type + ']\n' + (it.stimulus ? it.stimulus + '\n\n' : '') + 'Question: ' + it.question +
    '\n\nOptions:\n' + it.options.map(function (o, j) { return letters[j] + '. ' + o; }).join('\n');
  form.addPageBreakItem().setTitle(name + ' - item ' + n + ' of ' + items.length).setHelpText(body);
  if (it.full) {
    form.addMultipleChoiceItem().setTitle(t + ' - Your answer').setRequired(true)
      .setChoiceValues(it.options.map(function (o, j) { return letters[j] + '. ' + o; }));
    form.addMultipleChoiceItem().setTitle(t + ' - How many options are correct?').setRequired(true)
      .setChoiceValues(['Exactly one', 'None', 'More than one']);
    form.addMultipleChoiceItem().setTitle(t + ' - Which level does this item fit best? (the level of ' + lang + ' needed to understand and solve it)')
      .setHelpText(levelHelp_(code)).setRequired(true).setChoiceValues(LEVELS[code]);
  }
  form.addMultipleChoiceItem().setTitle(t + ' - How plausible are the wrong options? (could a learner at this level choose them?)')
    .setRequired(true).setChoiceValues(__Q4__);
  form.addMultipleChoiceItem().setTitle(t + ' - Does the text, question or any option state something factually wrong or misleading?')
    .setRequired(true).setChoiceValues(__Q5__);
}

"""
    gs = gs.replace(old_item, new_item.replace("__Q4__", json.dumps(Q4)).replace("__Q5__", json.dumps(Q5)))
    # verifyForm: the options are now also in the page text; check them there, and the answer choices only for full items
    old_v = gs[gs.index("        const body = '[' + d.type + ']"):gs.index("        n += 1; checked += 1;")]
    new_v = r"""        const body = '[' + d.type + ']\n' + (d.stimulus ? d.stimulus + '\n\n' : '') + 'Question: ' + d.question +
          '\n\nOptions:\n' + d.options.map(function (o, j) { return letters[j] + '. ' + o; }).join('\n');
        if (it.asPageBreakItem().getHelpText() !== body) { bad.push(set + ' item ' + (n + 1) + ' text'); }
        if (d.full) {
          const ans = items[idx + 1].asMultipleChoiceItem().getChoices().map(function (c) { return c.getValue(); });
          const want = d.options.map(function (o, j) { return letters[j] + '. ' + o; });
          if (JSON.stringify(ans) !== JSON.stringify(want)) { bad.push(set + ' item ' + (n + 1) + ' options'); }
          const lv = items[idx + 3].asMultipleChoiceItem().getChoices().map(function (c) { return c.getValue(); });
          if (JSON.stringify(lv) !== JSON.stringify(LEVELS[set])) { bad.push(set + ' item ' + (n + 1) + ' levels'); }
        }
"""
    gs = gs.replace(old_v, new_v)
    gs = gs.replace("m = it.getTitle().match(/^([A-Z]+) Item (\\d+) - Your answer$/);",
                    "m = it.getTitle().match(/^([A-Z]+) Item (\\d+) - How plausible are the wrong options/);")
    gs = gs.replace(
        "'system. You review __N__ multiple-choice items in ONE language or script, chosen below. For each item: answer it yourself, say how many ' +\n"
        "    'options are correct, and choose the level it fits. About __MINUTES__ minutes.",
        "'system (follow-up of the previous survey). You review __N__ multiple-choice items in ONE language or script, chosen below. For 8 items ' +\n"
        "    'you answer the item, say how many options are correct and choose its level; for every item you also say how plausible the wrong ' +\n"
        "    'options are and whether anything in it is factually wrong. Some items may look familiar from the previous survey. About __MINUTES__ minutes.")
    data = {s: [{"id": r["id"], "full": r["full"], "type": r["type"], "stimulus": r["stimulus"], "question": r["question"],
                 "options": r["options"]} for r in rows] for s, rows in sheets.items()}
    n = sorted({len(v) for v in data.values()})
    gs = (gs.replace("__DATA__", json.dumps(data, ensure_ascii=False))
          .replace("__ORDER__", json.dumps(SETS)).replace("__NAMES__", json.dumps(S3.NAMES, ensure_ascii=False))
          .replace("__LANGW__", json.dumps(S3.LANG_WORD)).replace("__LEVELS__", json.dumps(S3.LEVEL_LABELS))
          .replace("__DESCR__", json.dumps(S3.DESCRIPTORS)).replace("__TITLE__", json.dumps("Test item survey 5 - All languages (follow-up)"))
          .replace("__N__", f"{n[0]}-{n[-1]}" if len(n) > 1 else str(n[0])).replace("__MINUTES__", "15"))
    import re
    left = [x for x in ("__DATA__", "__DESCR__", "__LANGW__", "__LEVELS__", "__MINUTES__", "__NAMES__", "__N__", "__ORDER__", "__TITLE__", "__Q4__", "__Q5__") if x in gs]
    assert not left, left
    (out / "build_form.gs").write_text(gs, encoding="utf-8")


if __name__ == "__main__":
    main()
