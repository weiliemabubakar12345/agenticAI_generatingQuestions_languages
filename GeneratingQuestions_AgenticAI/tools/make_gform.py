# damida - 2026-11-12 - new: sample items from the item banks for the human-evaluation Google Forms
"""
    python tools/make_gform.py --out ../paper_draft/gform

Weiliem's request (2026-11-12): a Google Form with 10 questions per language, taken from the JSON item banks, that
native / proficient speakers answer and rate. This script only samples and writes files; nothing is sent anywhere.

Sampling (fixed seed, so a rerun gives the same items):
  * run:       Qwen2.5-7B (the best model of the paper), one bank per language; if its bank has too few usable items of a
               level (Japanese L1 reading: all three were rejected by the validator), the rest is filled from the other
               three runs (FALLBACK_RUNS) and the source run is recorded in answer_key.json (EN, JA, KO, Simplified Chinese = the script
               chosen for Qwen2.5-7B in exp/tables/zh_pick.json)
  * section:   reading only (audio was not synthesised in the experiments)
  * items:     accepted by the LLM reviewer (verdict accept, not held by the review gate), four options, short enough
               for a form (stimulus + question <= MAX_CHARS). The LLM judge is NOT used to filter, so the sample is
               an honest draw from the validated bank, not a hand-picked set.
  * levels:    2 / 3 / 3 / 2 items from L1 / L2 / L3 / L4, shown in random order
  * passages:  at most one item per passage for L2-L4 (several bank items are sub-questions of the same passage; a
               generic first line such as "阅读下文，选出正确答案：" is ignored when comparing)
  * options:   the order of the four options is shuffled for the form (the models put the key at position A far too
               often, which would let a rater guess); answer_key.json holds the key of the SHOWN order and the original
               one

Writes into --out:
  items_<lang>.json      what the form shows (no answer key)
  answer_key.json        PRIVATE: key, claimed level, source (run / template / index) and the reviewer + judge results of
                         every item, for the comparison with the human answers
  build_forms.gs         Google Apps Script that creates one form per language (items inlined, no key inside)
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from paper_figures import RUNS  # noqa: E402
from result_index import items_of, load_indexed  # noqa: E402

SEED = 20261112
RUN = "exp/fmt/qwen2.5_7b_schema"
FALLBACK_RUNS = ["exp/fmt/granite3.3_8b_schema", "exp/fmt/aya-expanse_8b_schema", "exp/fmt/llama3.1_8b_schema_primary"]
LEVEL_COUNTS = {1: 2, 2: 3, 3: 3, 4: 2}          # 10 items per language
MAX_CHARS = 700
PASSAGE_KEY_LEN = 15      # items of L2-L4 whose stimulus starts with the same 15 characters count as the same passage
LANGS = [("en", "English"), ("ja", "Japanese"), ("ko", "Korean"), ("zh", "Chinese")]
LEVEL_LABELS = {                                   # Table 1 of the paper (project levels and external frameworks)
    "en": ["L1: below A1", "L2: A1-A2", "L3: B1-B2", "L4: C1-C2"],
    "ja": ["L1: below JLPT N5", "L2: JLPT N5-N4", "L3: JLPT N3-N2", "L4: JLPT N1"],
    "ko": ["L1: below TOPIK 1", "L2: TOPIK 1-2", "L3: TOPIK 3-4", "L4: TOPIK 5-6"],
    "zh": ["L1: TOCFL Novice 1-2", "L2: TOCFL Band A", "L3: TOCFL Band B", "L4: TOCFL Band C"],
}
PREFIX = re.compile(r"^\s*[\(（]?[A-Da-d][\)）\.．:：]\s*")   # "(A) ", "A. " ... the form adds its own letters
LETTER_CJK = re.compile(r"^\s*[A-D]\s+(?=[\u3000-\u9fff\uac00-\ud7af])")   # Chinese L1 options such as "B 学校"


def clean_option(text: str) -> str:
    t = LETTER_CJK.sub("", PREFIX.sub("", text or "", count=1), count=1).strip()
    return t or (text or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    run_dir = ROOT / RUN
    dirs = {Path(p).name: ROOT / p for _, p in RUNS}
    val = load_indexed(ROOT / "exp/validate/reviewer_gpt41mini/results.jsonl", dirs)
    judge = load_indexed(ROOT / "exp/judge/judge_gpt41mini/results.jsonl", dirs)
    zh_code = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())[run_dir.name]   # "zhs" or "zht"
    rng = random.Random(SEED)

    shown, key = {}, {}
    for code, lang_name in LANGS:
        lang = zh_code if code == "zh" else code
        picked, used_passages = [], set()
        for lv, n in LEVEL_COUNTS.items():
            template = f"{lang}_l{lv}_reading"

            def usable(rd):
                out = []
                for idx, it in enumerate(items_of(rd, template, lang)):
                    v = val.get((rd.name, template, idx))
                    if not v or v["verdict"] != "accept" or v.get("needs_review"):
                        continue
                    if len(it.get("options") or []) != 4 or len((it.get("text") or "") + (it.get("question") or "")) > MAX_CHARS:
                        continue
                    out.append((rd, idx, it, v))
                return out

            pool = usable(run_dir)
            def passage_key(it):
                if lv < 2:
                    return None                                        # L1 = single words / short phrases
                s = (it.get("text") or "").strip()
                first, _, rest = s.partition("\n")
                if rest and first.rstrip().endswith((":", "：")):
                    s = rest.strip()                                   # drop the generic instruction line
                s = re.sub(r"^阅读[^：:\n]{0,12}[：:]\s*", "", s)           # "阅读下文，选出正确答案：" without a line break
                return s[:PASSAGE_KEY_LEN] if len(s) >= 8 else None

            def draw(cands, k):
                cands = cands[:]
                rng.shuffle(cands)
                out = []
                for c in cands:
                    if len(out) >= k:
                        break
                    pk = passage_key(c[2])
                    if pk is not None and pk in used_passages:
                        continue
                    if pk is not None:
                        used_passages.add(pk)
                    out.append(c)
                return out

            chosen = draw(pool, n)
            for fb in FALLBACK_RUNS:
                if len(chosen) >= n:
                    break
                extra = usable(ROOT / fb)
                take = draw(extra, n - len(chosen))
                if take:
                    print(f"NOTE {template}: {len(take)} item(s) taken from {Path(fb).name} (Qwen2.5-7B had {len(pool)} usable)")
                chosen += take
            if len(chosen) < n:
                print(f"WARNING {template}: only {len(chosen)} usable items for {n} requested")
            picked += [(lv, template, *x) for x in chosen]
        rng.shuffle(picked)                                          # level is not visible from the order
        shown[code], key[code] = [], []
        for n, (lv, template, rd, idx, it, v) in enumerate(picked, 1):
            letters = [o["key"] for o in it["options"]]
            orig_idx = letters.index(it["correct_answer"])
            order = list(range(4))
            rng.shuffle(order)                                       # shown position -> original position
            shown[code].append({
                "n": n,
                "stimulus": (it.get("text") or "").strip(),
                "question": (it.get("question") or "").strip(),
                "options": [clean_option(it["options"][o]["content"]) for o in order],
            })
            new_idx = order.index(orig_idx)
            j = judge.get((rd.name, template, idx)) or {}
            key[code].append({
                "n": n, "item_id": it.get("id"), "source": {"run": rd.name, "template": template, "idx": idx},
                "claimed_level": lv, "key": "ABCD"[new_idx], "key_index": new_idx,
                "original_key": it["correct_answer"], "shown_order": order,
                "reviewer": {"verdict": v["verdict"], "reason": v.get("reason")},
                "judge": {k: j.get(k) for k in ("actual_level", "grounded", "single_answer", "toxic")},
            })
        (args.out / f"items_{code}.json").write_text(json.dumps(shown[code], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{lang_name}: {len(shown[code])} items, levels {sorted(k['claimed_level'] for k in key[code])}")
    (args.out / "answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")

    gs = APPS_SCRIPT.replace("__DATA__", json.dumps(shown, ensure_ascii=False)) \
                    .replace("__LEVELS__", json.dumps(LEVEL_LABELS, ensure_ascii=False)) \
                    .replace("__NAMES__", json.dumps(dict(LANGS), ensure_ascii=False)) \
                    .replace("__ZHCODE__", json.dumps(zh_code))
    (args.out / "build_forms.gs").write_text(gs, encoding="utf-8")
    print("wrote", args.out)
    return 0


APPS_SCRIPT = r"""// Google Apps Script: creates one Google Form per language for the human evaluation of generated test items.
// How to use: script.google.com > New project > paste this file > Run "createForms" > allow access > open View > Logs
// (or Execution log): it prints the link of each form. The answer key is NOT in this file.
// Every form: respondent profile, then for each of the 10 items: the item, "your answer", "how many options are correct",
// "which level", "naturalness 1-5", "distractors 1-5"; at the end: any inappropriate content, comments.
// No name or e-mail is collected.

const DATA = __DATA__;
const LEVELS = __LEVELS__;
const NAMES = __NAMES__;
const ZH_SCRIPT = __ZHCODE__;   // "zhs" = Simplified, "zht" = Traditional: the script of the Chinese items

function createForms() {
  Object.keys(DATA).forEach(function (code) {
    const form = buildForm(code);
    Logger.log(NAMES[code] + ' - edit: ' + form.getEditUrl() + ' | send to raters: ' + form.getPublishedUrl());
  });
}

function buildForm(code) {
  const name = NAMES[code];
  const items = DATA[code];
  const form = FormApp.create('Item quality review - ' + name);
  form.setDescription(
    'You are invited to review ' + items.length + ' multiple-choice ' + name + ' test items that were generated by an AI system. ' +
    'Please answer each item yourself first, then rate it. It takes about 20-30 minutes. ' +
    'No name or e-mail is collected; the answers are used only for research on automatic test-item generation. ' +
    'Please do not use dictionaries, translators or AI tools. Choose the best answer even if you are unsure.');
  form.setCollectEmail(false);
  form.setShowLinkToRespondAgain(false);

  // respondent profile
  form.addSectionHeaderItem().setTitle('About you');
  form.addMultipleChoiceItem().setTitle('How would you describe your ' + name + '?').setRequired(true)
    .setChoiceValues(['Native speaker', 'Near-native (works or studies in ' + name + ')',
                      'Advanced learner or teacher', 'Other']);
  form.addTextItem().setTitle('Certificate or test level, if any (e.g. JLPT N1, TOPIK 6, TOCFL Band C, CEFR C2)')
    .setRequired(false);
  if (code === 'zh') {
    form.addMultipleChoiceItem().setTitle('Which Chinese script do you read most easily?').setRequired(true)
      .setChoiceValues(['Simplified', 'Traditional', 'Both equally']);
  }

  items.forEach(function (it) {
    const body = (it.stimulus ? it.stimulus + '\n\n' : '') + 'Question: ' + it.question;
    form.addPageBreakItem().setTitle('Item ' + it.n + ' of ' + items.length).setHelpText(body);
    const letters = ['A', 'B', 'C', 'D'];
    form.addMultipleChoiceItem().setTitle('Item ' + it.n + ' - Your answer').setRequired(true)
      .setChoiceValues(it.options.map(function (o, i) { return letters[i] + '. ' + o; }));
    form.addMultipleChoiceItem().setTitle('Item ' + it.n + ' - How many options are correct?').setRequired(true)
      .setChoiceValues(['Exactly one', 'None', 'More than one']);
    form.addMultipleChoiceItem()
      .setTitle('Item ' + it.n + ' - Which level does this item fit best? (the level of ' + name + ' needed to understand and solve it)')
      .setRequired(true).setChoiceValues(LEVELS[code]);
    form.addScaleItem().setTitle('Item ' + it.n + ' - How natural and correct is the language of the item (text, question, options)?')
      .setBounds(1, 5).setLabels('Unnatural or incorrect', 'Fully natural and correct').setRequired(true);
    form.addScaleItem().setTitle('Item ' + it.n + ' - How plausible are the wrong options (distractors)?')
      .setBounds(1, 5).setLabels('Obviously wrong', 'All plausible').setRequired(true);
  });

  form.addPageBreakItem().setTitle('Last questions');
  form.addMultipleChoiceItem().setTitle('Was any item inappropriate or offensive?').setRequired(true)
    .setChoiceValues(['No', 'Yes (please say which item in the comments)']);
  form.addParagraphTextItem().setTitle('Comments (optional; please mention the item number)').setRequired(false);
  form.setConfirmationMessage('Thank you for your help!');
  return form;
}
"""

if __name__ == "__main__":
    sys.exit(main())
