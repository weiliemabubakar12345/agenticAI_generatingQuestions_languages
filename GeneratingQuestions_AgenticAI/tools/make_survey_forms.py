# damida - 2026-11-25 - edit: --zh-split (two Chinese branches on page 1: Simplified (survey_zhs.csv) and Traditional (survey_zh.csv))
# damida - 2026-11-24 - edit: --title, --minutes, --extra (second survey: items of run v5, Qwen3.8-27B)
# damida - 2026-11-21 - new: Google Forms (Apps Script) for the survey of native speakers / experts, from paper_draft/survey/survey_<lang>.csv
"""
    python3 tools/make_survey_forms.py --survey ../paper_draft/survey

Reads survey_en/ja/ko/zh.csv (tools/make_survey_sheet.py) and writes <survey>/build_form.gs: a Google Apps Script that creates ONE form; page 1 asks for the language and branches to that language's items.
Nothing is sent anywhere; the owner pastes the script into script.google.com and runs createForms (see survey/README.md).
Per item three questions (answer, how many options are correct, level) so that a rater needs about 15-25 minutes (a guess: time one person first).
The level choices carry the framework labels of Table 1 of the paper, not the template text. The answer key is not in the script.
Order of the items = order of rows in the CSV; item titles are 'EN Item n - ...' with n = row n (tools/score_survey.py relies on this).
"""
import argparse
import csv
import json
from pathlib import Path

LANGS = [("en", "English"), ("ja", "Japanese"), ("ko", "Korean"), ("zh", "Chinese")]
LEVEL_LABELS = {"en": ["L1: below A1", "L2: A1-A2", "L3: B1-B2", "L4: C1-C2"],
                "ja": ["L1: below JLPT N5", "L2: JLPT N5-N4", "L3: JLPT N3-N2", "L4: JLPT N1"],
                "ko": ["L1: below TOPIK 1", "L2: TOPIK 1-2", "L3: TOPIK 3-4", "L4: TOPIK 5-6"],
                "zh": ["L1: TOCFL Novice 1-2", "L2: TOCFL Band A", "L3: TOCFL Band B", "L4: TOCFL Band C"]}
LEVEL_LABELS["zhs"] = ["L1: HSK 1-2 (TOCFL Novice)", "L2: HSK 3-4 (TOCFL Band A)", "L3: HSK 5-6 (TOCFL Band B)", "L4: HSK 7-9 (TOCFL Band C)"]  # the zhs templates name HSK 2.0/3.0 levels first
SPLIT_NAMES = {"zhs": "Chinese - Simplified (简体)", "zh": "Chinese - Traditional (繁體)"}
TAGS = {"zh": "ZHT", "zhs": "ZHS"}                # item titles 'ZHT Item n' / 'ZHS Item n' when the Chinese set is split

APPS_SCRIPT = r"""// Google Apps Script: ONE Google Form for the survey of native speakers / experts on generated test items.
// Page 1 asks which language the rater reviews; the answer branches to the 12 items of that language, then to a last page.
// Use: script.google.com > paste this file > run "createForm" > View > Logs: the link of the form is printed.
// The answer key is NOT in this file. No name or e-mail is collected.
const DATA = __DATA__;
const LEVELS = __LEVELS__;
const NAMES = __NAMES__;
const TAGS = __TAGS__;
const SHORT = {"zh": "Chinese", "zhs": "Chinese"};   // the language name inside questions (the branch names carry the script)

function createForm() {
  const codes = Object.keys(DATA);
  const form = FormApp.create(__TITLE__);
  form.setDescription(
    'You are invited to review 12 multiple-choice test items written by an AI system, in the language you choose below. ' +
    'For each item: answer it yourself, say how many options are correct, and choose the level it fits. About __MINUTES__ minutes. ' +
    __EXTRA__ +
    'Some items are the transcript of an audio recording (marked "listening"). ' +
    'No name or e-mail is collected; answers are used only for research on automatic test-item generation. ' +
    'Please do not use dictionaries, translators or AI tools, and choose the best answer even if you are unsure.');
  form.setCollectEmail(false);
  form.setShowLinkToRespondAgain(false);

  const langQ = form.addMultipleChoiceItem().setTitle('Which language would you like to review?').setRequired(true);
  const starts = {};
  const lastPage = {};
  const letters = ['A', 'B', 'C', 'D'];
  codes.forEach(function (code) {
    const name = NAMES[code];
    const items = DATA[code];
    const lang = SHORT[code] || name;
    starts[code] = form.addPageBreakItem().setTitle('About you (' + name + ')');
    lastPage[code] = starts[code];
    form.addMultipleChoiceItem().setTitle((TAGS[code] || code.toUpperCase()) + ' - How would you describe your ' + lang + '?').setRequired(true)
      .setChoiceValues(['Native speaker', 'Near-native (works or studies in ' + lang + ')', 'Advanced learner or teacher', 'Other']);
    form.addTextItem().setTitle((TAGS[code] || code.toUpperCase()) + ' - Certificate or test level, if any (e.g. JLPT N1, TOPIK 6, TOCFL Band C, CEFR C2)').setRequired(false);
    if (code === 'zh' && !DATA.zhs) {
      form.addMultipleChoiceItem().setTitle('ZH - Which Chinese script do you read most easily?').setRequired(true)
        .setChoiceValues(['Simplified', 'Traditional', 'Both equally']);
    }
    items.forEach(function (it, i) {
      const n = i + 1;
      const tag = (TAGS[code] || code.toUpperCase()) + ' Item ' + n;
      const body = '[' + it.type + ']\n' + (it.stimulus ? it.stimulus + '\n\n' : '') + 'Question: ' + it.question;
      lastPage[code] = form.addPageBreakItem().setTitle(name + ' - item ' + n + ' of ' + items.length).setHelpText(body);
      form.addMultipleChoiceItem().setTitle(tag + ' - Your answer').setRequired(true)
        .setChoiceValues(it.options.map(function (o, k) { return letters[k] + '. ' + o; }));
      form.addMultipleChoiceItem().setTitle(tag + ' - How many options are correct?').setRequired(true)
        .setChoiceValues(['Exactly one', 'None', 'More than one']);
      form.addMultipleChoiceItem()
        .setTitle(tag + ' - Which level does this item fit best? (the level of ' + lang + ' needed to understand and solve it)')
        .setRequired(true).setChoiceValues(LEVELS[code]);
    });
  });
  const finalPage = form.addPageBreakItem().setTitle('Last question');
  form.addParagraphTextItem().setTitle('Comments (optional; please mention the language and item number)').setRequired(false);
  langQ.setChoices(codes.map(function (c) { return langQ.createChoice(NAMES[c], starts[c]); }));
  // In Forms, setGoToPage on a page break sets where the section BEFORE that page break goes. So the last item page of a language block is sent to the
  // last page by setting it on the page break that starts the NEXT language block (the last block runs into the final page anyway).
  codes.forEach(function (c, k) { if (k + 1 < codes.length) { starts[codes[k + 1]].setGoToPage(finalPage); } });
  form.setConfirmationMessage('Thank you for your help!');
  Logger.log('edit: ' + form.getEditUrl() + ' | send to raters: ' + form.getPublishedUrl());
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--survey", type=Path, required=True)
    ap.add_argument("--title", default="Test item survey - All languages")
    ap.add_argument("--minutes", default="15-25")
    ap.add_argument("--extra", default="", help="one more sentence for the form description")
    ap.add_argument("--zh-split", action="store_true", help="two Chinese branches: Simplified (survey_zhs.csv) and Traditional (survey_zh.csv)")
    a = ap.parse_args()
    langs = ([("en", "English"), ("ja", "Japanese"), ("ko", "Korean"), ("zhs", SPLIT_NAMES["zhs"]), ("zh", SPLIT_NAMES["zh"])]
             if a.zh_split else LANGS)
    data = {}
    for code, _ in langs:
        rows = list(csv.reader(open(a.survey / f"survey_{code}.csv", encoding="utf-8-sig")))[1:]
        data[code] = [{"id": r[0], "type": "listening: transcript of the audio" if r[1].startswith("listening") else "reading",
                       "stimulus": r[2], "question": r[3], "options": r[4:8]} for r in rows]
    gs = APPS_SCRIPT.replace("__DATA__", json.dumps(data, ensure_ascii=False)).replace("__LEVELS__", json.dumps(LEVEL_LABELS, ensure_ascii=False)) \
                    .replace("__NAMES__", json.dumps(dict(langs), ensure_ascii=False)) \
                    .replace("__TAGS__", json.dumps(TAGS if a.zh_split else {}, ensure_ascii=False)) \
                    .replace("__TITLE__", json.dumps(a.title, ensure_ascii=False)).replace("__MINUTES__", a.minutes) \
                    .replace("__EXTRA__", json.dumps((a.extra + " ") if a.extra else "", ensure_ascii=False))
    (a.survey / "build_form.gs").write_text(gs, encoding="utf-8")
    print("wrote", a.survey / "build_form.gs", {c: len(v) for c, v in data.items()})


if __name__ == "__main__":
    main()
