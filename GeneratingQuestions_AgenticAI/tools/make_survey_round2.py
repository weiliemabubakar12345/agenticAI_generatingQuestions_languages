# damida - 2026-11-26 - new: human check of the MAIN results (Round 2 of the paper = runs *_schema_v3): sample, rater sheets, answer key and
# the Google Apps Script of the form. One rater per language/script.
# damida - 2026-11-26 - edit: SHORT version before any response (16 items, 3 questions per item, no repeats, no overlap; about 15-20
# minutes); the long version (28-34 items, 5 questions) took 40-50 minutes and was closed unanswered.
"""
    ../.venv_genq/bin/python -B tools/make_survey_round2.py --out ../paper_draft/survey_r2

Why: every validity number of the main results comes from the LLM judge, and the validator's main filter (the blind solver) is a Claude
model like the judge. This survey asks native speakers whether the items the validator BANKS are more often valid than the items it
DROPS, how often they agree with the judge, and which level the items fit when the rater sees the framework descriptors (not our
template text). The analysis is declared in <out>/README.md before any response (tools/score_survey_round2.py implements it).

Sample (seed 20261126), from the items of the main results (one Chinese script per model, exp/tables/zh_pick.json):
  sets      EN, JA, KO, ZHS (Simplified: Llama, Granite, Aya), ZHT (Traditional: Qwen) - as in the paper's main results
  per set   16 items = 8 BANKED by the full validator (reviewer accept, no review-gate hold, rule checks ok, solver pass) and
            8 DROPPED (everything else: rejected or held), 2 per level L1-L4 in each group, models in turn, at most one item per
            passage. A level with too few items is filled from the nearest level, the higher one first.
  every     shown item gets its own random option order (the generators put the key at A too often); listening items are shown as the
            transcript (no audio was synthesised in the study). Nothing about the claimed level, key, validator or judge is shown.
  questions per item: the answer, how many options are correct, the level (framework descriptors); one free comment at the end.
Writes: survey_<set>.csv (what the rater sees), PRIVATE_answer_key.json, sample_report.md, build_form.gs. Nothing is sent anywhere.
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
import evalsrc  # noqa: E402
from result_index import items_of, load_indexed  # noqa: E402
from make_survey_sheet import clean, pkey  # noqa: E402

SEED = 20261126
PER_CELL = 2                      # items per level and group (short version)
N_REPEAT = 0                      # no repeated items (short version)
N_OVERLAP = 0                     # no Chinese overlap block (short version)
SETS = ["en", "ja", "ko", "zhs", "zht"]
NAMES = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese - Simplified (简体)", "zht": "Chinese - Traditional (繁體)"}
LANG_WORD = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese", "zht": "Chinese"}
LEVEL_LABELS = {
    "en": ["L1: below CEFR A1", "L2: CEFR A1-A2", "L3: CEFR B1-B2", "L4: CEFR C1-C2"],
    "ja": ["L1: below JLPT N5", "L2: JLPT N5-N4", "L3: JLPT N3-N2", "L4: JLPT N1"],
    "ko": ["L1: below TOPIK 1", "L2: TOPIK 1-2", "L3: TOPIK 3-4", "L4: TOPIK 5-6"],
    "zhs": ["L1: HSK 1-2", "L2: HSK 3-4", "L3: HSK 5-6", "L4: HSK 7-9"],
    "zht": ["L1: TOCFL Novice 1-2", "L2: TOCFL Band A", "L3: TOCFL Band B", "L4: TOCFL Band C"]}
# Short descriptors of the official frameworks, written in our own words (sources in README.md). Deliberately NOT the item templates,
# which the generator and the judge read: the previous survey showed the template text, so its level agreement could be circular.
DESCRIPTORS = {
    "en": ["understands single familiar words, greetings and fixed phrases",
           "understands short, simple texts on everyday topics (notices, messages, simple dialogues about shopping, family, work)",
           "understands the main points and details of clear texts on familiar topics, work, study or news, including opinions",
           "understands long, complex texts, also on abstract or specialised topics, including implied meaning and attitude"],
    "ja": ["understands single words and fixed expressions in kana or very basic kanji",
           "understands short texts on familiar daily topics written with basic vocabulary and kanji",
           "understands everyday texts and, at the upper end, articles on general topics, both the gist and the details",
           "understands logically complex or abstract texts (editorials, critiques) on a wide range of topics and the writer's intent"],
    "ko": ["understands single words, greetings and set phrases",
           "understands basic everyday and survival situations (introductions, shopping, ordering, public facilities)",
           "understands daily life and familiar social topics, simple news and social relationships",
           "understands professional or academic topics and abstract social, political or economic texts"],
    "zhs": ["understands single words and short phrases for daily needs",
            "understands everyday communication on familiar topics",
            "understands newspapers, magazines and longer texts that express opinions",
            "understands academic or professional texts on abstract and complex topics"],
    "zht": ["understands single words and set phrases for basic needs",
            "understands short, simple texts on daily life",
            "understands texts on familiar topics, work or study, with description and opinion",
            "understands complex texts on abstract or specialised topics, including implied meaning"]}


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def set_of(lang):
    return lang if lang in ("en", "ja", "ko", "zhs", "zht") else None


def status(v, e):
    """Outcome of the full validator (as in the paper's ablation, stage S4)."""
    if v["verdict"] != "accept":
        return "rejected_reviewer"
    if v.get("needs_review"):
        return "held_gate"
    if e["rules"] == "reject":
        return "rejected_rules"
    if e["rules"] != "ok":
        return "held_rules"
    if e.get("solver_verdict") != "pass":
        return "held_solver"
    return "banked"


def collect():
    zh = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
    runs = [(m, ROOT / p) for m, p in evalsrc.RUNS]
    dirs = {p.name: p for _, p in runs}
    val = load_indexed(ROOT / evalsrc.VAL[0], dirs)
    judge = load_indexed(ROOT / evalsrc.JUDGE[0], dirs)
    extra = {(r["run"], r["template"], r["idx"]): r for r in jl(ROOT / evalsrc.CHECKS)}
    pool = []
    for model, run in runs:
        for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            lang, lv, sec = d.name.split("_")
            if lang in ("zhs", "zht") and lang != zh[run.name]:
                continue
            for idx, it in enumerate(items_of(run, d.name, lang)):
                k = (run.name, d.name, idx)
                st = status(val[k], extra[k])
                j = judge[k]
                pool.append({"model": model, "run": run.name, "template": d.name, "idx": idx, "lang": lang, "level": int(lv[1:]),
                             "section": sec, "item": it, "status": st, "group": "banked" if st == "banked" else "dropped",
                             "judge": {"grounded": j.get("grounded"), "single_answer": j.get("single_answer"), "toxic": j.get("toxic"),
                                       "level": j.get("actual_level")}})
    return pool, [m for m, _ in runs]


def draw_set(cands, models, rng):
    """Base items: per group and level PER_CELL, models in turn, one item per passage; shortfall from the nearest level."""
    by = defaultdict(lambda: defaultdict(list))
    for c in cands:
        by[(c["group"], c["level"])][c["model"]].append(c)
    for cell in by.values():
        for lst in cell.values():
            rng.shuffle(lst)
    used, out, notes = set(), [], []

    def take(group, lv, turn):
        cell = by[(group, lv)]
        order = models[turn % len(models):] + models[:turn % len(models)]
        for m in order:
            while cell.get(m):
                c = cell[m].pop()
                pk = pkey(c["item"])
                if pk is not None and pk in used:
                    continue
                if pk is not None:
                    used.add(pk)
                return c
        return None

    for group in ("banked", "dropped"):
        turn = rng.randrange(len(models))
        got = {}
        for lv in (1, 2, 3, 4):
            got[lv] = []
            while len(got[lv]) < PER_CELL:
                c = take(group, lv, turn)
                turn += 1
                if c is None:
                    break
                got[lv].append(c)
        shortfall = {lv: PER_CELL - len(got[lv]) for lv in (1, 2, 3, 4)}     # from the first draw only
        for lv in (1, 2, 3, 4):
            short = shortfall[lv]
            if short > 0:
                notes.append(f"{group} L{lv}: {len(got[lv])} of {PER_CELL} available")
            for nb in sorted((x for x in (1, 2, 3, 4) if x != lv), key=lambda x: (abs(x - lv), -x)):
                while short > 0:
                    c = take(group, nb, turn)
                    turn += 1
                    if c is None:
                        break
                    c = dict(c, filled_for_level=lv)
                    got[nb].append(c)
                    short -= 1
                    notes.append(f"  filled from {group} L{nb}")
        out += [c for lv in (1, 2, 3, 4) for c in got[lv]]
    return out, notes


def shown(c, rng):
    opts = [(o.get("key"), clean(o.get("content"))) for o in c["item"]["options"]]
    # labels the generator wrote into the text ("A 5元", "B 6元", ...) would be wrong once the options are shuffled; they are removed only
    # when EVERY option starts with its own key letter and a space (so an English option such as "A stranger" is never touched)
    if all(str(t).upper().startswith(f"{str(k).strip().upper()} ") for k, t in opts):
        opts = [(k, str(t)[2:].strip()) for k, t in opts]
    order = list(range(len(opts)))
    rng.shuffle(order)
    show = [opts[i] for i in order]
    orig = str(c["item"].get("correct_answer") or "").strip().upper()
    key = next((chr(65 + n) for n, (k, _) in enumerate(show) if str(k).strip().upper() == orig), None)
    return [t for _, t in show], key, orig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pool, all_models = collect()
    base, report = {}, ["# Sample report (generated)\n", f"Seed {SEED}. Pool = items of the main results (Round 2 of the paper).\n",
                         "| Set | L1 banked/dropped | L2 | L3 | L4 |", "|---|---|---|---|---|"]
    for s in SETS:
        cands = [c for c in pool if set_of(c["lang"]) == s]
        cnt = Counter((c["level"], c["group"]) for c in cands)
        report.append(f"| {s.upper()} | " + " | ".join(f"{cnt[(lv, 'banked')]}/{cnt[(lv, 'dropped')]}" for lv in (1, 2, 3, 4)) + " |")
        models = [m for m in all_models if any(c["model"] == m for c in cands)]
        base[s], notes = draw_set(cands, models, rng)
        if notes:
            report.append(f"\n{s.upper()}: " + "; ".join(notes) + "\n")
    # order, overlap and repeats
    key, sheets = {}, {}
    for s in SETS:
        items = [dict(c, home=s, role="base") for c in base[s]]
        other = {"zhs": "zht", "zht": "zhs"}.get(s)
        if other:
            for grp in ("banked", "dropped"):
                cand = [c for c in base[other] if c["group"] == grp]
                items += [dict(c, home=other, role="overlap") for c in rng.sample(cand, N_OVERLAP // 2)]
        rng.shuffle(items)
        half = [i for i, c in enumerate(items[: len(items) // 2]) if c["role"] == "base"]
        reps = []
        for grp in ("banked", "dropped"):
            reps += rng.sample([i for i in half if items[i]["group"] == grp], N_REPEAT // 2)
        tail = len(items)
        for i in sorted(reps):
            pos = rng.randint(max(i + 9, tail - 6), tail)           # at least 8 other items in between, near the end
            items.insert(pos, dict(items[i], role="repeat", repeat_of_pos=i))
            tail += 1
        # ids follow the final order
        rows, tag = [], s.upper()
        first_id = {}
        for n, c in enumerate(items, 1):
            iid = f"{tag}{n:02d}"
            src = (c["run"], c["template"], c["idx"])
            opts, k_show, k_orig = shown(c, rng)
            if c["role"] != "repeat":
                first_id.setdefault(src, iid)
            key[iid] = {"set": s, "position": n, "role": c["role"], "home_set": c["home"],
                        "repeat_of": first_id[src] if c["role"] == "repeat" else None,
                        "group": c["group"], "validator_status": c["status"], "claimed_level": c["level"],
                        "filled_for_level": c.get("filled_for_level"), "key_shown": k_show, "key_original": k_orig,
                        "judge": c["judge"], "model": c["model"], "run": c["run"], "template": c["template"], "idx": c["idx"],
                        "lang": c["lang"], "section": c["section"]}
            rows.append({"id": iid, "type": "listening (transcript of the audio)" if c["section"] == "listening" else "reading",
                         "stimulus": c["item"].get("text") or "", "question": c["item"].get("question") or "", "options": opts})
        sheets[s] = rows
        with open(a.out / f"survey_{s}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "type", "stimulus", "question", "A", "B", "C", "D"])
            for r in rows:
                w.writerow([r["id"], r["type"], r["stimulus"], r["question"], *r["options"]])
    (a.out / "PRIVATE_answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    # summary of the drawn sample
    report += ["\n## Drawn sample\n", "| Set | items shown | base banked | base dropped | levels (base) | models (base) | sections (base) |",
               "|---|---|---|---|---|---|---|"]
    for s in SETS:
        b = [v for v in key.values() if v["set"] == s and v["role"] == "base"]
        report.append(f"| {s.upper()} | {sum(v['set'] == s for v in key.values())} | {sum(v['group'] == 'banked' for v in b)} | "
                      f"{sum(v['group'] == 'dropped' for v in b)} | {dict(sorted(Counter(v['claimed_level'] for v in b).items()))} | "
                      f"{dict(Counter(v['model'] for v in b))} | {dict(Counter(v['section'] for v in b))} |")
    b = [v for v in key.values() if v["role"] == "base"]
    report += ["", f"Dropped items by validator outcome: {dict(Counter(v['validator_status'] for v in b if v['group'] == 'dropped'))}",
               f"Judge valid (content: grounded and single answer) among base items: banked "
               f"{sum(v['judge']['grounded'] is True and v['judge']['single_answer'] is True for v in b if v['group'] == 'banked')}/"
               f"{sum(v['group'] == 'banked' for v in b)}, dropped "
               f"{sum(v['judge']['grounded'] is True and v['judge']['single_answer'] is True for v in b if v['group'] == 'dropped')}/"
               f"{sum(v['group'] == 'dropped' for v in b)}"]
    (a.out / "sample_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_form(a.out, sheets)
    print("\n".join(report))


APPS_SCRIPT = r"""// Google Apps Script: ONE Google Form for the survey of native speakers on generated test items (main results of the paper).
// The form is large, so it is built in steps that each stay under the 6-minute limit of Apps Script:
//   run step1_create, then step2_set (it adds the next language block each time it is run; run it until the log says "all sets added"),
//   then step3_finish (branching, last page). The form id is kept in the script properties between the steps.
// The answer key is NOT in this file. No name or e-mail is collected.
const DATA = __DATA__;
const ORDER = __ORDER__;
const NAMES = __NAMES__;
const LANGW = __LANGW__;
const LEVELS = __LEVELS__;
const DESCR = __DESCR__;
const TITLE = __TITLE__;
const PROPS = PropertiesService.getScriptProperties();

function form_() { return FormApp.openById(PROPS.getProperty('FORM_ID')); }

function levelHelp_(code) {
  return LEVELS[code].map(function (l, i) { return l + ' - ' + DESCR[code][i]; }).join('\n');
}

function setSettings_(form) {
  form.setDescription(
    'This questionnaire is part of a research study at National Taiwan University of Science and Technology on test items written by an AI ' +
    'system. You review __N__ multiple-choice items in ONE language or script, chosen below. For each item: answer it yourself, say how many ' +
    'options are correct, and choose the level it fits. About __MINUTES__ minutes. Some items are the transcript of an audio recording ' +
    '(marked "listening"). Do not use dictionaries, translators or AI tools, and choose the best answer even if you are unsure. ' +
    'No name or e-mail is collected; answers are reported only in aggregate. Participation is voluntary and you may stop at any time. ' +
    'By continuing, you agree to take part. (The page counter at the bottom counts the pages of all languages; your part is the ' +
    '__N__ items of the language you choose.)');
  form.setCollectEmail(false);
  form.setShowLinkToRespondAgain(false);
  form.setProgressBar(false);
}

function closeCurrentForm() {
  // stops responses to the form in FORM_ID (used once on 2026-11-26 for the long version, before building the short one)
  const form = form_();
  form.setAcceptingResponses(false);   // a custom closed message gave 'Invalid data updating form'; Google's default message is shown
  Logger.log('closed ' + form.getTitle() + ' (' + form.getId() + ')');
}

function updateSettings() {
  // applies the description and settings above to the existing form (used once on 2026-11-26: progress bar off, page-counter note)
  setSettings_(form_());
  Logger.log('settings updated');
}

function step1_create() {
  const form = FormApp.create(TITLE);
  setSettings_(form);
  form.addMultipleChoiceItem().setTitle('Which language or script would you like to review?').setRequired(true)
    .setChoiceValues(ORDER.map(function (c) { return NAMES[c]; }));
  PROPS.setProperty('FORM_ID', form.getId());
  PROPS.setProperty('NEXT', '0');
  PROPS.setProperty('ITEM', '0');
  PROPS.deleteProperty('HDR');
  Logger.log('created ' + form.getId() + ' - now run step2_set');
}

function step2_set() {
  // resumable: the next set (NEXT), the next item of that set (ITEM) and whether the set's first page exists (HDR) are kept in the script
  // properties, and the run stops itself before the 6-minute limit; run it again until the log says "all sets added"
  const form = form_();
  let k = parseInt(PROPS.getProperty('NEXT'), 10);
  let i = parseInt(PROPS.getProperty('ITEM') || '0', 10);
  const t0 = Date.now();
  while (k < ORDER.length) {
    const code = ORDER[k];
    if (PROPS.getProperty('HDR') !== code) { addHeader_(form, code); PROPS.setProperty('HDR', code); }
    while (i < DATA[code].length) {
      if (Date.now() - t0 > 240000) { Logger.log('stopped in ' + code + ' before item ' + (i + 1) + ' - run step2_set again'); return; }
      addItem_(form, code, i);
      i += 1;
      PROPS.setProperty('ITEM', String(i));
    }
    Logger.log('added ' + code);
    k += 1;
    i = 0;
    PROPS.setProperty('NEXT', String(k));
    PROPS.setProperty('ITEM', '0');
  }
  Logger.log('all sets added - now run step3_finish');
}

function addHeader_(form, code) {
  const name = NAMES[code], lang = LANGW[code], tag = code.toUpperCase();
  form.addPageBreakItem().setTitle('About you (' + name + ')')
    .setHelpText('Level descriptions used in this section (official framework levels, short form):\n' + levelHelp_(code));
  form.addMultipleChoiceItem().setTitle(tag + ' - How would you describe your ' + lang + '?').setRequired(true)
    .setChoiceValues(['Native speaker', 'Near-native (works or studies in ' + lang + ')', 'Advanced learner or teacher', 'Other']);
  form.addTextItem().setTitle(tag + ' - Certificate or test level, if any (e.g. ' + LEVELS[code][3].split(': ')[1] + ')').setRequired(false);
}

function addItem_(form, code, i) {
  const name = NAMES[code], lang = LANGW[code], items = DATA[code], it = items[i];
  const letters = ['A', 'B', 'C', 'D'];
  const n = i + 1, t = code.toUpperCase() + ' Item ' + n;
  const body = '[' + it.type + ']\n' + (it.stimulus ? it.stimulus + '\n\n' : '') + 'Question: ' + it.question;
  form.addPageBreakItem().setTitle(name + ' - item ' + n + ' of ' + items.length).setHelpText(body);
  form.addMultipleChoiceItem().setTitle(t + ' - Your answer').setRequired(true)
    .setChoiceValues(it.options.map(function (o, j) { return letters[j] + '. ' + o; }));
  form.addMultipleChoiceItem().setTitle(t + ' - How many options are correct?').setRequired(true)
    .setChoiceValues(['Exactly one', 'None', 'More than one']);
  form.addMultipleChoiceItem().setTitle(t + ' - Which level does this item fit best? (the level of ' + lang + ' needed to understand and solve it)')
    .setHelpText(levelHelp_(code)).setRequired(true).setChoiceValues(LEVELS[code]);
}

function step3_finish() {
  const form = form_();
  const pages = {};
  form.getItems(FormApp.ItemType.PAGE_BREAK).forEach(function (p) { pages[p.getTitle()] = p.asPageBreakItem(); });
  const finalPage = form.addPageBreakItem().setTitle('Last question');
  form.addParagraphTextItem().setTitle('Comments (optional; please mention the item number, e.g. a language error or an item with no correct answer)').setRequired(false);
  const q = form.getItems(FormApp.ItemType.MULTIPLE_CHOICE)[0].asMultipleChoiceItem();
  q.setChoices(ORDER.map(function (c) { return q.createChoice(NAMES[c], pages['About you (' + NAMES[c] + ')']); }));
  // setGoToPage on a page break sets where the section BEFORE it goes: the start of the next block sends the previous block to the last page
  ORDER.forEach(function (c, k) { if (k + 1 < ORDER.length) { pages['About you (' + NAMES[ORDER[k + 1]] + ')'].setGoToPage(finalPage); } });
  form.setConfirmationMessage('Thank you for your help!');
  Logger.log('edit: ' + form.getEditUrl() + ' | send to raters: ' + form.getPublishedUrl());
}

function checkForm() {
  const form = form_();
  const items = form.getItems();
  const counts = {};
  ORDER.forEach(function (c) { counts[c] = 0; });
  items.forEach(function (it) {
    const m = it.getTitle().match(/^([A-Z]+) Item (\d+) - Your answer$/);
    if (m) { counts[m[1].toLowerCase()] += 1; }
  });
  Logger.log('form items ' + items.length + ' | item pages per set ' + JSON.stringify(counts) + ' | expected ' +
    JSON.stringify(ORDER.reduce(function (o, c) { o[c] = DATA[c].length; return o; }, {})));
}

function verifyForm() {
  // compares every item page of the form with DATA (text, options in the shown order, level choices) and checks the branching
  const form = form_();
  const items = form.getItems();
  const bad = [];
  let k = 0, set = null, n = 0, checked = 0;
  const letters = ['A', 'B', 'C', 'D'];
  items.forEach(function (it, idx) {
    const title = it.getTitle();
    if (it.getType() === FormApp.ItemType.PAGE_BREAK) {
      const m = title.match(/^About you \((.+)\)$/);
      if (m) { set = ORDER.filter(function (c) { return NAMES[c] === m[1]; })[0]; n = 0; return; }
      if (set && title.indexOf(NAMES[set] + ' - item ') === 0) {
        const d = DATA[set][n];
        const body = '[' + d.type + ']\n' + (d.stimulus ? d.stimulus + '\n\n' : '') + 'Question: ' + d.question;
        if (it.asPageBreakItem().getHelpText() !== body) { bad.push(set + ' item ' + (n + 1) + ' text'); }
        const ans = items[idx + 1].asMultipleChoiceItem().getChoices().map(function (c) { return c.getValue(); });
        const want = d.options.map(function (o, j) { return letters[j] + '. ' + o; });
        if (JSON.stringify(ans) !== JSON.stringify(want)) { bad.push(set + ' item ' + (n + 1) + ' options'); }
        const lv = items[idx + 3].asMultipleChoiceItem().getChoices().map(function (c) { return c.getValue(); });
        if (JSON.stringify(lv) !== JSON.stringify(LEVELS[set])) { bad.push(set + ' item ' + (n + 1) + ' levels'); }
        n += 1; checked += 1;
      }
    }
  });
  const q = form.getItems(FormApp.ItemType.MULTIPLE_CHOICE)[0].asMultipleChoiceItem();
  q.getChoices().forEach(function (c) {
    const target = c.getPageNavigationType() === FormApp.PageNavigationType.GO_TO_PAGE ? c.getGotoPage().getTitle() : 'none';
    if (target !== 'About you (' + c.getValue() + ')') { bad.push('branch ' + c.getValue() + ' -> ' + target); }
  });
  const pages = {};
  form.getItems(FormApp.ItemType.PAGE_BREAK).forEach(function (p) { pages[p.getTitle()] = p.asPageBreakItem(); });
  ORDER.forEach(function (c, i) {
    if (i > 0) {
      const g = pages['About you (' + NAMES[c] + ')'].getGoToPage();
      if (!g || g.getTitle() !== 'Last question') { bad.push('end of ' + ORDER[i - 1] + ' does not go to Last question'); }
    }
  });
  Logger.log('checked ' + checked + ' item pages; ' + (bad.length ? 'PROBLEMS: ' + bad.join('; ') : 'all identical to DATA, branching ok'));
}
"""


def write_form(out, sheets):
    data = {s: [{"id": r["id"], "type": r["type"], "stimulus": r["stimulus"], "question": r["question"], "options": r["options"]}
                for r in rows] for s, rows in sheets.items()}
    n = sorted({len(v) for v in data.values()})
    gs = (APPS_SCRIPT.replace("__DATA__", json.dumps(data, ensure_ascii=False))
          .replace("__ORDER__", json.dumps(SETS)).replace("__NAMES__", json.dumps(NAMES, ensure_ascii=False))
          .replace("__LANGW__", json.dumps(LANG_WORD)).replace("__LEVELS__", json.dumps(LEVEL_LABELS))
          .replace("__DESCR__", json.dumps(DESCRIPTORS)).replace("__TITLE__", json.dumps("Test item survey 3 - All languages"))
          .replace("__N__", f"{n[0]}-{n[-1]}" if len(n) > 1 else str(n[0])).replace("__MINUTES__", "15-20"))
    (out / "build_form.gs").write_text(gs, encoding="utf-8")


if __name__ == "__main__":
    main()
