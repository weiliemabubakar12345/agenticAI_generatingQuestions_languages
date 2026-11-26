# damida - 2026-11-26 - new: rewrite mixed-script zhs/zht items of data_release/*.jsonl and survey_r2 (short form) into the requested script
# damida - 2026-11-26 - edit: tidied; adds the wrong-conversion step (wrong_words) and is safe to run twice
"""
    ../.venv_lex/bin/python -B tools/fix_script_release.py [--dry]

Step 1  script: validator.item_checks.fix_script rewrites a zhs/zht item that contains characters of the other Chinese script. Only fields with such
        a character are converted; right-script variants (台, 吃, 群) are untouched.
Step 2  wrong word (zht only): validator.item_checks.wrong_words finds Traditional words that are wrong conversions (幹預 for 干預). They are recorded in
        "wrong_word"; the words in WORD_FIXES are corrected in the item (the item is then marked "wrong_word_fixed").

data_release/*.jsonl: changed items get "script_fixed" / "wrong_word_fixed": true and the original wording in "item_before_script_fix" /
"item_before_wrong_word_fix". The rules, reviewer, solver and judge verdicts and the bank flags are NOT recomputed; they describe the original wording.
survey_r2: survey_zht.csv and build_form.gs (short form, script fix only). The form that is already built is edited by edit_zht_script.gs.
Running the script twice changes nothing the second time.
"""
import copy
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from validator.item_checks import fix_script, script_hits, wrong_words  # noqa: E402

DRY = "--dry" in sys.argv
RELEASE = ROOT / "data_release"
SURVEY = ROOT.parent / "paper_draft" / "survey_r2"
FIELDS = ("stimulus", "question", "A", "B", "C", "D")
# wrong conversions that are corrected in the release (checked by hand; 精准 is also Mainland wording, Taiwan writes 精準)
WORD_FIXES = {"幹預": "干預", "精准": "精準", "標准": "標準"}


def item_text(item):
    return " ".join([item["text"], item["question"], *[o["content"] for o in item["options"]]])


def replace_words(item):
    """Apply WORD_FIXES to every field of the item in place; returns True when something changed."""
    changed = False
    for key in ("text", "question"):
        new = item[key]
        for a, b in WORD_FIXES.items():
            new = new.replace(a, b)
        changed |= new != item[key]
        item[key] = new
    for o in item["options"]:
        new = o["content"]
        for a, b in WORD_FIXES.items():
            new = new.replace(a, b)
        changed |= new != o["content"]
        o["content"] = new
    return changed


def fix_record(r):
    """Steps 1 and 2 on one release record (in place); returns the number of changes."""
    if r["lang"] not in ("zhs", "zht"):
        return 0
    n = 0
    before = copy.deepcopy(r["item"])
    if fix_script(r["item"], r["lang"]):
        r["script_fixed"] = True
        r.setdefault("item_before_script_fix", before)
        n += 1
    if r["lang"] == "zht":
        before = copy.deepcopy(r["item"])
        found = wrong_words(item_text(r["item"]))
        if found and replace_words(r["item"]):
            r["wrong_word_fixed"] = True
            r.setdefault("item_before_wrong_word_fix", before)
            n += 1
            found = wrong_words(item_text(r["item"]))
        if found:
            r["wrong_word"] = found
        else:
            r.pop("wrong_word", None)
    return n


def fix_release():
    for f in sorted(RELEASE.glob("round*.jsonl")):
        out, n = [], 0
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            n += fix_record(r) > 0
            out.append(json.dumps(r, ensure_ascii=False))
        print(f"{f.name}: {n} items changed")
        if not DRY:
            f.write_text("\n".join(out) + "\n", encoding="utf-8")


def fix_survey():
    """Script fix of the short-form Traditional items: survey_zht.csv and the DATA of build_form.gs."""
    path = SURVEY / "survey_zht.csv"
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    gs_path = SURVEY / "build_form.gs"
    gs = gs_path.read_text(encoding="utf-8")
    for r in rows:
        for k in FIELDS:
            old = r.get(k) or ""
            item = {"text": old, "question": "", "options": []}
            if old and fix_script(item, "zht"):
                new = item["text"]
                esc = lambda s: json.dumps(s, ensure_ascii=False)[1:-1]  # noqa: E731
                print(f"{r['id']} {k}: build_form.gs occurrences {gs.count(esc(old))}: {old[:24]!r} -> {new[:24]!r}")
                gs = gs.replace(esc(old), esc(new))
                r[k] = new
    if not DRY:
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\r\n")
            w.writeheader()
            w.writerows(rows)
        gs_path.write_text(gs, encoding="utf-8")
    left = [r["id"] for r in rows if script_hits(" ".join(r.get(k) or "" for k in FIELDS), "zht")["certain"]]
    print("survey_zht rows with a certain wrong-script character left:", left)


def main():
    fix_release()
    fix_survey()


if __name__ == "__main__":
    main()
