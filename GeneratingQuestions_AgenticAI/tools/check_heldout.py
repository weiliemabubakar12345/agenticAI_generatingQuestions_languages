"""
Held-out test of the level gate (no LLM, no network): how often does the code DECIDE, and is it right?

    python tools/check_heldout.py exp/groundtruth/heldout_words.csv
    python tools/check_heldout.py exp/groundtruth/heldout_words.csv --out exp/groundtruth/heldout_report.csv
    python tools/check_heldout.py exp/groundtruth/heldout_en.csv --lang en
    python tools/check_heldout.py exp/groundtruth/heldout_ko.csv --lang ko

Input CSV (UTF-8), one word per row, columns:
    word        the stimulus as shown to the learner, e.g. 先生
    exam_level  where an EXTERNAL source placed it, on the language's own scale (NOT from our list):
                ja N5..N1   en A1..C2   ko TOPIK1..TOPIK6   zh HSK1..HSK6
                or a project level L1..L4 when a native speaker/teacher labels it directly
    source      where you got it (exam paper, textbook, teacher), so a reader can check it
A template with one example row is written to exp/groundtruth/heldout_words.template.csv.

WHY IT MUST BE HELD OUT: if the words come from the same list the gate uses, coverage is 100%
by construction and the result says nothing. Take them from official sample papers, textbooks
or a teacher's list, and pick words WITHOUT first checking whether our list has them.

Each word is checked against every project level 1-4 (bands in validator/vocab.py). Expected:
    claimed level == true level -> ok;  claimed < true -> above_level;  claimed > true -> below_level
Reported: share the code decides (not 'unknown'), accuracy among decided, and the words it
abstains on or gets wrong. Nothing here edits files other than the report you ask for.
"""
import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from validator import vocab  # noqa: E402

def true_level(lang, exam_level):
    """Project level whose band (vocab.LEVEL_BANDS) contains the exam level; None if none does.
    A label written directly as a project level (L1..L4, e.g. by a native speaker) is used as is."""
    if re.fullmatch(r"L[1-4]", exam_level):
        return int(exam_level[1])
    rank = vocab._RANK[lang]
    for lv, (floor, ceil) in vocab.LEVEL_BANDS[lang].items():
        lo = rank[floor] if floor else 0
        if lo <= rank[exam_level] <= rank[ceil]:
            return lv
    return None


TEMPLATE = ROOT / "exp" / "groundtruth" / "heldout_words.template.csv"


def expected(true, claimed):
    return "ok" if claimed == true else ("above_level" if claimed < true else "below_level")


def write_template():
    if TEMPLATE.exists():
        return
    TEMPLATE.parent.mkdir(parents=True, exist_ok=True)
    with open(TEMPLATE, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["word", "exam_level", "source"])
        w.writerow(["先生", "N5", "EXAMPLE ROW - replace with your own words and source"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv_file")
    ap.add_argument("--lang", default="ja", choices=["ja", "en", "ko", "zh"])
    ap.add_argument("--out", default=None, help="write one row per (word, claimed level) to this CSV")
    args = ap.parse_args()
    write_template()
    lang = args.lang
    if not vocab.available(lang):
        sys.exit(f"No {lang} word list installed (data/vocab).")

    words = []
    with open(args.csv_file, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            w, lv = (row.get("word") or "").strip(), (row.get("exam_level") or "").strip().upper()
            if not w:
                continue
            if not re.fullmatch(r"L[1-4]", lv) and (lv not in vocab._RANK[lang] or true_level(lang, lv) is None):
                sys.exit(f"Bad exam_level {lv!r} for {w!r}; use one of {list(vocab._ORDER[lang])} "
                         f"(a level outside the project bands cannot be placed).")
            if "EXAMPLE" in (row.get("source") or "").upper():
                print(f"skipping example row: {w}")
                continue
            words.append((w, lv, (row.get("source") or "").strip()))
    if not words:
        sys.exit("No words found.")

    cells = []
    for w, lv, src in words:
        t = true_level(lang, lv)
        for claim in (1, 2, 3, 4):
            f = vocab.check_text(w, lang, claim)
            got = vocab.flag(f)
            exp = expected(t, claim)
            verdict = "undecided" if got == "unknown" else ("right" if got == exp else "wrong")
            cells.append({"word": w, "exam_level": lv, "true_level": t, "claimed": claim, "expected": exp,
                          "flag": got, "status": f.get("status"), "hardest": f.get("hardest_level"),
                          "result": verdict, "source": src})

    n = len(cells)
    cnt = Counter(c["result"] for c in cells)
    decided = cnt["right"] + cnt["wrong"]
    undecided_words = sorted({c["word"] for c in cells if c["result"] == "undecided"})
    print(f"\nwords: {len(words)}   cells (word x claimed level): {n}")
    print(f"decided by code : {decided}/{n} = {100 * decided / n:.0f}%")
    print(f"  right         : {cnt['right']}")
    print(f"  wrong         : {cnt['wrong']}" + (f"   accuracy among decided = {100 * cnt['right'] / decided:.0f}%" if decided else ""))
    print(f"undecided       : {cnt['undecided']}   ({len(undecided_words)} words)")

    print("\nBy the word's exam level (decided share / wrong):")
    for lv in list(vocab._ORDER[lang]) + ["L1", "L2", "L3", "L4"]:
        sel = [c for c in cells if c["exam_level"] == lv]
        if not sel:
            continue
        d = sum(c["result"] != "undecided" for c in sel)
        wr = sum(c["result"] == "wrong" for c in sel)
        print(f"  {lv}: {d}/{len(sel)} decided, {wr} wrong")

    if undecided_words:
        print("\nWords the code cannot decide:", ", ".join(undecided_words))
    bad = [c for c in cells if c["result"] == "wrong"]
    if bad:
        print("\nWRONG cells (list or band disagrees with the external level):")
        for c in bad:
            print(f"  {c['word']} exam {c['exam_level']} claim L{c['claimed']}: want {c['expected']}, "
                  f"got {c['flag']} (hardest {c['hardest']})  [{c['source']}]")
    print("\nWith fewer than ~30 words treat every percentage as a direction, not a rate.")

    if args.out:
        with open(args.out, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cells[0].keys()))
            w.writeheader()
            w.writerows(cells)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
