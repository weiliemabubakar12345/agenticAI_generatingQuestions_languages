"""
Strict vocabulary check of a Chinese item file: is EVERY word of the question and the options in the word list,
and none above the ceiling of the item's level?

    python tools/check_item_vocab.py exp/groundtruth/zh_items_levels_tocfl_strict.json

Uses validator.vocab (data/vocab/zh_tocfl.csv). Each character must be covered by a list entry whose easiest level is
at or below the ceiling of the item's `true_level` (validator.vocab.LEVEL_BANDS). Punctuation is ignored. Exit code 1 if any
text fails. Limit: a compound missing from the list that happens to split into listed single characters (动+物) passes;
read the printed segmentation if that matters.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from validator import vocab  # noqa: E402

R = vocab._RANK["zh"]
PUNCT = re.compile(r"[，。？！、：；“”,.?! ]")


def check(text, level):
    ceil = vocab.level_band("zh", level)[1]
    segs, unc = vocab._segment_ex(PUNCT.sub("", text), "zh")
    fails = [f"?{c}" for c in unc]
    shown = []
    for s, lv, _ in segs:
        shown.append(f"{s}[{lv[0].replace('TOCFL-', '')}]")
        if R[lv[0]] > R[ceil]:
            fails.append(f"{s}>{lv[0]}")
    return not fails, fails, " ".join(shown)


def main(path):
    items = json.loads(Path(path).read_text(encoding="utf-8"))["items"]
    bad = 0
    for it in items:
        lvl = int(it["true_level"])
        texts = [it["question"]] + [o["content"] for o in it["options"]]
        for t in texts:
            ok, fails, seg = check(t, lvl)
            if not ok:
                bad += 1
                print(f"FAIL {it['id']} L{lvl}: {t}  -> {fails}  [{seg}]")
    print(f"{len(items)} items, {bad} failing texts")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1])
