"""
Code-only test of the level gate, no LLM and no network.

    python tools/check_bands.py

Every ground-truth item is checked against EVERY project level 1-4 (the bands in
validator/vocab.py LEVEL_BANDS). Expected flag per cell, from the item's TRUE project level:
    claimed level == true level -> ok
    claimed level <  true level -> above_level   (the word is harder than the claim)
    claimed level >  true level -> below_level   (the word is easier than the claim)
A flag of "unknown" means the list cannot decide; it is counted separately, never as a pass.

The TRUE project level of each word comes from where the exam placed it, mapped through the
same proposed bands (N5->1, N4->2, N3/N2->3, N1->4). Easy words (学校/水/先生) are N5 -> 1.
Exam placement and the word list disagree for some words (see ja_levels_meta.json), so a
wrong cell here is information about the list, not necessarily a bug.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validator import vocab  # noqa: E402
from review_levels import as_item  # noqa: E402

GT = ROOT / "exp" / "groundtruth"
TRUE_LEVEL = {"N5": 1, "N4": 2, "N3": 3, "N2": 3, "N1": 4}


def true_level(item_id):
    tail = item_id.rsplit("_", 1)[-1]
    if tail in TRUE_LEVEL:
        return TRUE_LEVEL[tail]
    if "_easy_" in item_id:
        return 1
    return None


def expected(true, claimed):
    return "ok" if claimed == true else ("above_level" if claimed < true else "below_level")


def main():
    if not vocab.available("ja"):
        print("No Japanese word list installed (data/vocab). Nothing to test.")
        return
    items = []
    for name in ("ja_items_levels.json", "ja_items_easy.json"):
        items += json.loads((GT / name).read_text(encoding="utf-8"))["items"]

    print("bands:", {lv: "-".join(dict.fromkeys(b)) for lv, b in vocab.LEVEL_BANDS["ja"].items()})
    print(f"\n{'item':12} {'true':4} | " + " | ".join(f"claim L{lv}" .ljust(22) for lv in (1, 2, 3, 4)))
    tally = {"right": 0, "wrong": 0, "undecided": 0}
    wrong = []
    for d in items:
        t = true_level(d["id"])
        cells = []
        for lv in (1, 2, 3, 4):
            facts = vocab.item_facts(as_item(d), "ja", lv)
            got = vocab.flag(facts)
            exp = expected(t, lv)
            if got == "unknown":
                mark, key = "?", "undecided"
            elif got == exp:
                mark, key = "ok", "right"
            else:
                mark, key = "WRONG", "wrong"
                wrong.append((d["id"], d["text"], lv, exp, got, facts.get("hardest_level"), facts["status"]))
            tally[key] += 1
            cells.append(f"{got} (want {exp}) {mark}".ljust(22))
        print(f"{d['id']:12} L{t}   | " + " | ".join(cells))
    print(f"\nright {tally['right']}  wrong {tally['wrong']}  undecided {tally['undecided']}  "
          f"of {sum(tally.values())} cells")
    for w in wrong:
        print("  WRONG:", w)


if __name__ == "__main__":
    main()
