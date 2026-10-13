"""
Offline vocabulary check of already-generated items. No model, no GPU, no network.

    python tools/check_vocab.py exp/v2_noeval/ja_items.json exp/v3_en/en_items.json ...

For every item it looks the stimulus up in the level word list (validator/vocab.py) and
reports ok / above_level / unknown / reading_mismatch. This is the baseline to compare the
LLM reviewer against: it shows how much a plain lookup already catches, and what it cannot.
"""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from validator import vocab  # noqa: E402


def as_item(d):
    options = [SimpleNamespace(**{k: o.get(k) for k in ("key", "content")}) for o in d["options"]]
    return SimpleNamespace(text=d["text"], section=d.get("section", "listening"),
                           options=options, correct_answer=d["correct_answer"])


def main(paths):
    total = Counter()
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        lang, level = data["lang"], data["level"]
        if not vocab.available(lang):
            print(f"{p}: no word list installed for {lang}; run tools/fetch_vocab.py")
            continue
        counts, flagged = Counter(), []
        for d in data["items"]:
            facts = vocab.item_facts(as_item(d), lang, level)
            f = vocab.flag(facts)
            counts[f] += 1
            if f != "ok":
                flagged.append((d["section"], d["text"], f, facts["status"], facts.get("hardest_level"),
                                [t["token"] for t in facts.get("tokens", [])], facts.get("unknown")))
        total.update(counts)
        n = len(data["items"])
        print(f"\n{p}  [{lang} L{level}, target {vocab.target_level(lang, level)}]  items={n}  "
              + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        for row in flagged:
            print("   ", row)
    print("\nALL FILES:", dict(total))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
