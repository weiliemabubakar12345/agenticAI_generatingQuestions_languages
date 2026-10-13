"""
Build data/vocab/zh_project.csv: the Chinese level list that matches the supervisor's prompts.

    python tools/build_zh_list.py

loc/prompts/zhs and zht define the project levels as
    L1 = HSK 2.0 levels 1-2   L2 = HSK 2.0 levels 3-4   L3 = HSK 2.0 levels 5-6   L4 = HSK 3.0 levels 7-9
which mixes two standards, so neither plain HSK 2.0 nor the HSK 3.0 file in data/vocab/zh.csv fits.
Source: github.com/drkameleon/complete-hsk-vocabulary (MIT), complete.min.json, which lists the HSK 2.0 and 3.0
level of every word. Rule, in this order:
    word has a HSK 2.0 level      -> level "HSK2-<n>"   (easiest 2.0 level if several)
    else HSK 3.0 level 7-9        -> level "HSK3-7"
    else (only HSK 3.0 levels 1-6)-> NOT listed. The supervisor's definition does not place these words,
                                     so the code reports them as unknown instead of guessing.
Both the simplified form and the traditional forms of each word are written, so zht input is found too.
"""
import csv
import json
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/drkameleon/complete-hsk-vocabulary/main/complete.min.json"
OUT = Path(__file__).resolve().parent.parent / "data" / "vocab" / "zh_project.csv"


def main():
    with urllib.request.urlopen(URL, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows, skipped = [], 0
    for e in data:
        old = sorted(int(x[1:]) for x in e["l"] if x[0] == "o")
        new = sorted(int(x[1:]) for x in e["l"] if x[0] == "n")
        if old:
            level = f"HSK2-{old[0]}"
        elif new and new[0] >= 7:
            level = "HSK3-7"
        else:
            skipped += 1
            continue
        forms = {e["s"]} | {f["t"] for f in e.get("f", []) if f.get("t")}
        rows += [(w, level) for w in sorted(forms)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Word", "Level"])
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}; {skipped} words only in HSK 3.0 levels 1-6 left unlisted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
