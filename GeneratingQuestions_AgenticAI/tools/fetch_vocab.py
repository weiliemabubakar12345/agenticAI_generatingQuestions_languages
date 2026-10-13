"""
Download the level vocabulary lists used by validator/vocab.py into data/vocab/.

Run once from the project root:   python tools/fetch_vocab.py

Sources (checked 2026-10-05):
  en, ko, zh : cleaned lists released with Re-RIGHT (Jeong et al., ACL 2026,
               github.com/jjhsnail0822/text-simplification, data/wordlist_{lang}.csv).
               en = CEFR, ko = TOPIK 1-6, zh = HSK 3.0.  Columns: Word,Level.
  ja         : github.com/elzup/jlpt-word-list (MIT; derived from tanos.co.uk).  Chosen
               over the Re-RIGHT Japanese list because it carries a reading column.
               Output columns: expression,reading,level.

LICENCE WARNING: the Re-RIGHT repository has no LICENSE file, and the licences of its
upstream sources (English Vocabulary Profile, NIKL 2017) were not verified. The JLPT list is
a community list, not an official one. Do not commit or redistribute data/vocab/ until that
is settled with the supervisor.
"""

import csv
import io
import sys
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "vocab"
RERIGHT = "https://raw.githubusercontent.com/jjhsnail0822/text-simplification/main/data/wordlist_{lang}.csv"
ELZUP = "https://raw.githubusercontent.com/elzup/jlpt-word-list/master/src/n{n}.csv"


def get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read().decode("utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "ko", "zh"):
        text = get(RERIGHT.format(lang=lang))
        (OUT / f"{lang}.csv").write_text(text, encoding="utf-8")
        print(f"{lang}: {len(text.splitlines()) - 1} rows -> data/vocab/{lang}.csv")

    rows = 0
    with open(OUT / "ja_jlpt.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["expression", "reading", "level"])
        for n in range(5, 0, -1):
            for row in csv.DictReader(io.StringIO(get(ELZUP.format(n=n)))):
                writer.writerow([row["expression"], row["reading"], f"N{n}"])
                rows += 1
    print(f"ja: {rows} rows -> data/vocab/ja_jlpt.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
