# edit: Spanish list (ELELex) -> data/vocab/es.csv; optional language arguments
"""
Download the level vocabulary lists used by validator/vocab.py into data/vocab/.

Run once from the project root:   python tools/fetch_vocab.py            (all lists)
                                  python tools/fetch_vocab.py es         (only the named ones: en ko zh ja es)

Sources (checked 2026-10-05):
  en, ko, zh : cleaned lists released with Re-RIGHT (Jeong et al., ACL 2026,
               github.com/jjhsnail0822/text-simplification, data/wordlist_{lang}.csv).
               en = CEFR, ko = TOPIK 1-6, zh = HSK 3.0.  Columns: Word,Level.
  ja         : github.com/elzup/jlpt-word-list (MIT; derived from tanos.co.uk).  Chosen
               over the Re-RIGHT Japanese list because it carries a reading column.
               Output columns: expression,reading,level.
  es         : ELELex (CEFRLex project, CENTAL, UCLouvain; cental.uclouvain.be/cefrlex/elelex), CC BY-NC-SA 4.0.
               14,290 lemma + part-of-speech entries with their frequency in A1-C1 textbooks and readers (no C2).
               A lemma gets the FIRST level in which it occurs (the CEFRLex convention), the easiest one over its
               parts of speech; proper nouns and numbers are left out; multiword lemmas are written with spaces
               ("a_el_aire_libre" -> "al aire libre").  Output columns: Word,Level.

LICENCE WARNING: the Re-RIGHT repository has no LICENSE file, and the licences of its
upstream sources (English Vocabulary Profile, NIKL 2017) were not verified. The JLPT list is
a community list, not an official one. Do not commit or redistribute data/vocab/ until that
is settled with the supervisor. ELELex is CC BY-NC-SA 4.0: non-commercial use, attribution, same licence for a
redistributed copy.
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


ELELEX = "https://cental.uclouvain.be/cefrlex/static/resources/es/ELELex.tsv"
ES_LEVELS = ["A1", "A2", "B1", "B2", "C1"]


def build_es(tsv_text: str):
    """ELELex rows -> sorted [(lemma, level)]: the first level with a frequency above zero, the easiest over the lemma's parts of speech."""
    best = {}
    for row in csv.DictReader(io.StringIO(tsv_text), delimiter="\t"):
        tag = (row.get("tag") or "").strip().upper()
        if tag.startswith("NP") or tag.startswith("Z"):           # proper nouns, numbers
            continue
        word = " ".join((row.get("word") or "").replace("_", " ").split()).lower()
        word = f" {word} ".replace(" a el ", " al ").replace(" de el ", " del ").strip()   # FreeLing splits the contractions
        if not word or not any(c.isalpha() for c in word):
            continue
        rank = next((i for i, lv in enumerate(ES_LEVELS) if float(row.get(f"level_freq@{lv.lower()}") or 0) > 0), None)
        if rank is not None and rank < best.get(word, 99):
            best[word] = rank
    return sorted((w, ES_LEVELS[r]) for w, r in best.items())


def main(argv=None) -> int:
    known = ("en", "ko", "zh", "ja", "es")
    want = [a for a in (argv or []) if a in known] or list(known)
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "ko", "zh"):
        if lang not in want:
            continue
        text = get(RERIGHT.format(lang=lang))
        (OUT / f"{lang}.csv").write_text(text, encoding="utf-8")
        print(f"{lang}: {len(text.splitlines()) - 1} rows -> data/vocab/{lang}.csv")

    if "es" in want:
        es_rows = build_es(get(ELELEX))
        with open(OUT / "es.csv", "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Word", "Level"])
            writer.writerows(es_rows)
        print(f"es: {len(es_rows)} rows -> data/vocab/es.csv")

    if "ja" not in want:
        return 0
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
    sys.exit(main(sys.argv[1:]))
