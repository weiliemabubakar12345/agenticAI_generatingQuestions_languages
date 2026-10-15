"""
Build data/vocab/zh_tocfl.csv from the supervisor's TOCFL 2.0 word list (xlsx, 7 level sheets).

    python tools/build_zh_tocfl.py <path-to-xlsx> [out.csv] [--hsk data/vocab/zh_project.csv]

Levels written (easiest first): TOCFL-N1, TOCFL-N2 (準備級 1-2, "Novice"), TOCFL-1 (入門級),
TOCFL-2 (基礎級), TOCFL-3 (進階級), TOCFL-4 (高階級), TOCFL-5 (流利級).

The list is in Traditional characters. Each entry is also written in Simplified form (OpenCC t2s)
so that zhs and zht items are checked against the same list. Entries such as "你/妳",
"車(子)" and "名字(˙ㄗ)" are expanded to their variants; bopomofo notes in brackets are dropped.
Needs: pip install openpyxl opencc-python-reimplemented

Three files are written next to each other (same words, same levels, different script):
    zht.csv        the whole list in Traditional (Taiwan standard)  -> used for lang zht
    zhs.csv        zht.csv converted to Simplified (OpenCC t2s, 著/着 by tw2s)  -> used for lang zhs
    zh_tocfl.csv   zht + zhs together (kept for the tools that use lang "zh")
Order of work: (1) build zht: TOCFL is written in Traditional and the HSK file lists Traditional forms for
most words, so those stay as the sources write them; an entry that only exists in Simplified is converted with
OpenCC s2tw (Taiwan standard; plain s2t gives rare forms such as 喫 and 麪). (2) convert zht to Simplified
with t2s, taking tw2s's decision only for 著/着 (tw2s alone turns 抬 into 擡; t2s alone leaves 著急; never tw2sp, which turns a Simplified 么 into 幺).
"""
import csv
import os
import re
import sys

import openpyxl

try:
    import opencc
    TW2S = opencc.OpenCC("tw2s")  # context aware for 著/着 only (see _Simplify)
    _T2S = opencc.OpenCC("t2s")
    S2TW = opencc.OpenCC("s2tw")
except ImportError:  # still works for zht, zhs just lacks the simplified forms
    TW2S = _T2S = S2TW = None

SHEETS = ["TOCFL-N1", "TOCFL-N2", "TOCFL-1", "TOCFL-2", "TOCFL-3", "TOCFL-4", "TOCFL-5"]
class _Simplify:
    """Traditional -> Simplified: plain t2s (character by character), except that 著 takes tw2s's reading.
    t2s leaves 著 alone (it is a valid Simplified character too), so 著急 would stay 著急 instead of 着急;
    tw2s reads the context (著急 -> 着急, 著名 -> 著名) but also reverses variants (抬 -> 擡), so only its
    著/着 decision is used."""
    @staticmethod
    def convert(text):
        a, b = _T2S.convert(text), TW2S.convert(text)
        if len(a) != len(b):
            return a
        return "".join("着" if (ca == "著" and cb == "着") else ca for ca, cb in zip(a, b))


T2S = _Simplify if TW2S else None
HAN = re.compile(r"[㐀-鿿]")
# project level -> representative TOCFL name, for words that come only from the HSK-based list
HSK_TO_TOCFL = {"HSK2-1": "TOCFL-N2", "HSK2-2": "TOCFL-N2", "HSK2-3": "TOCFL-2", "HSK2-4": "TOCFL-2",
                "HSK2-5": "TOCFL-4", "HSK2-6": "TOCFL-4", "HSK3-7": "TOCFL-5"}


def variants(cell: str):
    """Expand one cell into plain word forms."""
    cell = cell.replace("\n", "").strip()
    out = []
    for part in cell.split("/"):
        part = part.strip()
        # bracket holding no Chinese characters = pronunciation note: drop it
        part = re.sub(r"[(（]([^)）]*)[)）]",
                      lambda m: m.group(0) if HAN.search(m.group(1)) else "", part)
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(.*?)[(（]([^)）]+)[)）]", part)
        if m:  # 車(子) -> 車 and 車子
            out += [m.group(1), m.group(1) + m.group(2)]
        else:
            out.append(part)
    return [w for w in out if w and HAN.search(w)]


def write(path, rows):
    out, seen = [], set()
    for r in rows:
        if r not in seen:
            seen.add(r)
            out.append(r)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["Word", "Level"])
        wr.writerows(out)
    by = {}
    for _, lv in out:
        by[lv] = by.get(lv, 0) + 1
    print(f"wrote {len(out)} rows to {path}: {by}")
    return out


def main(src, dst="data/vocab/zh_tocfl.csv", hsk=None):
    wb = openpyxl.load_workbook(src, read_only=True)
    sheets = [ws for ws in wb][:7]
    zht, seen = [], set()  # (word as the TOCFL list writes it = Traditional, level)
    for level, ws in zip(SHEETS, sheets):
        col = 1 if ws.max_column == 4 else 0  # the first four sheets carry a "context" column
        for i, r in enumerate(ws.iter_rows(values_only=True)):
            if i == 0 or not r[col]:
                continue
            for w in variants(str(r[col])):
                if (w, level) not in seen:
                    seen.add((w, level))
                    zht.append((w, level))
    if hsk:
        # words that TOCFL has, in either script: a HSK entry matching one of these keeps the TOCFL level
        tocfl_words = {w for w, _ in zht} | {T2S.convert(w) for w, _ in zht}
        known = set(tocfl_words)
        with open(hsk, encoding="utf-8", newline="") as fh:
            hrows = [(r["Word"], HSK_TO_TOCFL.get(r["Level"])) for r in csv.DictReader(fh)]
        # Simplified halves of pairs: a Simplified word that some Traditional HSK entry converts to
        simp_images = {T2S.convert(w) for w, _ in hrows if T2S.convert(w) != w}
        trad_chars = {c for w, _ in zht for c in w}
        trad_chars |= {c for w, _ in hrows for c in w if T2S.convert(w) != w}
        added = skipped = converted = paired = both_forms = 0
        for w, lv in hrows:
            if not lv or w in known:
                continue
            if T2S.convert(w) in tocfl_words:
                skipped += 1  # variant form of a word TOCFL already has: TOCFL's level wins
                continue
            known.add(w)
            if T2S.convert(w) != w:      # Traditional entry: keep as the HSK file writes it
                zht.append((w, lv))
                added += 1
            elif w in simp_images:       # Simplified half of a pair: its Traditional entry is in the list
                paired += 1
            else:                        # Simplified or script-neutral with no Traditional entry: convert
                t = S2TW.convert(w)
                if t in tocfl_words:     # converted form is a TOCFL word: TOCFL's level wins
                    skipped += 1
                    continue
                zht.append((t, lv))
                added += 1
                converted += t != w
                # s2tw sometimes picks a rarer variant (拐杖 -> 柺杖). When every character of the original
                # also occurs in the Traditional entries, the original is valid Traditional too: keep both.
                if t != w and all(c in trad_chars for c in w):
                    zht.append((w, lv))
                    both_forms += 1
        print(f"added {added} words that only the HSK-based list has "
              f"(skipped {skipped} variant forms of TOCFL words; {converted} converted to Traditional with s2tw; "
              f"{paired} Simplified halves represented by their Traditional entry; {both_forms} also kept in their original form)")
    zhs = [(T2S.convert(w), lv) for w, lv in zht]
    folder = os.path.dirname(dst) or "."
    write(os.path.join(folder, "zht.csv"), zht)
    write(os.path.join(folder, "zhs.csv"), zhs)
    write(dst, zht + zhs)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    args = sys.argv[1:]
    hsk = None
    if "--hsk" in args:
        i = args.index("--hsk")
        hsk = args[i + 1]
        del args[i:i + 2]
    main(*args[:2], hsk=hsk)
