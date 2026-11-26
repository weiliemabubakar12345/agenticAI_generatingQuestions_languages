# damida - 2026-11-26 - new: fake Google Forms export for testing tools/score_survey_round2.py (no real responses involved)
"""
    python3 tests/fake_survey_round2.py ../paper_draft/survey_r2/PRIVATE_answer_key.json /tmp/fake      # writes /tmp/fake.xlsx and /tmp/fake.csv
    python3 tools/score_survey_round2.py --key ../paper_draft/survey_r2/PRIVATE_answer_key.json --responses /tmp/fake.xlsx --out /tmp/out

Simulated raters: one complete response per set, a second complete ZHS response (extra rater), and an incomplete EN response with an
EARLIER timestamp (must not become the primary rater). A simulated rater chooses the key and "Exactly one" with probability 0.85 when the
judge found the item content-valid and 0.2 otherwise; the level is the claimed one or one off. Column titles follow build_form.gs.
"""
import csv
import json
import random
import sys
import zipfile
from xml.sax.saxutils import escape

LV = {"en": ["L1: below CEFR A1", "L2: CEFR A1-A2", "L3: CEFR B1-B2", "L4: CEFR C1-C2"],
      "ja": ["L1: below JLPT N5", "L2: JLPT N5-N4", "L3: JLPT N3-N2", "L4: JLPT N1"],
      "ko": ["L1: below TOPIK 1", "L2: TOPIK 1-2", "L3: TOPIK 3-4", "L4: TOPIK 5-6"],
      "zhs": ["L1: HSK 1-2", "L2: HSK 3-4", "L3: HSK 5-6", "L4: HSK 7-9"],
      "zht": ["L1: TOCFL Novice 1-2", "L2: TOCFL Band A", "L3: TOCFL Band B", "L4: TOCFL Band C"]}
NAMES = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese - Simplified (简体)", "zht": "Chinese - Traditional (繁體)"}
WORD = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese", "zht": "Chinese"}


def main(key_path, out):
    K = json.load(open(key_path, encoding="utf-8"))
    head = ["Timestamp", "Which language or script would you like to review?"]
    for s in NAMES:
        t = s.upper()
        head += [f"{t} - How would you describe your {WORD[s]}?", f"{t} - Certificate or test level, if any (e.g. x)"]
        for i in range(1, sum(v["set"] == s for v in K.values()) + 1):
            head += [f"{t} Item {i} - Your answer", f"{t} Item {i} - How many options are correct?",
                     f"{t} Item {i} - Which level does this item fit best? (the level of {WORD[s]} needed to understand and solve it)"]
    head.append("Comments (optional; please mention the item number, e.g. a language error or an item with no correct answer)")
    rng = random.Random(1)

    def resp(s, ts, drop_last=False):
        r = {h: "" for h in head}
        r["Timestamp"], r[head[1]], t = ts, NAMES[s], s.upper()
        r[f"{t} - How would you describe your {WORD[s]}?"] = "Native speaker"
        ids = sorted(i for i, v in K.items() if v["set"] == s)
        for iid in ids:
            v, n = K[iid], int(iid[len(t):])
            j = v["judge"]
            ok = rng.random() < (0.85 if (j["grounded"] is True and j["single_answer"] is True) else 0.2)
            ans = v["key_shown"] if ok or rng.random() < 0.5 else rng.choice([c for c in "ABCD" if c != v["key_shown"]])
            r[f"{t} Item {n} - Your answer"] = ans + ". option"
            r[f"{t} Item {n} - How many options are correct?"] = "Exactly one" if ok else rng.choice(["None", "More than one", "Exactly one"])
            lv = min(4, max(1, v["claimed_level"] + rng.choice([0, 0, 0, 1, -1])))
            r[f"{t} Item {n} - Which level does this item fit best? (the level of {WORD[s]} needed to understand and solve it)"] = LV[s][lv - 1]
        if drop_last:
            r[f"{t} Item {len(ids)} - Your answer"] = ""
        return [r[h] for h in head]

    rows = [head, resp("en", 46350.1), resp("ja", 46350.2), resp("ko", 46350.3), resp("zhs", 46350.4), resp("zht", 46350.5),
            resp("zhs", 46351.0), resp("en", 46349.0, drop_last=True)]
    with open(out + ".csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    def cn(i):
        s, i = "", i + 1
        while i:
            i, rm = divmod(i - 1, 26)
            s = chr(65 + rm) + s
        return s

    x = ['<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>']
    for ri, row in enumerate(rows, 1):
        x.append(f'<row r="{ri}">')
        for ci, val in enumerate(row):
            if val == "":
                continue
            if ri > 1 and ci == 0:
                x.append(f'<c r="{cn(ci)}{ri}"><v>{val}</v></c>')
            else:
                x.append(f'<c r="{cn(ci)}{ri}" t="inlineStr"><is><t>{escape(str(val))}</t></is></c>')
        x.append("</row>")
    x.append("</sheetData></worksheet>")
    with zipfile.ZipFile(out + ".xlsx", "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", "".join(x))
    print("wrote", out + ".xlsx", out + ".csv", len(head), "columns")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
