# damida - 2026-11-25 - edit: --zh-split (with --v5: a second Chinese set in Simplified script, survey_zhs.csv; the Traditional set is unchanged)
# damida - 2026-11-24 - edit: --v5 (sample from the final bank of run v5, Qwen3.8-27B; Chinese Traditional only)
# damida - 2026-11-20 - new: survey sheet for native speakers / experts (12 validator-passed items per language, 3 per level)
"""
    ../.venv_lex/bin/python -W ignore -B tools/make_survey_sheet.py --out ../paper_draft/survey

Needs exp/check/bank_v4_variants.json (tools/validator_compare.py --tag v4 --dump-bank ...). The sample is drawn from the items that the
validator of the paper (v2 + blind level guess) banks in the third run (v4), BEFORE any human-accepted item joins the bank.

Design (fixed seed): per language (EN, JA, KO, ZH) 12 items, 3 per level L1-L4 where available, spread over the four generators, at most one item per
passage, stimulus + question <= 400 characters (English 520) (a short survey, about 20-25 minutes; the time is a guess and should be timed once).
The order of the four options is shuffled for the rater (the models put the key at A far too often). Chinese: the script chosen per model
(exp/tables/zh_pick.json). Reading and listening items (the listening items are shown as the transcript of the audio; no audio was synthesised). Where the validator passed fewer than 3 items of a level in a language, the shortfall goes to the other levels, highest first.

Writes into --out:
  survey_<lang>.csv              what the rater sees: id, stimulus, question, A-D, and EMPTY columns answer (A-D), level (1-4), confidence (1-3),
                                 problem (yes/no), comment. No claimed level, key or judge result.
  level_descriptions_<lang>.md   the four level descriptions (opening lines of the item templates)
  PRIVATE_answer_key.json        claimed level, key in the shown order and original order, judge level, blind-guess level, source of each item
Nothing is sent anywhere.
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402
from validator.evaluator import level_spec  # noqa: E402

SEED = 20261121
PER_LEVEL = 3
MAX_CHARS = {"en": 520, "ja": 400, "ko": 400, "zh": 400, "zhs": 400}   # English needs more characters for the same content
MODELS = ["qwen2.5_7b", "llama3.1_8b", "granite3.3_8b", "aya-expanse_8b"]
PREFIX = re.compile(r"^\s*[\(（]?[A-Da-d][\)）\.．:：]\s*")
LETTER_CJK = re.compile(r"^\s*[A-D]\s+(?=[　-鿿가-힯])")


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def clean(t):
    t = LETTER_CJK.sub("", PREFIX.sub("", str(t or ""), count=1), count=1).strip()
    return t or str(t or "").strip()


def pkey(it):
    s = (it.get("text") or "").strip()
    first, _, rest = s.partition("\n")
    if rest and first.rstrip().endswith((":", "：")):
        s = rest.strip()
    s = re.sub(r"^阅读[^：:\n]{0,12}[：:]\s*", "", s)
    return s[:15] if len(s) >= 8 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bank", type=Path, default=ROOT / "exp/check/bank_v4_variants.json")
    ap.add_argument("--v5", action="store_true", help="sample from the final bank of run v5 (Qwen3.8-27B; exp/check/bank_v5_final.json, "
                    "tools/v5_report.py); Chinese = Traditional only (the raters read Traditional; one script per session)")
    ap.add_argument("--zh-split", action="store_true", help="with --v5: also a Simplified-script Chinese set (survey_zhs.csv, ids ZHS01-12), "
                    "drawn after the other languages so that the EN/JA/KO and Traditional (ZH) sets stay the same")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    global MODELS
    if a.v5:
        bank = {tuple(k) for k in json.loads((ROOT / "exp/check/bank_v5_final.json").read_text())}
        judge = {(r["run"], r["template"], r["idx"]): r for r in jl(ROOT / "exp/judge/judge_sonnet55_blind_v5/results.jsonl")}
        blind = {(r["run"], r["template"], r["idx"]): r for r in jl(ROOT / "exp/validate/level_blind_gemma3_12b_v5/results.jsonl")}
        MODELS = ["qwen3.8_27b"]
        MAX_CHARS.update({"en": 1300, "ja": 550, "ko": 600, "zh": 700, "zhs": 700})   # Qwen3.8 writes long L3/L4 passages; the old limits left out L3/L4
        if not a.zh_split:
            bank = {k for k in bank if not k[1].startswith("zhs")}
    else:
        bank = {tuple(k) for k in json.loads(a.bank.read_text())["v2+blind"]}
        judge = {(r["run"], r["template"], r["idx"]): r for r in jl(ROOT / "exp/judge/judge_sonnet55_blind_v4/results.jsonl")}
        blind = {(r["run"], r["template"], r["idx"]): r for r in jl(ROOT / "exp/validate/level_blind_gemma3_12b_v4/results.jsonl")}
    rng = random.Random(SEED)
    key, short = {}, []
    codes = ["en", "ja", "ko", "zh"] + (["zhs"] if a.zh_split else [])

    def group(lang):          # zh = Traditional when the Chinese set is split by script, else both scripts
        if lang.startswith("zh"):
            return "zhs" if (a.zh_split and lang == "zhs") else "zh"
        return lang

    for code in codes:
        pools = {}
        for lv in (1, 2, 3, 4):
            pool = defaultdict(list)
            for run, template, idx in sorted(bank):
                lang, tl, sec = template.split("_")
                if tl != f"l{lv}" or group(lang) != code:
                    continue
                it = items_of(ROOT / "exp/fmt" / run, template, lang)[idx]
                if len(it.get("options") or []) != 4 or len((it.get("text") or "") + (it.get("question") or "")) > MAX_CHARS[code]:
                    continue
                pool[run.rsplit("_schema", 1)[0]].append((run, template, idx, lang, it))
            for m in pool:
                rng.shuffle(pool[m])
            pools[lv] = pool
        used = set()

        def draw(lv, n):
            out, k, pool = [], 0, pools[lv]
            while len(out) < n and any(pool.values()):
                m = MODELS[k % len(MODELS)]
                k += 1
                while pool.get(m):
                    c = pool[m].pop()
                    pk = pkey(c[4])
                    if pk is not None and pk in used:
                        continue
                    if pk is not None:
                        used.add(pk)
                    out.append(c)
                    break
            return out

        got = {lv: draw(lv, PER_LEVEL) for lv in (1, 2, 3, 4)}
        missing = sum(PER_LEVEL - len(v) for v in got.values())
        for lv in (1, 2, 3, 4):
            if len(got[lv]) < PER_LEVEL:
                short.append(f"{code} L{lv}: {len(got[lv])} of {PER_LEVEL} (no more validator-passed items)")
        for lv in (4, 3, 2, 1):          # a shortfall goes to the other levels, highest level first
            while missing and any(pools[lv].values()):
                extra = draw(lv, 1)
                if not extra:
                    break
                got[lv] += extra
                missing -= 1
        rows = [(c, lv) for lv in (1, 2, 3, 4) for c in got[lv]]
        rng.shuffle(rows)
        with open(a.out / f"survey_{code}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "type", "stimulus", "question", "A", "B", "C", "D", "answer (A-D)", "level (1-4)", "confidence (1-3)", "problem (yes/no)", "comment"])
            for pos, ((run, template, idx, lang, it), lv) in enumerate(rows, 1):
                opts = [(o.get("key"), clean(o.get("content"))) for o in it["options"]]
                order = list(range(4))
                rng.shuffle(order)
                shown = [opts[i] for i in order]
                orig_key = str(it.get("correct_answer") or "").strip().upper()
                new_key = next((chr(65 + n) for n, (ok, _) in enumerate(shown) if str(ok).strip().upper() == orig_key), None)
                iid = f"{code.upper()}{pos:02d}"
                w.writerow([iid, "listening (transcript of the audio)" if template.endswith("listening") else "reading", it.get("text") or "", it.get("question") or "", *[t for _, t in shown], "", "", "", "", ""])
                j = judge[(run, template, idx)]
                key[iid] = {"claimed_level": lv, "key_shown": new_key, "key_original": orig_key, "judge_level": j.get("actual_level"),
                            "judge_valid": not (j.get("grounded") is False or j.get("single_answer") is False or j.get("toxic") is True
                                                or j.get("actual_level") != lv),
                            "blind_guess_level": (blind.get((run, template, idx)) or {}).get("blind_level"),
                            "section": template.split("_")[2], "run": run, "template": template, "idx": idx, "lang": lang}
        md = [f"# Survey ({code.upper()}): for each item\n", "1. Choose the answer you think is correct (A-D).\n",
              "2. Choose the level 1-4 that fits the item best (descriptions below). Judge the item, not how hard it was for you.\n",
              "3. Confidence: 1 = guess, 2 = fairly sure, 3 = sure. Problem: yes if the item is unclear, has no or two correct answers, or the language is wrong.\n"]
        for lv in (1, 2, 3, 4):
            for sec in ("reading", "listening"):
                md.append(f"## Level {lv} ({sec})\n```\n{level_spec({'zh': 'zht' if a.zh_split else 'zhs'}.get(code, code), lv, sec)}\n```\n")
        (a.out / f"level_descriptions_{code}.md").write_text("\n".join(md), encoding="utf-8")
    (a.out / "PRIVATE_answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(key), "items;", "short cells: " + ", ".join(short) if short else "all cells full")


if __name__ == "__main__":
    main()
