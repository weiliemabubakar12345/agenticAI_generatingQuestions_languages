# damida - 2026-11-17 - new: optional vocabulary hint for the generator prompt (Chinese), from the code gate's own word lists
"""
Vocabulary grounding of the generator (switched on with the environment variable GENQ_VOCAB_HINT=zhs,zht).

For the requested project level, a random sample of words from the code gate's list levels of that
level band (validator.vocab.LEVEL_BANDS) is appended to the template prompt, with the instruction to
build the item mainly from this vocabulary and to avoid words of a higher level. The list is the same
one the code gate uses to flag out-of-level words, so the generator is told what the validator checks.
Everything else in the prompt (template, JSON schema) is unchanged. Off by default.
"""

import csv
import os
import random
from functools import lru_cache

from validator.vocab import LEVEL_BANDS, VOCAB_DIR, _ORDER

SAMPLE = int(os.environ.get("GENQ_VOCAB_HINT_N", "80"))

_TEXT = {  # (header, instruction) in the script of the template
    "zhs": ("【词汇参考】", "本题的词汇应主要取自下列词语（{band}），不得使用超出该等级范围的词语：\n{words}\n"),
    "zht": ("【詞彙參考】", "本題的詞彙應主要取自下列詞語（{band}），不得使用超出該等級範圍的詞語：\n{words}\n"),
}


def enabled(lang: str) -> bool:
    return lang in {x.strip() for x in os.environ.get("GENQ_VOCAB_HINT", "").split(",") if x.strip()}


@lru_cache(maxsize=None)
def _words(lang: str, level: int):
    floor, ceil = LEVEL_BANDS[lang][level]
    order = _ORDER[lang]
    lo = order.index(floor) if floor else 0
    hi = order.index(ceil)
    keep = set(order[lo:hi + 1])
    out = []
    with open(VOCAB_DIR / f"{lang}.csv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            w = (row.get("Word") or "").strip()
            if row.get("Level") in keep and w and not any(c in w for c in "～〜…/（）()") \
                    and (level <= 2 or len(w) >= 2):  # L3-L4: whole words, no single characters
                out.append(w)
    return tuple(dict.fromkeys(out)), f"{order[lo]}–{order[hi]}" if lo != hi else order[lo]


def hint(lang: str, level: int):
    """(text to append, list of sampled words) or ("", [])."""
    if not enabled(lang) or lang not in _TEXT:
        return "", []
    words, band = _words(lang, level)
    picked = random.sample(words, min(SAMPLE, len(words)))
    head, body = _TEXT[lang]
    return "\n\n" + head + body.format(band=band, words="、".join(picked)), picked
