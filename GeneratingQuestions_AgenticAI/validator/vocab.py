"""
Level vocabulary lookup for the validator (code gate).

WHAT THIS IS: a deterministic lookup of a word against a published level word list
(JLPT / CEFR / TOPIK / HSK; Spanish: ELELex, CEFR A1-C1). It turns "is this word at the right level?" from an opinion
the reviewer model has to guess into a FACT it is handed. It is not a judge: a word absent
from the list is reported as absent, not as wrong, because the lists are incomplete.

WHAT THIS IS NOT: proof of correctness. A word can be in the list and still have a wrong
reading, and a perfectly good word can be missing. The lists are community or research
releases (see tools/fetch_vocab.py for provenance and the licence warning).

Level mapping (LEVEL_BANDS): set by the supervisor for L1/L2 (L1 below the standard scale, L2 = its
first two levels, Chinese = TOCFL); L3/L4 and English L1/L2 are still this project's reading.
Older note: What loc/prompts states: level 3 = "CEFR B / JLPT N3-N2", level 4 = "CEFR C /
JLPT N1+"; level 1 is only "ACTFL Novice" and level 2 "CEFR A (A1-A2)". So Japanese levels 3
and 4 are taken from the prompts, while level 1 = N5 and level 2 = N4 are this project's
inference. A level is a BAND [floor, ceiling]: the hardest word must not exceed the ceiling
(above_level) and must reach the floor (below_level). Change it in one place here.

Limits of the floor: it looks at vocabulary only. A grammar item can legitimately test a
higher level with easy words, so below_level is evidence about the words, not a verdict.

The module never raises on missing data: if a list is not installed, facts come back with
available=False and the pipeline carries on exactly as before.
"""

import csv
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

VOCAB_DIR = Path(os.environ.get("VOCAB_DIR") or Path(__file__).resolve().parent.parent / "data" / "vocab")

# Project level -> (floor, ceiling) on the language's scale, easiest first. PROPOSED, unconfirmed
# (see module docstring). A floor of None means "no lower bound" (not yet decided for that
# language; only Japanese has been looked at).
LEVEL_BANDS = {
    # SUPERVISOR'S MAPPING (Oct 2026): L1 = BELOW the standard scale, L2 = its first two levels.
    # No word list exists below N5 / TOPIK 1 / A1, so an L1 band is (no floor, ceiling = lowest
    # list level): the gate can flag words ABOVE the lowest level but cannot tell "N5" from
    # "below N5". That is a limit of the lists, not of the code.
    "ja": {1: (None, "N5"), 2: ("N5", "N4"), 3: ("N3", "N2"), 4: ("N1", "N1")},
    # en: L1 "below A1" is the analogous reading (the supervisor named only JLPT and TOPIK) - to confirm.
    "en": {1: (None, "A1"), 2: ("A1", "A2"), 3: ("B1", "B2"), 4: ("C1", "C2")},
    "ko": {1: (None, "TOPIK1"), 2: ("TOPIK1", "TOPIK2"), 3: ("TOPIK3", "TOPIK4"), 4: ("TOPIK5", "TOPIK6")},
    # es: the same CEFR reading as en (not confirmed by the supervisor). The list (ELELex, data/vocab/es.csv, built by
    # tools/fetch_vocab.py es) stops at C1, so band 4 holds C1 words only.
    "es": {1: (None, "A1"), 2: ("A1", "A2"), 3: ("B1", "B2"), 4: ("C1", "C2")},
    # zh: the supervisor's TOCFL 2.0 list plus the HSK-only words (data/vocab/zh_tocfl.csv, built by
    # tools/build_zh_tocfl.py --hsk ...; TOCFL wins where both lists have a word).
    # L1 = Novice 1-2 (preparatory, below Band A), L2 = Band A (levels 1-2), L3 = Band B (3-4),
    # L4 = Band C (level 5). Matches the "TOCFL Novice / Band A / B / C" wording in loc/prompts/zh*.
    "zh": {1: (None, "TOCFL-N2"), 2: ("TOCFL-1", "TOCFL-2"), 3: ("TOCFL-3", "TOCFL-4"), 4: ("TOCFL-5", "TOCFL-5")},
}

# zhs (Simplified) and zht (Traditional) share the zh bands and level order; only the word list differs.
LEVEL_BANDS["zhs"] = LEVEL_BANDS["zht"] = LEVEL_BANDS["zh"]

# Kept for callers that only know a single target: the ceiling of each band.
LEVEL_SCALE = {lang: {lv: band[1] for lv, band in bands.items()}
               for lang, bands in LEVEL_BANDS.items()}

# Easiest first. A smaller rank means an easier word.
_ORDER = {
    "ja": ["N5", "N4", "N3", "N2", "N1"],
    "en": ["A1", "A2", "B1", "B2", "C1", "C2"],
    "ko": ["TOPIK1", "TOPIK2", "TOPIK3", "TOPIK4", "TOPIK5", "TOPIK6"],
    "es": ["A1", "A2", "B1", "B2", "C1", "C2"],
    "zh": ["TOCFL-N1", "TOCFL-N2", "TOCFL-1", "TOCFL-2", "TOCFL-3", "TOCFL-4", "TOCFL-5"],
}
_ORDER["zhs"] = _ORDER["zht"] = _ORDER["zh"]
_RANK = {lang: {name: i for i, name in enumerate(names)} for lang, names in _ORDER.items()}

SUPPORTED = tuple(_ORDER)
_MAX_SEGMENT = 8  # longest list entry tried when cutting an unspaced phrase


def target_level(lang: str, level: int):
    """Ceiling of the band for a project level (the old single-target view)."""
    return LEVEL_SCALE.get(lang, {}).get(level)


def level_band(lang: str, level: int):
    """(floor, ceiling) for a project level, or (None, None) when the level is unmapped."""
    return LEVEL_BANDS.get(lang, {}).get(level, (None, None))


def _kata_to_hira(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def _norm(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip()
    text = text.replace("～", "").replace("〜", "").replace(" ", "")
    if lang in ("en", "es"):
        text = unicodedata.normalize("NFKC", text).lower()
    return text


@lru_cache(maxsize=None)
def _load(lang: str):
    """Return {'by_word': {key: set(levels)}, 'by_reading': {...}, 'readings': {...}} or None."""
    # zh uses the supervisor's TOCFL list plus the HSK-only words (see tools/build_zh_tocfl.py):
    # zhs -> zhs.csv (Simplified only), zht -> zht.csv (Traditional only), zh -> zh_tocfl.csv (both scripts)
    path = VOCAB_DIR / {"ja": "ja_jlpt.csv", "zh": "zh_tocfl.csv"}.get(lang, f"{lang}.csv")
    if lang not in SUPPORTED or not path.exists():
        return None
    by_word, by_reading, readings = {}, {}, {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if lang == "ja":
                word, level = row["expression"], row["level"]
                key = _norm(word, lang)
                if not key:
                    continue
                by_word.setdefault(key, set()).add(level)
                for reading in re.split(r"\s*[;；、,]\s*", row["reading"]):
                    reading = _kata_to_hira(_norm(reading, lang))
                    if reading:
                        # the list writes verbal nouns with their verb: 食事 -> しょくじする
                        forms = {reading}
                        if reading.endswith("する") and len(reading) > 3:
                            forms.add(reading[:-2])
                        for form in forms:
                            readings.setdefault(key, set()).add(form)
                            by_reading.setdefault(form, set()).add(level)
            else:
                key = _norm(row["Word"], lang)
                if key:
                    by_word.setdefault(key, set()).add(row["Level"])
    _apply_overrides(lang, by_word, by_reading)
    return {"by_word": by_word, "by_reading": by_reading, "readings": readings}


# Optional SECOND word list used only to flag disagreement with the primary list.
# DISABLED on purpose: two lists define "level" differently (e.g. market/mountain are A1 in Oxford,
# A2 in ours), which muddied the results. One source per language. To re-enable en, add
# {"en": VOCAB_DIR.parent / "groundtruth_src" / "en_oxford_levels.csv"} here.
SECONDARY = {}


@lru_cache(maxsize=None)
def _load_secondary(lang: str):
    path = SECONDARY.get(lang)
    if path is None or not path.exists():
        return None
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            for w in row["Word"].split(","):
                key = _norm(w.strip(), lang)
                if key:
                    out.setdefault(key, set()).add(row["Level"])
    return out


def secondary_check(text: str, lang: str, floor, target):
    """
    Does a second list agree about a SINGLE-word stimulus? Returns None when there is no second
    list, the text is not one word, or the word is not in it. Otherwise
    {"level", "in_band"}: the second list's hardest level for the word and whether it lies in
    [floor, target]. Used to tell the operator "the two lists disagree", not to decide.
    """
    data = _load_secondary(lang)
    if data is None or target is None or not text or len(text.split()) != 1:
        return None
    key = _norm(text, lang)
    cands = [key] + [f for f, _ in _candidates(key, lang) if f != key]
    for form in cands:
        if form in data:
            lv = _hardest([sorted(data[form], key=lambda n: _RANK[lang].get(n, 99))], lang)
            if lv not in _RANK[lang]:
                return None
            lo = _RANK[lang][floor] if floor in _RANK[lang] else _RANK[lang][target]
            return {"level": lv, "in_band": lo <= _RANK[lang][lv] <= _RANK[lang][target]}
    return None


def _apply_overrides(lang, by_word, by_reading):
    """
    data/vocab/overrides.csv (lang,word,level,note) replaces the level the list gives a word.
    Needed because these lists are built from exam appearance, not from when a word is taught:
    the JLPT list files こんにちは under N3 although every beginner meets it first. The file
    is meant to be curated by a teacher; seed rows are marked as proposals.
    """
    path = VOCAB_DIR / "overrides.csv"
    if not path.exists():
        return
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["lang"] not in (lang, "zh" if lang in ("zhs", "zht") else lang) or row["level"] not in _RANK[lang]:
                continue
            key = _norm(row["word"], lang)
            by_word[key] = {row["level"]}
            if lang == "ja":
                by_reading[_kata_to_hira(key)] = {row["level"]}


def available(lang: str) -> bool:
    return _load(lang) is not None


def _sorted_levels(levels, lang):
    return sorted(levels, key=lambda lv: _RANK[lang].get(lv, 99))


def _candidates(token: str, lang: str):
    """Forms of a token worth trying, most literal first, each tagged with how it was derived."""
    out = [(token, "exact")]
    if lang == "en":
        if token.endswith("ies") and len(token) > 4:
            out.append((token[:-3] + "y", "plural"))
        if token.endswith("es") and len(token) > 3:
            out.append((token[:-2], "plural"))
        if token.endswith("s") and len(token) > 3:
            out.append((token[:-1], "plural"))
    elif lang == "es":
        # the list holds lemmas (masculine singular, infinitive): plural and feminine forms are tried, verb forms are not
        # (validator/level_check.py lemmatizes whole passages with spaCy)
        if token.endswith("ces") and len(token) > 4:
            out.append((token[:-3] + "z", "plural"))               # luces -> luz
        if token.endswith("es") and len(token) > 3:
            out.append((token[:-2], "plural"))                     # flores -> flor
        if token.endswith("s") and len(token) > 3:
            out.append((token[:-1], "plural"))                     # casas -> casa
        if token.endswith("as") and len(token) > 3:
            out.append((token[:-2] + "o", "gender"))               # rojas -> rojo
        if token.endswith("a") and len(token) > 2:
            out.append((token[:-1] + "o", "gender"))               # roja -> rojo
            out.append((token[:-1], "gender"))                     # profesora -> profesor
    elif lang == "ko":
        if token.endswith("하다") and len(token) > 2:
            out.append((token[:-2], "stem"))
        if token.endswith("다") and len(token) > 1:
            out.append((token[:-1], "stem"))
        for n in range(len(token) - 1, 1, -1):  # particle/ending attached: 학교에 -> 학교
            out.append((token[:n], "prefix"))
    return out


def lookup(word: str, lang: str):
    """
    Look up one word. Returns {"found", "levels", "via"} where levels are sorted easiest
    first, or None when no list is installed for the language.
    """
    data = _load(lang)
    if data is None:
        return None
    key = _norm(word, lang)
    for form, how in _candidates(key, lang):
        if form in data["by_word"]:
            return {"found": True, "levels": _sorted_levels(data["by_word"][form], lang), "via": how}
    if lang == "ja":
        reading_key = _kata_to_hira(key)
        if reading_key in data["by_reading"]:
            return {"found": True, "levels": _sorted_levels(data["by_reading"][reading_key], lang),
                    "via": "reading"}
    return {"found": False, "levels": [], "via": None}


_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf々]")


def _segment_ex(text: str, lang: str):
    """
    Cut an unspaced phrase (ja, zh) into list entries by longest match from the left.
    Returns (segments, uncovered_characters). A segment is (text, levels, compound_part).

    compound_part is True for a single kanji that sits next to another kanji. That is what is
    left when a compound is missing from the list (千円 -> 千 + 円): the level of a part says
    nothing reliable about the level of the word, e.g. 千 is N5 and 円 is N3 but 千円 is a
    beginner word. Such parts are reported but not used to judge level.
    """
    data = _load(lang)
    key = _norm(text, lang)
    keys = data["by_word"]
    segments, uncovered, i = [], [], 0
    while i < len(key):
        for size in range(min(_MAX_SEGMENT, len(key) - i), 0, -1):
            piece = key[i:i + size]
            hit = None
            if piece in keys:
                hit = _sorted_levels(keys[piece], lang)
            elif lang == "ja" and _kata_to_hira(piece) in data["by_reading"] and size >= 3:
                hit = _sorted_levels(data["by_reading"][_kata_to_hira(piece)], lang)
            if hit:
                part = (size == 1 and bool(_HAN.match(piece)) and (
                    (i > 0 and bool(_HAN.match(key[i - 1])))
                    or (i + 1 < len(key) and bool(_HAN.match(key[i + 1])))))
                segments.append((piece, hit, part))
                i += size
                break
        else:
            uncovered.append(key[i])
            i += 1
    return segments, uncovered


def _segment(text: str, lang: str):
    """Old shape of _segment_ex: segments are (text, levels) pairs."""
    segments, uncovered = _segment_ex(text, lang)
    return [(s, lv) for s, lv, _ in segments], uncovered


def _hardest(levels_per_token, lang):
    """Hardest of the tokens, each counted at its EASIEST listed level."""
    ranks = [_RANK[lang].get(lv[0], 99) for lv in levels_per_token if lv]
    return _ORDER[lang][max(ranks)] if ranks and max(ranks) < 99 else None


def check_text(text: str, lang: str, level: int, target: str = None, floor: str = None):
    """
    Facts about one stimulus. status is one of:
      in_level       every part found, hardest part inside the band [floor, target]
      above_level    every part found, at least one above the target (ceiling)
      below_level    every part found, even the hardest is easier than the floor
      compound_unknown  a compound missing from the list; only its single-kanji parts matched
      partly_unknown some parts found, some not (typical for phrases and sentences)
      weak_match     found only after cutting letters off the end (Korean particle/ending guess)
      not_found      nothing found
    """
    data = _load(lang)
    # `target` lets a test name the scale level directly (e.g. "N1") when the project level
    # has no counterpart; normal runs leave it None and use the proposed mapping.
    explicit = target is not None
    if explicit:
        pass  # a test named the ceiling itself; the floor is whatever the test passes (or none)
    else:
        floor, target = level_band(lang, level)
    if data is None or target is None or target not in _RANK.get(lang, {}):
        return {"available": False, "status": "unavailable", "target": target, "text": text}

    tokens = []
    whole = lookup(text, lang)
    if whole and whole["found"]:
        tokens.append({"token": text, "levels": whole["levels"], "via": whole["via"]})
        unknown = []
    elif lang in ("ja", "zh", "zhs", "zht"):
        segments, uncovered = _segment_ex(text, lang)
        tokens = [{"token": s, "levels": lv, "via": "compound_part" if part else "segment"}
                  for s, lv, part in segments]
        unknown = uncovered
    else:
        unknown = []
        split = r"[^\s.,!?;:\"()¿¡«»]+" if lang == "es" else r"[^\s.,!?;:\"()]+"
        for tok in re.findall(split, unicodedata.normalize("NFKC", text)):
            res = lookup(tok, lang)
            if res and res["found"]:
                tokens.append({"token": tok, "levels": res["levels"], "via": res["via"]})
            else:
                unknown.append(tok)

    # Single-kanji parts of an unlisted compound are not evidence about the word's level.
    judged = [t["levels"] for t in tokens if t["via"] != "compound_part"]
    has_parts = any(t["via"] == "compound_part" for t in tokens)
    hardest = _hardest(judged, lang)
    if floor is not None and floor not in _RANK.get(lang, {}):
        floor = None
    if not tokens:
        status = "not_found"
    elif unknown:
        status = "partly_unknown"
    elif any(t["via"] == "prefix" for t in tokens):
        status = "weak_match"  # only a shortened form matched (e.g. a particle was stripped)
    elif hardest and _RANK[lang].get(hardest, 99) > _RANK[lang][target]:
        status = "above_level"
    elif has_parts:
        status = "compound_unknown"
    elif floor is not None and _RANK[lang].get(hardest, 99) < _RANK[lang][floor]:
        status = "below_level"
    else:
        status = "in_level"
    band = target if not floor or floor == target else f"{floor}-{target}"
    return {"available": True, "text": text, "target": target, "floor": floor, "band": band,
            "target_explicit": explicit, "status": status,
            "hardest_level": hardest, "tokens": tokens, "unknown": unknown}


def check_reading(stimulus: str, answer: str, lang: str):
    """Japanese only: does the stated reading match a reading in the list for the stimulus?"""
    data = _load(lang)
    if lang != "ja" or data is None:
        return None
    listed = data["readings"].get(_norm(stimulus, lang))
    if not listed:
        return {"checked": False}
    given = _kata_to_hira(_norm(answer, lang))
    return {"checked": True, "matches": given in listed, "listed": sorted(listed), "given": answer}


def item_facts(item, lang: str, level: int, target: str = None, floor: str = None):
    """All vocabulary facts for an assembled item (the dataclass with .text/.options/.section)."""
    answer = next((o.content for o in item.options if o.key == item.correct_answer), "")
    facts = check_text(item.text, lang, level, target, floor)
    facts["section"] = item.section
    if item.section == "reading":
        facts["reading_check"] = check_reading(item.text, answer, lang)
    return facts


def flag(facts) -> str:
    """One word for logs and analysis: ok | above_level | below_level | unknown | unavailable."""
    status = facts.get("status")
    if status == "unavailable":
        return "unavailable"
    rc = facts.get("reading_check")
    if rc and rc.get("checked") and not rc.get("matches"):
        return "reading_mismatch"
    return {"in_level": "ok", "above_level": "above_level", "below_level": "below_level",
            "weak_match": "unknown", "compound_unknown": "unknown",
            "partly_unknown": "unknown", "not_found": "unknown"}.get(status, "unknown")


def render_for_prompt(facts) -> str:
    """The fact block handed to the reviewer. Empty string when no list is installed."""
    if not facts.get("available"):
        return ""
    lines = [
        "VOCABULARY FACTS (looked up by software in a published level word list; they tell "
        "you what the list contains, not whether a word is correct)",
        f"Target level: {facts.get('band', facts['target'])} " + (
            "(set explicitly for this check)" if facts.get("target_explicit")
            else "(the project's proposed mapping for this level)"),
    ]
    text, status = facts["text"], facts["status"]
    if status == "in_level":
        lines.append(f'"{text}" is in the list and its level ({facts["hardest_level"]}) '
                     f'falls inside the target band {facts.get("band", facts["target"])}.')
    elif status == "above_level":
        lines.append(f'"{text}" is in the list but ABOVE the target level '
                     f'(hardest part: {facts["hardest_level"]}). That fails level fit.')
    elif status == "below_level":
        lines.append(f'"{text}" is in the list but BELOW the target band '
                     f'{facts.get("band", facts["target"])} (hardest part: '
                     f'{facts["hardest_level"]}). The words are easier than this level, so '
                     "level fit fails unless the item is clearly testing harder grammar.")
    elif status == "compound_unknown":
        lines.append(f'"{text}" is not in the list as a whole word; only its single characters '
                     "matched, and the level of single characters says nothing reliable about "
                     "the word. Judge its level yourself.")
    elif status == "weak_match":
        found = ", ".join(f'{t["token"]}={t["levels"][0]}' for t in facts["tokens"])
        lines.append(f'"{text}" is not in the list as written; only a shortened form matched '
                     f'({found}). Judge whether it is a real word yourself.')
    elif status == "partly_unknown":
        found = ", ".join(f'{t["token"]}={t["levels"][0]}' for t in facts["tokens"])
        lines.append(f'"{text}" is only partly covered by the list. Found: {found or "none"}. '
                     f'Not found: {", ".join(facts["unknown"])}. Phrases are often missing from '
                     "word lists, so judge the uncovered part yourself.")
    else:
        lines.append(f'"{text}" is NOT in the list. The list is incomplete, so absence alone is '
                     "not proof of an error, but if you do not recognise it as a real word, "
                     "treat it as invented and reject.")
    rc = facts.get("reading_check")
    if rc and rc.get("checked"):
        if rc["matches"]:
            lines.append(f'The stated reading "{rc["given"]}" matches the list reading.')
        else:
            lines.append(f'The stated reading "{rc["given"]}" does NOT match the list reading '
                         f'({", ".join(rc["listed"])}). Check it carefully before accepting.')
    return "\n".join(lines)
