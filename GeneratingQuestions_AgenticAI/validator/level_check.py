# damida - 2026-11-19 - new: passage-level vocabulary check for the validator (validator v2). The tokenization, cleaning, list lookup and
#                        band mapping are the ones of tools/lexical_profile.py (paper Section "Lexical profile"), copied verbatim so the validator
#                        and the analysis measure the same thing; this module adds level_facts() for single items.
"""
Level facts of one item from the words of its text, looked up in the level word lists (validator/vocab.py).

Why: the code gate (vocab.check_text) decides only a stimulus that is one list entry, because a single unknown token (a name, an inflected
verb, a Japanese particle, a full stop in Chinese) makes the whole sentence "partly_unknown". Here every text is tokenized with a standard
tool of its language (spaCy, fugashi, kiwipiepy, jieba), only content words are looked up, and each listed word is put in the project band
of its easiest listed level (band 1..4 = the L1..L4 range of validator/vocab.py LEVEL_BANDS). Needs the packages of ../.venv_lex
(fugashi unidic-lite kiwipiepy jieba spacy+en_core_web_sm opencc; Spanish: spacy+es_core_news_sm only); without them available() is False and the check is skipped.

level_facts(item, lang, level) -> {"used": "stimulus"|"stimulus+options", "listed": n, "words": n, "coverage": 0-1, "bands": {1: n, ...},
    "above": share of listed words above the claimed level's band, "reach": share of listed words in the claimed band or higher}
"""

import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from validator import vocab

LANGS = ("en", "ja", "ko", "zh", "es")      # es added later (spaCy es_core_news_sm); the four others are the languages of the paper
# ---------------------------------------------------------------- cleaning
# an instruction sentence at the start of the stimulus (the Chinese templates put one there, e.g. 阅读短文，选出正确答案：;
# a few English L1 items do the same, e.g. "Select the real English word from the list below.")
_INSTR = re.compile(r"^\s*(?:(?:阅读|閱讀)[^:：。\n]*[:：。]|(?:Select|Choose|Complete|Read|Listen)\b[^.:\n]*[.:])")
# Spanish instruction sentences at the start of a stimulus ("Escucha la conversación.\nLuego, responde a las preguntas siguientes eligiendo la mejor opción.")
_INSTR_ES = re.compile(r"^\s*(?:(?:Lee|Lea|Escucha|Escuche|Selecciona|Seleccione|Elige|Elija|Completa|Complete)\b[^.:\n]*[.:]\s*)"
                       r"(?:Luego\b[^.:\n]*[.:]\s*)?")
_CLEAN = [
    re.compile(r"(?:说话者|說話者)\s*[A-Z]\s*[：:]"),                           # zh speaker label
    re.compile(r"(?<![A-Za-z])[A-Z]\s*[：:](?!\d)"),                             # A: / B：
    re.compile(r"(?:^|(?<=\s))(?:가|나|남|여|남자|여자)\s*:", re.M),              # Korean speaker labels
    re.compile(r"(?:^|(?<=\s))[男女]\s*[：:]", re.M),                           # 男： 女：
    re.compile(r"\[[A-Z][A-Z ]+\]"),                                            # [INSERT CONTENT HERE]
]


def clean(text, lang=None):
    text = unicodedata.normalize("NFKC", text)
    if lang == "es":
        text = _INSTR_ES.sub(" ", text, count=1)
    text = _INSTR.sub(" ", text, count=1)
    for rx in _CLEAN:
        text = rx.sub(" ", text)
    return text


# ---------------------------------------------------------------- tokenizers -> list of candidate-key lists
_KANA = re.compile(r"^[ぁ-ゟ゠-ヿー]+$")
_JA_CHAR = re.compile(r"[ぁ-ゟ゠-ヿ一-鿿々]")
_HANGUL = re.compile(r"[가-힣]")
_HAN = re.compile(r"[一-鿿]")

_tools = {}


def _tool(lang):
    if lang not in _tools:
        if lang == "en":
            import spacy
            _tools[lang] = spacy.load("en_core_web_sm", disable=["ner", "parser"])
        elif lang == "ja":
            import fugashi
            _tools[lang] = fugashi.Tagger()
        elif lang == "es":
            import spacy
            _tools[lang] = spacy.load("es_core_news_sm", disable=["ner", "parser"])
        elif lang == "ko":
            import kiwipiepy
            _tools[lang] = kiwipiepy.Kiwi()
        elif lang == "zh":
            import jieba
            import jieba.posseg
            from opencc import OpenCC
            jieba.setLogLevel(60)
            _tools[lang] = (jieba.posseg, OpenCC("t2s"))
    return _tools[lang]


def words_en(text):
    out = []
    doc = _tool("en")(text)
    one_word = sum(t.is_alpha for t in doc) == 1
    for t in doc:
        if not t.is_alpha:
            continue
        if t.pos_ in ("NOUN", "VERB", "ADJ", "ADV", "INTJ"):
            out.append((t.text, [t.lemma_.lower(), t.text.lower()]))
        elif t.pos_ == "PROPN" and one_word and _in_list("en", t.text.lower()):
            # a capitalised one-word stimulus ("Banana", "LAMP") is tagged PROPN; it counts when the list has it
            out.append((t.text, [t.text.lower()]))
    return out


def words_es(text):
    """Content words of a Spanish text: (surface, [lemma, surface]); the list holds lemmas, so the lemma is tried first."""
    out = []
    doc = _tool("es")(text)
    one_word = sum(t.is_alpha for t in doc) == 1
    for t in doc:
        if not t.is_alpha:
            continue
        if t.pos_ in ("NOUN", "VERB", "ADJ", "ADV", "INTJ"):
            out.append((t.text, [t.lemma_.lower(), t.text.lower()]))
        elif one_word and _in_list("es", t.text.lower()):
            # a one-word stimulus ("Manzana", "caballo") may be tagged PROPN or another class; it counts when the list has it
            out.append((t.text, [t.text.lower()]))
    return out


# verbs that only form a compound particle here (について, において, によって, に対して, として ...)
_JA_COMPOUND = {"に": {"つく", "付く", "就く", "於く", "因る", "依る", "拠る", "対する", "関する", "際する", "基づく",
                      "伴う", "渡る"},
                "と": {"為る"}}


def words_ja(text):
    out = []
    toks = list(_tool("ja")(text))
    for i, w in enumerate(toks):
        f = w.feature
        prev = toks[i - 1].feature if i else None
        if f.pos1 not in ("名詞", "動詞", "形容詞", "形状詞", "副詞", "感動詞"):
            continue
        if f.pos2 in ("固有名詞", "数詞", "助動詞語幹"):
            continue
        # 非自立可能 (見る, 行く, いる, ある, する, ない ...) counts as a word of its own, but not as an auxiliary
        # (食べている, 高くない) or as the light verb after a noun (勉強する: the noun is counted)
        if f.pos2 == "非自立可能" and prev is not None and (
                prev.pos2 == "接続助詞" or prev.pos1 in ("名詞", "動詞", "形容詞", "助動詞", "接尾辞")):
            continue
        if (f.pos1 == "動詞" and prev is not None and prev.pos2 == "格助詞"
                and f.lemma in _JA_COMPOUND.get(toks[i - 1].surface, ())):
            continue
        if not _JA_CHAR.search(w.surface):
            continue
        base = f.orthBase if f.orthBase not in (None, "*") else w.surface
        lemma = (f.lemma or "").split("-")[0]
        cands = [base, w.surface, lemma]
        if _KANA.match(base) and f.kanaBase not in (None, "*"):
            cands.append(("reading", f.kanaBase))
        out.append((w.surface, cands))
    return out


_KO_COMPOUND = {"대하", "인하", "관하", "의하", "비하", "위하", "통하"}


def words_ko(text):
    toks = _tool("ko").tokenize(text)
    out = []
    for i, t in enumerate(toks):
        tag = t.tag.split("-")[0]
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if not _HANGUL.search(t.form):
            continue
        prev = toks[i - 1].tag.split("-")[0] if i else None
        if tag == "VV" and ((t.form in _KO_COMPOUND and prev in ("JKB", "JKO")) or (t.form == "따르" and prev == "JKB")):
            continue                     # compound particle: 에 대해, 로 인해, 을 위해, 을 통해, 에 따라
        # the TOPIK list writes predicates either as stem (좋, 깨끗하) or with 다 (가다); both forms are tried and
        # the easier level is taken, as for any word with two listed levels
        if tag == "NNG":
            cands = [t.form]
            if nxt is not None and nxt.tag.split("-")[0] in ("XSV", "XSA"):
                cands = [("any", [t.form + nxt.form, t.form + nxt.form + "다"]), t.form]
        elif tag in ("VV", "VA"):
            cands = [("any", [t.form, t.form + "다"])]
        elif tag == "XR":
            cands = [("any", [t.form + "하", t.form + "하다"]), t.form]
        elif tag in ("MAG", "IC"):
            cands = [t.form]
        else:
            continue
        out.append((t.form, cands))
    return out


_ZH_KEEP = ("n", "v", "a", "d", "i", "l", "t", "s", "b", "z", "j", "e")


def words_zh(text):
    posseg, t2s = _tool("zh")
    text = t2s.convert(text)
    out = []
    for p in posseg.cut(text):
        if not _HAN.search(p.word) or not p.flag or p.flag[0] not in _ZH_KEEP or p.flag.startswith("nr"):
            continue
        out.append((p.word, [p.word]))
    return out


WORDS = {"en": words_en, "ja": words_ja, "ko": words_ko, "zh": words_zh, "es": words_es}
LIST_OF = {"en": "en", "ja": "ja", "ko": "ko", "zh": "zhs", "es": "es"}


# ---------------------------------------------------------------- lookup -> band
def band_of(lang):
    """list level -> project band 1-4, from the band ceilings in validator/vocab.py LEVEL_BANDS."""
    lst = LIST_OF[lang]
    ceil = [vocab._RANK[lst][vocab.LEVEL_BANDS[lst][lv][1]] for lv in (1, 2, 3, 4)]
    out = {}
    for name, r in vocab._RANK[lst].items():
        out[name] = next(b for b, c in zip((1, 2, 3, 4), ceil) if r <= c)
    return out


BAND = {lang: band_of(lang) for lang in LANGS}


def lookup(lang, cands):
    """Easiest listed level of the first candidate found, or None (not in the list)."""
    lst = LIST_OF[lang]
    data = vocab._load(lst)
    for c in cands:
        if isinstance(c, tuple) and c[0] == "reading":   # ("reading", katakana)
            key = vocab._kata_to_hira(vocab._norm(c[1], lst))
            levels = data["by_reading"].get(key)
        elif isinstance(c, tuple):                       # ("any", [forms]): every listed level of every form
            levels = set().union(*(data["by_word"].get(vocab._norm(f, lst), set()) for f in c[1]))
        else:
            levels = data["by_word"].get(vocab._norm(c, lst)) if c else None
        if levels:
            return vocab._sorted_levels(levels, lst)[0]
    return None


def _in_list(lang, word):
    return bool(vocab._load(LIST_OF[lang])["by_word"].get(vocab._norm(word, LIST_OF[lang])))


_EDGE = re.compile(r"^[\s.,!?;:。、，！？：；…]+|[\s.,!?;:。、，！？：；…]+$")


def whole_entry(lang, text):
    """A stimulus that is itself one list entry (a word or a set phrase such as おはようございます) counts as that
    one word, as in the code gate; None otherwise."""
    if lang == "zh":
        text = _tool("zh")[1].convert(text)
    key = _EDGE.sub("", text)
    if not key or (lang == "en" and " " in key):       # (a Spanish set phrase of the list, "sin embargo", is one entry)
        return None
    lv = lookup(lang, [key])
    return (key, lv) if lv else None


def profile(lang, text):
    """Counter of bands (1-4) and 'out' for the content words of one text, plus the word list for checking."""
    c, detail = Counter(), []
    text = clean(text, lang)
    whole = whole_entry(lang, text)
    if whole:
        c[BAND[lang][whole[1]]] += 1
        return c, [whole]
    for surface, cands in WORDS[lang](text):
        lv = lookup(lang, cands)
        b = BAND[lang][lv] if lv else "out"
        c[b] += 1
        detail.append((surface, lv))
    return c, detail




# ---------------------------------------------------------------- item level
SHORT_STIMULUS_WORDS = 3          # a stimulus with fewer content words is profiled together with the question and the options


_AVAILABLE = []


_AVAILABLE_ES = []


def available(lang: str = None) -> bool:
    """True when the tokenizer packages can be loaded (checked once, then cached: loading a spaCy model takes about a second).
    lang="es": Spanish needs only spaCy with es_core_news_sm and the Spanish word list (not the tokenizers of the other languages)."""
    if lang == "es":
        if not _AVAILABLE_ES:
            try:
                _tool("es")
                _AVAILABLE_ES.append(vocab.available("es"))
            except Exception:
                _AVAILABLE_ES.append(False)
        return _AVAILABLE_ES[0]
    if not _AVAILABLE:
        try:
            import fugashi, kiwipiepy, jieba, spacy, opencc  # noqa: F401
            _tool("en")
            _AVAILABLE.append(True)
        except Exception:
            _AVAILABLE.append(False)
    return _AVAILABLE[0]


def _get(item, name, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def level_facts(item, lang: str, level: int):
    """Facts for one bank item (dict or AssessmentItem). lang: en / ja / ko / zhs / zht / es; level 1-4."""
    L = "zh" if lang.startswith("zh") else lang
    if L not in LANGS:
        return None
    text = str(_get(item, "text") or "")
    c, det = profile(L, text)
    used = "stimulus"
    if sum(v for k, v in c.items() if k != "out") + c.get("out", 0) < SHORT_STIMULUS_WORDS:
        opts = [str(o.get("content") if isinstance(o, dict) else o.content) for o in (_get(item, "options") or [])]
        c, det = profile(L, " ".join([text, str(_get(item, "question") or "")] + opts))
        used = "stimulus+options"
    listed = sum(v for k, v in c.items() if k != "out")
    words = listed + c.get("out", 0)
    bands = {b: c.get(b, 0) for b in (1, 2, 3, 4)}
    return {"used": used, "words": words, "listed": listed, "coverage": (listed / words) if words else None, "bands": bands,
            "above": (sum(v for b, v in bands.items() if b > level) / listed) if listed else None,
            "reach": (sum(v for b, v in bands.items() if b >= level) / listed) if listed else None,
            "detail": det}
