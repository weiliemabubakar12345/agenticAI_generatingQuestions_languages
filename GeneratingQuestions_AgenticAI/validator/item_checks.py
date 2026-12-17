# edit (Spanish, lang "es"): passage length counted in words, Spanish titles in the person check, Spanish connective groups, Spanish blank wording
#                       (rules v2), instruction line; no lexical_too_easy and no level model (not calibrated for Spanish); language rules: foreign_script keeps á é í ó ú ü ñ, new code inverted_punctuation
# damida - 2026-11-26 - edit (language rules): script_hits() = word-level Simplified/Traditional check + Japanese-only kanji; new codes wrong_script_word, japanese_kanji; wrong_script_single also for certain characters (under lang_rules only)
# damida - 2026-11-24 - edit: normalize_speaker_labels() (说话者 A： / 가: -> A:/B: for the app's audio player)
# damida - 2026-11-24 - edit: fill_shared_blanks(); a key already next to the blank is not written twice ("따라서 따라서" fix) (a passage shared by a question set: its blank filled for the items that do not ask about it)
# damida - 2026-11-23 - edit (language rules): wrong_script_single, blank_after_particle, option_next_to_blank, foreign_option (raters of the survey); strip_option_labels()
# damida - 2026-11-21 - edit (language rules, check_item(lang_rules=True)): hold an item with characters or words of another language, or unbalanced brackets
# damida - 2026-11-20 - edit (validator v3, check_item(v3=True) = v2 + level_model_hold: validator/level_model.py, frozen on v3, tested on v4)
# damida - 2026-11-19 - edit (validator v2, check_item(v2=True)): blank question no longer triggered by "complete"/"fill" in non-blank questions; person check
#                        accepts a name without its title and holds instead of rejecting; lexical_too_easy hold for L4 (validator/level_check.py)
# damida - 2026-11-16 - new: rule-based item checks (no LLM) for faults the reviewer and judge let through
"""
Deterministic checks on one generated item, run BEFORE the LLM reviewer.

Why: the human-evaluation form (paper_draft/gform) showed items in the banks that the gpt-4.1-mini reviewer accepted
although they cannot be answered: passages cut off with "...", a question about "( ㄱ )" with no ( ㄱ ) in the text,
the question copied into the passage instead of a passage, the question naming a person the passage does not mention,
two options that mean the same ("따라서" / "그러므로"), a Korean blank whose answer repeats the verb right after it
("카페에 (가서) 갔습니다"). These are visible in the text itself, so code finds them reliably and for free.

Each check returns an Issue(code, severity, detail):
  reject   the item is broken; it is discarded without calling the reviewer
  hold     the item is suspicious; it is sent to review_queue.json (not banked) for the operator

What these checks CANNOT find (left to the reviewer and the solver, validator/solver.py): a wrong key, a distractor
that is also correct in meaning, unnatural wording ("読み方を挙げて"), a question that misreads the passage.
"""

import csv
import functools
import json
import re
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List

REJECT, HOLD = "reject", "hold"


@dataclass
class Issue:
    code: str
    severity: str
    detail: str

    def as_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- item access (AssessmentItem or bank dict)
_PREFIX = re.compile(r"^\s*[\(（]?[A-Da-d][\)）\.．:：]\s*")


def _get(item, name, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def _set(obj, name, value):
    if isinstance(obj, dict):
        obj[name] = value
    else:
        setattr(obj, name, value)


def _options(item) -> List[Dict[str, str]]:
    out = []
    for o in _get(item, "options") or []:
        key = o.get("key") if isinstance(o, dict) else getattr(o, "key", "")
        content = o.get("content") if isinstance(o, dict) else getattr(o, "content", "")
        out.append({"key": str(key or ""), "content": _PREFIX.sub("", str(content or "")).strip()})
    return out


# ---------------------------------------------------------------- text helpers
# A blank in the stimulus: "(________)", "( ㄱ )", "（　）", "[Blank 2]", "____", "【 】", "( )"
BLANK = re.compile(r"[\(（]\s*[_＿\s　]*[\)）]|[\(（]\s*[ㄱ-ㅎ]\s*[\)）]|\[\s*blank\s*\d*\s*\]|[_＿]{3,}|【\s*】",
                   re.IGNORECASE)
# The question asks to fill a blank
Q_ASKS_BLANK = re.compile(r"[\(（]\s*[ㄱ-ㅎ]?\s*[\)）]|\[\s*blank|blank|\bcomplet(?:e|es|ing)\b|\bfill\b|빈칸|들어갈|空欄|に入る|入れる|填空|填入|空格|空白處|空白处",
                          re.IGNORECASE)
# validator v2: "complete"/"fill" count only in the phrases that really ask for a blank ("completes the sentence", "fill in"); the v1 pattern also
# matched "Which event does the speech complete?" and rejected the item for a blank it never asked for
Q_ASKS_BLANK_V2 = re.compile(r"[\(（]\s*[ㄱ-ㅎ]?\s*[\)）]|\[\s*blank|blank|\bcomplet(?:e|es|ing)\s+(?:the|this)\s+(?:sentence|dialogue|dialog|conversation|gap)\b"
                             r"|\bfill\s+(?:in|up)\b|빈칸|들어갈|空欄|に入る|入れる|填空|填入|空格|空白處|空白处", re.IGNORECASE)
# Spanish wording of a blank question ("¿Qué palabra completa la oración?", "Rellena el hueco", "el espacio en blanco"); used for lang "es" only
Q_ASKS_BLANK_ES = re.compile(r"espacio(?:s)?\s+en\s+blanco|\bhuecos?\b|\brellen(?:a|e|ar)\b"
                             r"|\bcomplet(?:a|e|an|ar)\s+(?:correctamente\s+)?(?:la|el|esta|este)\s+(?:oración|frase|enunciado|diálogo|texto|conversación|espacio)",
                             re.IGNORECASE)
# The instruction line of the stimulus promises a fill-in task
TEXT_SAYS_BLANK = re.compile(r"完成填空|填空|빈칸에|空欄に|fill in the blank", re.IGNORECASE)
TEXT_SAYS_BLANK_ES = re.compile(r"(?:rellen|complet)\w*\s+(?:el|los)\s+(?:espacios?\s+en\s+blanco|huecos?)", re.IGNORECASE)
# Generic first line such as "阅读下文，选出正确答案：" (dropped before measuring the passage)
INSTRUCTION_LINE = re.compile(r"^\s*(阅读|閱讀|읽고|다음 글|次の|Read)[^\n：:。]*[：:。]?\s*", re.IGNORECASE)
# Spanish first line ("Lee el siguiente texto y elige la mejor opción."); lang "es" only, so "Lee" as a name in an English passage is untouched
INSTRUCTION_LINE_ES = re.compile(r"^\s*(?:Lee|Lea|Escucha|Escuche)\b[^\n:.]*[:.]?\s*")
LATIN_WORD = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ']+")       # a word of a Latin-script language (passage length)
# Template text the generator copied instead of filling in
PLACEHOLDER = re.compile(r"\[\s*(?:INSERT[^\]]*|TODO|PLACEHOLDER|段落[一二三四\d]*|填空位置\d*|passage[^\]]*|text here)\s*\]"
                         r"|<\s*(?:insert|passage|text)[^>]*>|\{\{?\s*\w+\s*\}?\}", re.IGNORECASE)
SENTENCE_END =re.compile(r"(?<=[。！？!?\.])\s*")
QUESTION_END = re.compile(r"[？?]\s*$")
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")

# Minimum passage length for reading items of levels 3 and 4: CJK characters / English words.
# Levels 1-2 may be a single word or one short sentence, so they are not measured.
MIN_BODY = {3: (60, 30), 4: (80, 45)}

# Options that mean the same thing (connectives are the usual case); two options of one group = two keys.
SYNONYM_GROUPS = [
    {"따라서", "그러므로", "그러니까", "그래서", "그런 까닭에"},
    {"그러나", "하지만", "그렇지만", "그런데도"},
    {"그리고", "또한", "또"},
    {"しかし", "だが", "けれども", "でも", "ところが"},
    {"だから", "したがって", "そのため", "それで", "ゆえに"},
    {"また", "さらに", "そのうえ"},
    {"但是", "可是", "不过", "不過", "然而"},
    {"所以", "因此", "因而", "于是", "於是"},
    {"而且", "并且", "並且", "此外"},
    {"however", "but", "nevertheless", "nonetheless", "yet"},
    {"therefore", "thus", "hence", "consequently", "so", "as a result"},
    {"moreover", "furthermore", "in addition", "additionally", "besides"},
    {"sin embargo", "no obstante", "aun así", "con todo"},
    {"por lo tanto", "por tanto", "por consiguiente", "en consecuencia", "por ende"},
    {"además", "asimismo", "igualmente", "de igual modo"},
]

# People named in a question must appear in the passage.
PERSON = {
    "zh": re.compile(r"[一-鿿]{1,2}(?:先生|太太|小姐|老師|老师|同學|同学|阿姨|叔叔)"),
    "ja": re.compile(r"[一-鿿゠-ヿ]{1,4}(?:さん|先生|くん|ちゃん)"),
    "ko": re.compile(r"[가-힣]{2,3}\s?(?:씨|선생님)"),
    "en": re.compile(r"\b(?:Mr|Mrs|Ms|Dr)\.?\s+[A-Z][a-z]+"),
    "es": re.compile(r"\b(?:Sr|Sra|Srta|Dr|Dra|[Ss]eñor|[Ss]eñora|[Ss]eñorita|[Dd]on|[Dd]oña|[Dd]octor|[Dd]octora|[Pp]rofesor|[Pp]rofesora)\.?\s+"
                     r"[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]+"),
}


def _norm(s: str) -> str:
    """Lower case, no spaces or punctuation (for substring tests)."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    return "".join(ch for ch in s if ch.isalnum())


NOT_A_NAME = set("這这那哪每各位據据的和跟與与給给對对讓让被把在是說说")


def _people(pat, question: str):
    """Names with a title in the question; a word like 這位 (this) before the title is not a name."""
    for m in pat.finditer(question):
        name = m.group(0)
        while name and name[0] in NOT_A_NAME:
            name = name[1:]
        title_only = re.fullmatch(r"(?:先生|太太|小姐|老師|老师|同學|同学|阿姨|叔叔|さん|先生|くん|ちゃん)", name or "")
        if name and not title_only:
            yield name


def _person_in(name: str, text: str, v2: bool = False, lang2: str = None) -> bool:
    """The name, or its last 1-2 characters + title for Chinese/Japanese (據李小姐 -> 李小姐), is in the text."""
    t = _norm(text)
    if _norm(name) in t:
        return True
    if lang2 == "es":
        # Spanish writes one title in several ways (Sr. García, el señor García, don Luis): the name itself must be in the text. "la señora
        # García" for a passage about "el señor García" is therefore not found here; the reviewer and the solver see it.
        return bool(re.search(r"(?<![a-záéíóúüñ])" + re.escape(_norm(name.split()[-1])) + r"(?![a-záéíóúüñ])", unicodedata.normalize("NFKC", text).lower()))
    for title in ("先生", "太太", "小姐", "老師", "老师", "同學", "同学", "阿姨", "叔叔", "さん", "くん", "ちゃん"):
        if name.endswith(title):
            stem = name[: -len(title)]
            if v2 and len(stem) >= 2 and _norm(stem) in t:       # 田中より in the text, 田中さん in the question
                return True
            return any(_norm(stem[-k:] + title) in t for k in (1, 2) if len(stem) >= k)
    return False


def _body(text: str, lang2: str = None) -> str:
    """The passage without a generic instruction line."""
    t = (text or "").strip()
    first, _, rest = t.partition("\n")
    if lang2 == "es":
        if rest and INSTRUCTION_LINE_ES.match(first) and len(first) < 80:
            return rest.strip()
        return INSTRUCTION_LINE_ES.sub("", t, count=1).strip() if INSTRUCTION_LINE_ES.match(t) else t
    if rest and INSTRUCTION_LINE.match(first) and len(first) < 40:
        return rest.strip()
    return INSTRUCTION_LINE.sub("", t, count=1).strip() if INSTRUCTION_LINE.match(t) else t


def _sentences(text: str) -> List[str]:
    return [s for s in SENTENCE_END.split(text.replace("\n", " ")) if s.strip()]


# Korean particles with two forms: (after a final consonant, after a vowel). 으로/로: 로 also after final ㄹ.
PARTICLE_PAIRS = [("이", "가"), ("을", "를"), ("은", "는"), ("과", "와"), ("으로", "로"), ("이랑", "랑"),
                  ("이나", "나"), ("아", "야")]
PARTICLE_FORM = {c: "consonant" for c, _ in PARTICLE_PAIRS} | {v: "vowel" for _, v in PARTICLE_PAIRS}
_RIEUL = 8   # index of final ㄹ


def _particle_mismatch(prev: str, particle: str):
    """Reason string if the particle does not fit the syllable before it, else None."""
    code = ord(prev) - 0xAC00
    if not 0 <= code < 11172:
        return None
    final = code % 28
    if particle == "로" and final == _RIEUL:
        return None
    need = "consonant" if final else "vowel"
    if PARTICLE_FORM[particle] != need:
        right = next(c if need == "consonant" else v for c, v in PARTICLE_PAIRS if particle in (c, v))
        if particle == "으로" and final == _RIEUL:
            right = "로"
        return f"'{prev}{particle}' is wrong: after '{prev}' the particle is '{right}'"
    return None


# Distinct wrong-script characters needed to flag an item (zht: one Simplified character; zhs: two, because
# Simplified texts legitimately keep a few Traditional forms).
MIN_WRONG_SCRIPT = {"zht": 1, "zhs": 2}
# Characters that are also correct Traditional (干預, 公里, 皇后, 茶几, 只有, 才能, 表示, ...) or correct Simplified
# (著名, 乾坤); OpenCC's phrase tables do not cover every word they appear in.
ALSO_TRADITIONAL = set("干里台只才后面几云制系范松余准冲表卷斗谷征致采了志历借尽脏占")
ALSO_SIMPLIFIED = set("著乾瞭於")
_CC = {}


def _other_script_chars(text: str, lang: str) -> List[str]:
    """Distinct characters in the other Chinese script (needs opencc; [] without it).

    A character counts when (1) the phrase-based conversion of the whole text changes it, (2) on its own it exists only
    in the other script, and (3) it is not one of the characters correct in both scripts (ALSO_*).
    So 游泳, 干預, 公里, 麵線 pass in zht, and 风筝, 阅读 are flagged."""
    try:
        import opencc
    except ImportError:
        return []
    if not _CC:
        _CC["s2tw"], _CC["t2s"] = opencc.OpenCC("s2tw"), opencc.OpenCC("t2s")
    # zht: Simplified first, then Taiwan Traditional, so phrase tables apply to mixed text (干預 stays 干預)
    conv = _CC["s2tw"].convert(_CC["t2s"].convert(text)) if lang == "zht" else _CC["t2s"].convert(text)
    if len(conv) != len(text):
        import difflib
        sm = difflib.SequenceMatcher(None, text, conv, autojunk=False)
        changed = [text[i1:i2] for op, i1, i2, _, _ in sm.get_opcodes() if op != "equal"]
        chars = "".join(changed)
    else:
        chars = "".join(a for a, b in zip(text, conv) if a != b)
    if "s2t" not in _CC:
        _CC["s2t"] = opencc.OpenCC("s2t")
    out = []
    for c in dict.fromkeys(c for c in chars if "\u4e00" <= c <= "\u9fff"):
        if lang == "zht":   # a Simplified-only form, not one that is also correct Traditional in some word
            if _CC["s2t"].convert(c) != c and _CC["t2s"].convert(c) == c and c not in ALSO_TRADITIONAL:
                out.append(c)
        elif _CC["t2s"].convert(c) != c and _CC["s2t"].convert(c) == c and c not in ALSO_SIMPLIFIED:
            out.append(c)
    return out


# damida - 2026-11-26 - edit: script_hits() (used under lang_rules only; _other_script_chars above is unchanged, so the rule checks of Rounds 1-4 are reproducible)
# The per-character whitelists above hide real faults (精准 passes because 准 is also right in 批准; 立足於 passes because 於 is also right in a
# surname). script_hits() decides per position: a character counts as the other script when the phrase-based converter changes it AND no
# word that is right in this script covers the position.
# Right-script words the converter still rewrites. Derived from the TOCFL zht list (every word whose round trip s2tw(t2s(w)) changes an
# ambiguous character; 28 words) plus a few Traditional words outside the list. Taiwan variants (台/臺, 占/佔, 表/錶) are not wrong-script.
RIGHT_TRAD_WORDS = ("上台 不准 了解 借助 別致 占據 占有 占領 台灣 台北 台中 台南 台大 台球 台階 後台 憑借 手表 月台 標致 櫃台 特制 獨占 看台 舞台 "
                    "陽台 電台 電視台 里長 鄰里 公里 英里 皇后 茶几 干預 干擾 干涉 干係 批准 核准 准許 認准 范仲淹 余光中 "
                    "系列 系統 系所 系主任 學系 科系 水系 體系 派系 語系 星系 直系 母系").split()
VARIANT_OK_TRAD = set("台占借致表制托雇伙凶划晒咨了只")   # the converter swaps these for a Taiwan variant (托運/託運, 雇主/僱主, 伙伴/夥伴); both forms are in the TOCFL zht list
# Simplified words with a Traditional-looking character (著名, 著作, 乾坤, 瞭望)
RIGHT_SIMP_WORDS = "著名 著作 著称 著述 乾坤 乾隆 瞭望 巨著 显著 卓著 昭著 名著".split()
# Kanji that exist only in Japanese (OpenCC JPVariants minus every character in the zht/zhs word lists and the ST/TS tables): 読, 気, 歩, 様 ...
JP_ONLY_KANJI = set("両乗亀亜仏仮伝価倹児円処剣剤剰労効勅勧勲単厳収呉呪唖営噛団囲図圏圧塁塩増壊壌壱売変奨嬢実寛対専巌巣巻帯帰庁広廃弁弐弾従徳徴応恵悩悪懐戦戸戻払抜択拝拠拡挙挿捜掲掻揺摂撃撹斉斎晩暁暦曁曽栄桜桝桟検楡楽様権歓歩歯歳歴毎気汚沢浄浜涙渇済渉渋渓満溌滝瀬焔焼犠猟獣畳痩発皐県砕稲穂穏穣竃竜粋粛粧糸経絵継続総縁縄縦繊繋繍缶聡聴脳臓舎舗茘荘蔵薫薬蛍蝋覇覚覧観訳読譲豊賛転軽輌辺逓遅郷酔醗醤醸釈鉄鉱銭鋳錬関闘陥険隠雑霊頼顕駅駆騒験髄髪鴎鶏鹸黒黙鼈齢")


def _covered(text: str, i: int, words) -> bool:
    return any(0 <= i - k <= len(text) - len(w) and text.startswith(w, i - k) for w in words for k in range(len(w)))


# damida - 2026-11-26 - new: wrong_word (zht). A Traditional word that the converter rewrites on a round trip s2tw(t2s(text)) AND that is not a word of the
# zht list: 幹預 (the list has 干預), 標准 (標準), 后來 (後來). Words of the list are trusted (幹部, 乾淨, 發展 stay). Variants that are right in Taiwan
# but that the round trip rewrites (台/臺, 週/周, 裏/裡 ...) are skipped through WRONG_WORD_OK.
# Pairs are unordered: the round trip may turn either character into the other.
WRONG_WORD_OK = {frozenset(p) for p in ("台臺", "週周", "裏裡", "里裡", "著着", "為爲", "線綫", "隻只", "鐘鍾", "唸念", "嚐嘗", "濕溼", "曬晒",
                                         "污汙", "局侷", "了瞭", "症癥", "吊弔", "紮扎")}   # right in Taiwan too (污染/汙染, 局限/侷限, 症狀)


@functools.lru_cache(maxsize=1)
def _zht_words() -> frozenset:
    """Words of data/vocab/zht.csv (empty when the file is missing)."""
    f = Path(__file__).resolve().parent.parent / "data" / "vocab" / "zht.csv"
    if not f.exists():
        return frozenset()
    with open(f, encoding="utf-8", newline="") as fh:
        return frozenset(r["Word"] for r in csv.DictReader(fh))


def wrong_words(text: str) -> List[str]:
    """Traditional spans that a round trip rewrites and no zht-list word (2-4 characters) covers: 幹預 -> 干預. [] without opencc or the list."""
    words = _zht_words()
    if not words:
        return []
    script_hits("", "zht")   # loads the converters
    if not _CC:
        return []
    import difflib
    conv = _CC["s2tw"].convert(_CC["t2s"].convert(text))
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, text, conv, autojunk=False).get_opcodes():
        if op == "equal" or frozenset(text[i1:i2] + conv[j1:j2]) in WRONG_WORD_OK or not any("一" <= c <= "鿿" for c in text[i1:i2]):
            continue
        covered = any(text[k:k + n] in words and k <= i1 and k + n >= i2
                      for n in range(2, 5) for k in range(max(0, i2 - n), min(i1, len(text) - n) + 1))
        if not covered:
            out.append(f"{text[i1:i2]}>{conv[j1:j2]}")
    return list(dict.fromkeys(out))


def script_hits(text: str, lang: str) -> dict:
    """{'certain': chars, 'ambiguous': chars, 'japanese': chars} for a zhs/zht text (empty lists without opencc).
    certain: a character that exists in the other script only (风筝, 阅读 in zht; 鹽, 於 in zhs). ambiguous: a character that is right in both scripts
    but that the converter rewrites here and no right-script word covers (精准, 后果 in zht; 看著 in zhs). japanese: kanji that exist only in Japanese."""
    out = {"certain": [], "ambiguous": [], "japanese": [c for c in dict.fromkeys(text) if c in JP_ONLY_KANJI]}
    try:
        import opencc
    except ImportError:
        return out
    if not _CC:
        _CC["s2tw"], _CC["t2s"] = opencc.OpenCC("s2tw"), opencc.OpenCC("t2s")
    if "s2t" not in _CC:
        _CC["s2t"] = opencc.OpenCC("s2t")
    zht = lang == "zht"
    conv = _CC["s2tw"].convert(_CC["t2s"].convert(text)) if zht else _CC["t2s"].convert(text)
    if len(conv) == len(text):
        pos = [i for i, (a, b) in enumerate(zip(text, conv)) if a != b]
    else:                       # a phrase changed the length: use the replaced spans of the text
        import difflib
        pos = [i for op, i1, i2, _, _ in difflib.SequenceMatcher(None, text, conv, autojunk=False).get_opcodes() if op != "equal" for i in range(i1, i2)]
    right_words = RIGHT_TRAD_WORDS if zht else RIGHT_SIMP_WORDS
    for i in pos:
        c = text[i]
        if not "一" <= c <= "鿿" or c in JP_ONLY_KANJI:
            continue
        # 着 exists only in Simplified (Traditional writes 著: 穿著, 睡著), but OpenCC converts it by phrase only, so s2t(着) == 着 (added 2026-11-26)
        other_only = (c == "着" or (_CC["s2t"].convert(c) != c and _CC["t2s"].convert(c) == c)) if zht else (_CC["t2s"].convert(c) != c and _CC["s2t"].convert(c) == c)
        both = c in (ALSO_TRADITIONAL if zht else set("著乾瞭"))      # right in both scripts (於 is not: a Simplified text writes 于)
        if (zht and c in VARIANT_OK_TRAD) or _covered(text, i, right_words):
            continue
        if both:
            key = "ambiguous"
        elif other_only:
            key = "certain"
        else:
            continue            # a variant of the same script (裏/裡, 污/汙): not a script fault
        if c not in out[key]:
            out[key].append(c)
    return out


TEMPLATES = Path(__file__).resolve().parent.parent / "loc" / "prompts"
EXAMPLE = re.compile(r'"description"\s*:\s*"((?:[^"\\]|\\.){12,})"|例如[：:]\s*"((?:[^"\\]|\\.){12,})"')
COPY_PREFIX = 24          # normalised characters a stimulus must share with an example to count as copied
_EXAMPLES = {}


def _template_examples(lang: str, level: int, section: str) -> List[str]:
    """Normalised example texts written in the item-writing template (loc/prompts/<lang>/level<k>_<section>.txt)."""
    k = (lang, level, section)
    if k not in _EXAMPLES:
        f = TEMPLATES / lang / f"level{level}_{section}.txt"
        out = []
        if f.exists():
            for m in EXAMPLE.finditer(f.read_text(encoding="utf-8")):
                raw = (m.group(1) or m.group(2) or "").replace("\\n", "\n")
                body = _norm(_body(raw, lang[:2]))
                if len(body) >= COPY_PREFIX:
                    out.append(body)
        _EXAMPLES[k] = out
    return _EXAMPLES[k]


def _template_example_of(text: str, lang: str, level: int, section: str):
    """The template example the stimulus starts with (first COPY_PREFIX normalised characters), else None."""
    t = _norm(_body(text, lang[:2]))
    if len(t) < COPY_PREFIX:
        return None
    for ex in _template_examples(lang, level, section):
        if t[:COPY_PREFIX] == ex[:COPY_PREFIX]:
            return ex
    return None


def _jamo_head(syllable: str):
    """Initial consonant + vowel of a Hangul syllable (가/갔/갈 -> same head), None for other characters."""
    code = ord(syllable) - 0xAC00
    if not 0 <= code < 11172:
        return None
    return code // 588, (code % 588) // 28


# language rules: characters that never belong to the language (kana/kanji in English; Hangul in Japanese; kana in Korean; kana or Hangul in Chinese;
# Cyrillic, Thai, Arabic, Vietnamese-extended Latin and accented Latin in all four)
_COMMON_FOREIGN = r"\u0400-\u04ff\u0e00-\u0e7f\u0600-\u06ff\u1ea0-\u1ef9\u00c0-\u024f"
_FOREIGN_CHARS = {
    "en": re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af" + _COMMON_FOREIGN + "]"),
    "ja": re.compile("[\uac00-\ud7af" + _COMMON_FOREIGN + "]"),
    "ko": re.compile("[\u3040-\u30ff" + _COMMON_FOREIGN + "]"),
    "zh": re.compile("[\u3040-\u30ff\uac00-\ud7af" + _COMMON_FOREIGN + "]"),
    # Spanish: as English, but the accented Latin range without the letters Spanish writes (á é í ó ú ü ñ and their capitals)
    "es": re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0400-\u04ff\u0e00-\u0e7f\u0600-\u06ff\u1ea0-\u1ef9"
                     + "".join(chr(c) for c in range(0xC0, 0x250) if chr(c) not in "ÁÉÍÓÚÜÑáéíóúüñ") + "]"),
}
_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
_ACRONYM = re.compile(r"\b(?:[A-Z]{2,5}|TOEIC|TOEFL|TOPIK|JLPT|TOCFL)\b")
_BRACKETS = [("(", ")"), ("[", "]"), ("（", "）"), ("「", "」"), ("『", "』"), ("《", "》"), ("【", "】")]


# ---------------------------------------------------------------- the checks
def check_item(item: Any, lang: str, level: int, section: str = None, v2: bool = False, v3: bool = False, lang_rules: bool = False) -> List[Issue]:
    """All rule-based issues of one item. lang: en / ja / ko / zhs / zht / es. v2=True: the validator-v2 changes (see the header); v3=True: v2 plus the
    frozen level model (an L3/L4 item whose estimated probability of being of its level is below the threshold is held)."""
    v2 = v2 or v3
    lang2 = lang[:2]
    section = section or _get(item, "section") or "reading"
    text = str(_get(item, "text") or "")
    question = str(_get(item, "question") or "")
    opts = _options(item)
    key = str(_get(item, "correct_answer") or "")
    body = _body(text, lang2)
    issues: List[Issue] = []
    has_blank = bool(BLANK.search(text))

    # 1. passage cut off
    if re.search(r"(\.\.\.|…|⋯)\s*$", text.strip()):
        issues.append(Issue("truncated_text", REJECT, "the stimulus ends with '...'; the passage is cut off"))

    # 1b. template placeholders left in the item
    for part in (text, question, *[o["content"] for o in opts]):
        m = PLACEHOLDER.search(part)
        if m:
            issues.append(Issue("placeholder_text", REJECT, f"leftover placeholder {m.group(0)!r}"))
            break

    # 2. the question (or the instruction) asks for a blank the stimulus does not have
    asks_blank = (Q_ASKS_BLANK_V2 if v2 else Q_ASKS_BLANK).search
    if lang2 == "es":       # Spanish has no paper runs to reproduce: the v2 pattern (v1 reads the Spanish verb form "complete" as English) plus the Spanish wording
        asks_blank = lambda s: Q_ASKS_BLANK_V2.search(s) or Q_ASKS_BLANK_ES.search(s)  # noqa: E731
    if asks_blank(question) and not has_blank:
        issues.append(Issue("blank_missing", REJECT, "the question refers to a blank, the stimulus has none"))
    elif (TEXT_SAYS_BLANK.search(text) or (lang2 == "es" and TEXT_SAYS_BLANK_ES.search(text))) and not has_blank:
        issues.append(Issue("instruction_mismatch", REJECT,
                            "the instruction asks to fill a blank, but the stimulus has none"))

    # 3. a blank in the stimulus that the question does not use (leftover from another sub-question)
    if has_blank and not asks_blank(question) and section == "reading" and level >= 2:
        issues.append(Issue("unused_blank", HOLD, "the stimulus has a blank, but the question does not ask about it"))

    # 4. the question is part of the passage, or the 'passage' is only a question
    #    (reading only: a listening script may legitimately speak the question, as JLPT and TOPIK audio do)
    qn = _norm(QUESTION_END.sub("", question))
    if section == "reading" and len(qn) >= 6 and qn in _norm(text):
        issues.append(Issue("question_in_text", REJECT, "the question is copied into the stimulus"))
    sents = _sentences(body)
    if section == "reading" and sents and QUESTION_END.search(sents[-1]):
        if all(QUESTION_END.search(s) for s in sents):
            issues.append(Issue("text_is_question", REJECT, "the stimulus is only a question, no passage"))
        elif not any(i.code == "question_in_text" for i in issues):
            issues.append(Issue("text_ends_with_question", HOLD, "the passage ends with a question"))

    # 5. reading passage too short for its level
    if section == "reading" and level in MIN_BODY:
        min_cjk, min_words = MIN_BODY[level]
        n_cjk = len(CJK.findall(body))
        if lang2 in ("en", "es"):
            n_words = len((LATIN_WORD if lang2 == "es" else re.compile(r"[A-Za-z']+")).findall(body))
            if n_words < min_words:
                issues.append(Issue("text_too_short", HOLD, f"{n_words} words; L{level} expects at least {min_words}"))
        elif n_cjk < min_cjk:
            issues.append(Issue("text_too_short", HOLD, f"{n_cjk} characters; L{level} expects at least {min_cjk}"))

    # 6. a person in the question who is not in the passage (王先生 vs 王太太)
    pat = PERSON.get(lang2)
    if pat:
        missing = sorted({name for name in _people(pat, question) if not _person_in(name, text, v2, lang2)})
        if missing:
            issues.append(Issue("person_not_in_text", HOLD if v2 else REJECT, f"the question names {missing}, the passage does not"))

    # 7. two options that mean the same
    contents = [_norm(o["content"]) for o in opts]
    for group in SYNONYM_GROUPS:
        hit = [o["content"] for o, c in zip(opts, contents) if c in {_norm(g) for g in group}]
        if len(hit) >= 2:
            issues.append(Issue("synonymous_options", REJECT, f"options {hit} mean the same; more than one key"))

    # 8. Korean blanks
    if lang2 == "ko" and key:
        ans = next((o["content"] for o in opts if o["key"] == key), "")
        # 8a. the key (a verb form) repeats the verb right after the blank: 카페에 (가서) 갔습니다 / 사무실에 (와서) 왔습니다
        m = re.search(r"[\(（]\s*[_＿\s　]+[\)）]\s*([가-힣])", text)
        if (m and len(ans) >= 2 and _jamo_head(ans[0])
                and _jamo_head(ans[0]) == _jamo_head(m.group(1))):
            issues.append(Issue("blank_repeats_next_word", HOLD,
                                f"the key '{ans}' and the word after the blank start with the same verb; "
                                f"the completed sentence repeats it"))
        # 8a2. 에서 before a motion verb marks no destination: 학교(에서) 가요 is wrong, 학교(에) 가요 is right
        m = re.search(r"[가-힣][\(（]\s*[_＿\s　]+[\)）]\s*(가요|갑니다|가다|갔|와요|옵니다|오다|왔|다녀|돌아가|돌아와)", text)
        if m and ans == "에서":
            issues.append(Issue("particle_mismatch", REJECT,
                                f"'에서' before the motion verb '{m.group(1)}' is wrong; the destination takes '에'"))
        # 8b. a particle blank right after a noun: the key must fit the noun's final consonant (출구가, not 출구이)
        m = re.search(r"([가-힣])[\(（]\s*[_＿\s　]+[\)）]", text)
        if m and ans in PARTICLE_FORM:
            bad = _particle_mismatch(m.group(1), ans)
            if bad:
                issues.append(Issue("particle_mismatch", REJECT, bad))

    # 8c. Chinese written in the other script (a zht item in Simplified characters, or the reverse)
    if lang in ("zhs", "zht"):
        wrong = _other_script_chars(" ".join([text, question, *[o["content"] for o in opts]]), lang)
        if len(wrong) >= MIN_WRONG_SCRIPT[lang]:
            want = "Traditional" if lang == "zht" else "Simplified"
            issues.append(Issue("wrong_script", REJECT,
                                f"{lang} item written partly in the other script; not {want}: {''.join(wrong[:10])}"))

    # 8d. the stimulus is the template's own example (the model copied it instead of writing a new one)
    ex = _template_example_of(text, lang, level, section)
    if ex:
        issues.append(Issue("copied_template_example", HOLD,
                            f"the stimulus copies the example of the item-writing template: {ex[:40]!r}"))

    # 9. options must be 4 distinct, non-empty texts with exactly one key among them (format_check covers the
    #    template; this repeats it for items that reach the validator another way)
    if len(set(contents)) < len(contents) or any(not c for c in contents):
        issues.append(Issue("duplicate_or_empty_option", REJECT, "two options are identical or one is empty"))
    if key and key not in {o["key"] for o in opts}:
        issues.append(Issue("key_not_an_option", REJECT, f"correct_answer {key!r} is not one of the option keys"))

    # 10. (v2) lexical level: an L4 item whose listed words are almost all easier than band 4 is mostly judged too easy for L4. The threshold was fixed on the
    #     final run v3 (dev data: 75 of 131 banked L4 items below 0.20, 80% of them invalid by the key-blind judge) before the fresh run v4 was generated.
    #     Not for Spanish: the Spanish list (ELELex) gives a word the first level it occurs at and stops at C1, so advanced words are mostly outside the
    #     list instead of in band 4; a C1-style test passage reached 0% and would be held. level_check.level_facts() still profiles Spanish items.
    if v2 and level == 4 and lang2 != "es":
        from validator import level_check
        if not level_check.available():      # never skipped silently: validator v2 without the tokenizers would be a different validator
            raise RuntimeError("validator v2 needs the tokenizer packages of validator/level_check.py (../.venv_lex)")
        facts = level_check.level_facts(item, lang, level)
        if facts and facts["listed"] >= 3 and facts["reach"] is not None and facts["reach"] < LEXICAL_L4_REACH:
            issues.append(Issue("lexical_too_easy", HOLD,
                                f"only {100 * facts['reach']:.0f}% of the listed words are band-4 words; L4 expects at least "
                                f"{100 * LEXICAL_L4_REACH:.0f}% ({facts['listed']} listed words)"))

    # 11. (v3) level model: P(the key-blind judge agrees with the claimed level) from the word-list composition and the size and structure of the item
    #     Not for Spanish: the model was trained on en/ja/ko/zh items only, so for "es" v3 = v2.
    if v3 and level >= 3 and lang2 != "es":
        from validator import level_check, level_model
        if not level_check.available():
            raise RuntimeError("validator v3 needs the tokenizer packages of validator/level_check.py (../.venv_lex)")
        pr = level_model.p_agree(item, lang, level)
        tau = level_model.model()["tau"]
        if pr is not None and pr < tau:
            issues.append(Issue("level_model_hold", HOLD, f"estimated probability {pr:.2f} that the item is of level {level} (held below {tau})"))

    # 12. (language rules, optional) text of another language, or brackets that do not close. Both are visible faults the key-blind judge does not score
    #     (human raters on 2026-11-21 found a Vietnamese word and "Relations" inside Korean items, stray "[" and Latin words in Chinese items).
    #     Items go to the review queue (hold), not to the bank; the rule needs no tokenizer.
    if lang_rules:
        whole = " ".join([text, question, *[o["content"] for o in opts]])
        m = _FOREIGN_CHARS[lang2].search(whole)
        if m:
            issues.append(Issue("foreign_script", HOLD, f"character {m.group(0)!r} does not belong to this language"))
        if lang2 in ("ja", "ko", "zh"):
            words = _LATIN_WORD.findall(_ACRONYM.sub("", whole))
            if words:
                issues.append(Issue("foreign_word", HOLD, f"Latin-letter word(s) in a {lang2} item: {', '.join(words[:4])}"))
        bad_pairs = [a + b for a, b in _BRACKETS if whole.count(a) != whole.count(b)]
        if bad_pairs:
            issues.append(Issue("unbalanced_brackets", HOLD, f"brackets do not close: {' '.join(bad_pairs)}"))
        # 12a2 (Spanish). a question or exclamation needs both marks (¿...? ¡...!); counted per field, so an option without marks is not paired
        #     with the question's
        if lang2 == "es":
            bad_marks = sorted({a + b for part in (text, question, *[str(o["content"]) for o in opts])
                                for a, b in (("¿", "?"), ("¡", "!")) if part.count(a) != part.count(b)})
            if bad_marks:
                issues.append(Issue("inverted_punctuation", HOLD, f"opening and closing marks do not match: {' '.join(bad_marks)}"))
        # 12b (2026-11-23). a single character of the other Chinese script. Check 8c rejects a zhs item only from 2 such characters; the raters
        #     found 鹽 alone in a Simplified item (survey ZH07). Hold, do not reject: one character can still be a name the tables do not know.
        if lang in ("zhs", "zht"):
            wrong = _other_script_chars(whole, lang)
            if 0 < len(wrong) < MIN_WRONG_SCRIPT[lang]:
                issues.append(Issue("wrong_script_single", HOLD, f"one character of the other Chinese script: {''.join(wrong)}"))
            # 12b2 (2026-11-26). word-level script check (script_hits): holds what the per-character lists above let through: 精准 (zht), 立足於 (zhs),
            #     a Japanese-only kanji (読). A certain character is held even when check 8c did not reject it, e.g. 於 in a zhs item.
            sh = script_hits(whole, lang)
            if sh["certain"] and not wrong:
                issues.append(Issue("wrong_script_single", HOLD, f"character of the other Chinese script: {''.join(sh['certain'][:10])}"))
            if lang == "zht":
                ww = wrong_words(whole)
                if ww:
                    issues.append(Issue("wrong_word", HOLD, f"Traditional word that is a wrong conversion (not in the zht list): {' '.join(ww[:6])}"))
            if sh["ambiguous"]:
                issues.append(Issue("wrong_script_word", HOLD, f"character right in both scripts, but written in the other script's word here: {''.join(sh['ambiguous'])}"))
            if sh["japanese"]:
                issues.append(Issue("japanese_kanji", HOLD, f"kanji that exists only in Japanese: {''.join(sh['japanese'])}"))
        # 12c (2026-11-23). Korean particle blank right after a particle that is already written: 학교에(____) 가요 with options 이/을/에/은
        #     (survey KO03); every option then doubles the particle (학교에에).
        if lang2 == "ko" and opts and all(_norm(o["content"]) in KO_PARTICLES for o in opts):
            for m in BLANK.finditer(text):
                before = text[: m.start()].rstrip()
                p = next((p for p in KO_AFTER_NOUN_PARTICLES if before.endswith(p) and len(before) > len(p)), None)
                if p:
                    issues.append(Issue("blank_after_particle", HOLD, f"the blank follows the particle '{p}' already written; every option doubles it"))
                    break
        # 12e (2026-11-23). a Korean option written in Chinese characters only (no Hangul), e.g. a Korean L4 item with four Simplified Chinese options
        if lang2 == "ko":
            han = [o["content"] for o in opts if re.search(r"[一-鿿]{4,}", str(o["content"])) and not re.search(r"[가-힯]", str(o["content"]))]
            if han:
                issues.append(Issue("foreign_option", HOLD, f"option(s) written in Chinese characters without Hangul: {str(han[0])[:30]!r}"))
        # 12d (2026-11-23). an option is already written right next to the blank: "( ㄱ ) 따라서," with 따라서 as an option (survey KO07);
        #     the completed sentence then has two connectives or repeats the option.
        long_opts = sorted({c for c in (str(o["content"]).strip(" 　.,。，、!?！？") for o in opts) if len(_norm(c)) >= 2}, key=len, reverse=True)
        for m in BLANK.finditer(text):
            after = re.sub(r"^[\s　,，、.。]+", "", text[m.end():]).lower()
            before = re.sub(r"[\s　,，、]+$", "", text[: m.start()]).lower()
            hit = next((o for o in long_opts if after.startswith(o.lower()) or before.endswith(o.lower())), None)
            if hit:
                issues.append(Issue("option_next_to_blank", HOLD, f"the option '{hit}' is already written next to the blank"))
                break

    return issues


def strip_option_labels(item: Any) -> int:
    """Remove an option's own label written into its text ("A 商店", "(A) 上午九點", "A. (A) 去爬山" as option A), in place; returns how many
    options changed. Only the option's own letter is removed, so an option that starts with another letter or a word ("A shop" as option B) stays.
    The survey sheet (tools/make_survey_sheet.py) already removed such labels before the raters saw the items; this does it in the pipeline
    (with --language-rules) so the bank holds the same text. A formatting repair, not a language fault: the item is not held for it."""
    changed = 0
    for o in _get(item, "options") or []:
        key, content = str(_get(o, "key") or "").strip(), str(_get(o, "content") or "")
        if len(key) != 1:
            continue
        new = content
        for _ in range(2):      # "A. (A) 去爬山" has the label twice
            k = re.escape(key)
            new = re.sub(rf"^\s*[\(（]?{k}[\)）.．:：]\s*|^\s*{k}\s+(?=[　-鿿가-힯])", "", new, count=1)
        if new.strip() and new != content:
            if isinstance(o, dict):
                o["content"] = new.strip()
            else:
                o.content = new.strip()
            changed += 1
    return changed


def fill_shared_blanks(items: List[Any]) -> int:
    """Fill the blank of a passage that several items share when only one of them asks about it, in place; returns how many items changed.

    The Level 3/4 templates (Korean above all) let the model write one passage for a set of questions, TOPIK style: the passage has a blank
    "( ㄱ )", one question asks what fits it, the others ask for the main idea or a detail. Banked one by one, the other items carry an empty
    blank they never ask about (rule unused_blank; in a listening transcript it cannot even be read aloud). Here the blank in those items is
    filled with the key of the item that asks about it, so each item stands alone. Items whose question uses the blank keep it. A passage
    with more than one blank, or with no item asking about its blank, is left as it is (the rules then hold it). A formatting repair of the
    set, done with --language-rules (2026-11-24, Qwen3.8 pilot: 16 Korean reading and 6 Korean listening items held for this)."""
    groups: Dict[str, List[Any]] = {}
    for it in items:
        text = str(_get(it, "text") or "")
        if len(BLANK.findall(text)) == 1:
            groups.setdefault(text, []).append(it)
    changed = 0
    for text, group in groups.items():
        askers = [it for it in group if Q_ASKS_BLANK_V2.search(str(_get(it, "question") or ""))]
        if len(askers) != 1 or len(group) < 2:
            continue
        asker = askers[0]
        key = str(_get(asker, "correct_answer") or "").strip().upper()
        tmp = json.loads(json.dumps({"options": [{"key": str(_get(o, "key")), "content": str(_get(o, "content"))} for o in _get(asker, "options") or []]}))
        strip_option_labels(tmp)
        fill = next((o["content"].strip() for o in tmp["options"] if o["key"].strip().upper() == key), "")
        if not fill:
            continue
        m = BLANK.search(text)
        before = re.sub(r"[\s,，、]+$", "", text[: m.start()])
        after = re.sub(r"^[\s,，、]+", "", text[m.end():])
        if before.endswith(fill) or after.startswith(fill):
            # the key is already written next to the blank ("따라서 ( ㄱ ) 자연" with key 따라서): drop the marker instead of doubling the word
            new = (text[: m.start()].rstrip() + " " + text[m.end():].lstrip()).strip()
        else:
            new = text[: m.start()] + fill + text[m.end():]
        for it in group:
            if it is asker:
                continue
            if isinstance(it, dict):
                it["text"] = new
            else:
                it.text = new
            changed += 1
    return changed


_ZH_SPEAKER = re.compile(r"(说话者|說話者|說話人|说话人)\s*([AB])\s*([:：])")
_KO_SPEAKER = re.compile(r"(^|(?<=[\s.?!。？！]))(가|나)\s*:\s*")


def normalize_speaker_labels(item: Any, lang: str) -> int:
    """Rewrite dialogue speaker labels to the A:/B: form the app's audio player reads (it drops A:/B: and voices the two speakers), in
    place; returns how many labels changed. Chinese: 说话者 A： / 說話者 B： -> A： / B：. Korean: 가: / 나: -> A: / B: (the en, ja and zh
    templates already write A:/B:; the original Korean templates wrote 가:/나:). Only the text (the transcript) is changed: a question
    that says "说话者 B 接下来要做什么？" keeps its words. Added 2026-11-24 (user)."""
    text = str(_get(item, "text") or "")
    if lang[:2] == "zh":
        new, n = _ZH_SPEAKER.subn(lambda m: m.group(2) + "：", text)
    elif lang[:2] == "ko":
        new, n = _KO_SPEAKER.subn(lambda m: m.group(1) + ("A: " if m.group(2) == "가" else "B: "), text)
        if n < 2:          # a single "가:" is not a dialogue (and may be a word); leave the text alone
            return 0
    else:
        return 0
    if n:
        if isinstance(item, dict):
            item["text"] = new
        else:
            item.text = new
    return n


def fix_script(item: Any, lang: str) -> int:
    """Rewrite a zhs/zht item that mixes the two Chinese scripts into the requested script, in place; returns how many fields changed.
    A field is converted only when script_hits() finds a character that exists in the other script only (certain), with the phrase-based
    converter (zht: s2tw, zhs: t2s), and only kept when the converted field has no such character left. Fields in the right script are never touched,
    so right-script variants (台, 吃, 群) stay. Used under --language-rules before the rule checks (added 2026-11-26, user)."""
    if lang not in ("zhs", "zht"):
        return 0
    script_hits("", lang)   # loads the converters into _CC
    if not _CC:
        return 0
    conv = _CC["s2tw"] if lang == "zht" else _CC["t2s"]

    def fix(s):
        s = str(s or "")
        if not script_hits(s, lang)["certain"]:
            return s
        new = conv.convert(s)
        return new if not script_hits(new, lang)["certain"] else s

    changed = 0
    for name in ("text", "question"):
        old = str(_get(item, name) or "")
        new = fix(old)
        if new != old:
            _set(item, name, new)
            changed += 1
    for o in _get(item, "options") or []:
        old = str(_get(o, "content") or "")
        new = fix(old)
        if new != old:
            _set(o, "content", new)
            changed += 1
    return changed


KO_AFTER_NOUN_PARTICLES = ["에서", "에게", "한테", "까지", "부터", "에", "의"]
KO_PARTICLES = set(PARTICLE_FORM) | {"에", "에서", "에게", "한테", "께", "께서", "의", "도", "만", "까지", "부터", "보다", "처럼"}


LEXICAL_L4_REACH = 0.20


def verdict(issues: List[Issue]) -> str:
    """'reject' if any issue rejects, 'hold' if any holds, else 'ok'."""
    sev = {i.severity for i in issues}
    return REJECT if REJECT in sev else HOLD if HOLD in sev else "ok"
