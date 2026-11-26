# damida - 2026-11-13 - new: passage-level lexical profile of the generated items (analysis only, pipeline unchanged)
"""
Does the vocabulary of the generated passages get harder from L1 to L4?

Every unique stimulus text (passage, sentence, word or audio script; one per template and model, items that share a
passage count it once) is tokenized with a standard tool, its content words are looked up in the same level word list
the code gate uses (validator/vocab.py), and each listed word is placed in the project band of its easiest listed
level (Table "levels" of the paper: band 1 = the lowest list level, band 2 = the rest of the L2 range, band 3 = the L3
range, band 4 = the L4 range). Nothing here changes the pipeline or any earlier result.

Tokenizers (separate venv, so the pipeline venv stays untouched):
    python3 -m venv ../.venv_lex
    ../.venv_lex/bin/pip install fugashi unidic-lite kiwipiepy jieba "spacy>=3.7,<3.8" opencc-python-reimplemented
    ../.venv_lex/bin/python -m spacy download en_core_web_sm
    ../.venv_lex/bin/python -B tools/lexical_profile.py            # writes exp/lexical/profile.json

  EN  spaCy en_core_web_sm: NOUN, VERB, ADJ, ADV, INTJ (PROPN only as a one-word stimulus the list has); lemma, then the
      surface form
  JA  fugashi + unidic-lite: 名詞, 動詞, 形容詞, 形状詞, 副詞, 感動詞 without 固有名詞 and 数詞; 非自立可能 words (見る, いる,
      する, ない) only where they stand alone (not after て/で, a noun, a verb or an adjective); written base form,
      then lemma, then (kana-only words) the reading
  KO  kiwipiepy: NNG (+하다/되다 when a verb or adjective suffix follows), VV/VA (+다), XR (+하다), MAG, IC
  ZH  jieba (posseg) after OpenCC t2s for Traditional text, looked up in the Simplified TOCFL list (the two script
      lists are the same TOCFL list): nouns (not person names), verbs, adjectives, adverbs, idioms, time and place
      words, interjections
A stimulus that is itself one list entry (a word or set phrase such as おはようございます) counts as that one word.
Proper nouns, numerals, function words, verbs inside compound particles (について, として, 에 대해, 을 위해) and words in
another script are not counted. Speaker labels (A:, 가:, 说话者 A：),
bracketed placeholders ([INSERT CONTENT HERE]) and the fixed instruction line of the Chinese templates
(阅读短文，选出正确答案：; also "Select the real English word from the list below." in a few English L1 items) are
removed first.

Statistics: the share of listed content words above band 2 (i.e. of L3 or L4 level), per level, as the mean of the
four languages (so every level has the same language mix); 95% CI from a cluster bootstrap whose clusters are the
items of one model and template, resampled within each language and level (B = 10,000, seed 20261113); two-sided
bootstrap p-value of each step L1->L2, L2->L3, L3->L4.
"""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from result_index import load_indexed  # noqa: E402
from validator import vocab  # noqa: E402

from evalsrc import RUNS  # noqa: E402
LANGS = ("en", "ja", "ko", "zh")
B, SEED = 10_000, 20261113
OUT = ROOT / "exp" / "lexical"

# ---------------------------------------------------------------- cleaning
# an instruction sentence at the start of the stimulus (the Chinese templates put one there, e.g. 阅读短文，选出正确答案：;
# a few English L1 items do the same, e.g. "Select the real English word from the list below.")
_INSTR = re.compile(r"^\s*(?:(?:阅读|閱讀)[^:：。\n]*[:：。]|(?:Select|Choose|Complete|Read|Listen)\b[^.:\n]*[.:])")
_CLEAN = [
    re.compile(r"(?:说话者|說話者)\s*[A-Z]\s*[：:]"),                           # zh speaker label
    re.compile(r"(?<![A-Za-z])[A-Z]\s*[：:](?!\d)"),                             # A: / B：
    re.compile(r"(?:^|(?<=\s))(?:가|나|남|여|남자|여자)\s*:", re.M),              # Korean speaker labels
    re.compile(r"(?:^|(?<=\s))[男女]\s*[：:]", re.M),                           # 男： 女：
    re.compile(r"\[[A-Z][A-Z ]+\]"),                                            # [INSERT CONTENT HERE]
]


def clean(text):
    text = _INSTR.sub(" ", unicodedata.normalize("NFKC", text), count=1)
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


WORDS = {"en": words_en, "ja": words_ja, "ko": words_ko, "zh": words_zh}
LIST_OF = {"en": "en", "ja": "ja", "ko": "ko", "zh": "zhs"}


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
    if not key or (lang == "en" and " " in key):
        return None
    lv = lookup(lang, [key])
    return (key, lv) if lv else None


def profile(lang, text):
    """Counter of bands (1-4) and 'out' for the content words of one text, plus the word list for checking."""
    c, detail = Counter(), []
    text = clean(text)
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


# ---------------------------------------------------------------- data
def collect():
    zh = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
    dirs = {Path(p).name: ROOT / p for _, p in RUNS}
    import evalsrc  # damida 2026-11-17: judge/reviewer set (EVAL_SET)
    val = load_indexed(ROOT / evalsrc.VAL[0], dirs)
    rows = []                     # one row per (model, template, unique text)
    for model, path in RUNS:
        run = ROOT / path
        pick = zh[run.name]
        for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            lang, lv, sec = d.name.split("_")
            if lang in ("zhs", "zht") and lang != pick:
                continue
            f = d / f"{lang}_items.json"
            if not f.exists():
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
            items = data["items"] if isinstance(data, dict) else data
            texts = {}
            for idx, it in enumerate(items):
                v = val.get((run.name, d.name, idx))
                if v is None:
                    raise SystemExit(f"missing reviewer result for {(run.name, d.name, idx)}")
                banked = v["verdict"] == "accept" and not v.get("needs_review")
                full = " ".join([it["text"], it.get("question") or ""] + [o["content"] for o in it["options"]])
                t = texts.setdefault(it["text"].strip(), {"banked": False, "full": []})
                t["banked"] |= banked
                t["full"].append(full)
            L = "zh" if lang.startswith("zh") else lang
            for text, t in texts.items():
                rows.append({"model": model, "template": d.name, "lang": L, "level": int(lv[1:]), "section": sec,
                             "text": text, "banked": t["banked"], "full": t["full"]})
    return rows


def main():
    rows = collect()
    n_items_check = 0
    for r in rows:
        c, det = profile(r["lang"], r["text"])
        r["bands"], r["words"] = c, det
        cf = Counter()
        for full in r["full"]:                 # sensitivity: everything the learner reads, per item
            cf += profile(r["lang"], full)[0]
        r["bands_full"] = cf
        n_items_check += len(r["full"])
    assert n_items_check in (1174, 1167, 1359, 1325), n_items_check   # 1359: round 2 (2026-11-18)   # 1174: zh_pick of the original judge; 1167: zh_pick after the key-blind judge (2026-11-17)

    clusters = sorted({(r["model"], r["template"]) for r in rows})
    ci_of = {k: i for i, k in enumerate(clusters)}
    meta = {k: (next(r["lang"] for r in rows if (r["model"], r["template"]) == k),
                next(r["level"] for r in rows if (r["model"], r["template"]) == k)) for k in clusters}

    def sums(key="bands", only_banked=False, out_as_4=False):
        """per cluster: [band1, band2, band3, band4, out]."""
        M = np.zeros((len(clusters), 5))
        for r in rows:
            if only_banked and not r["banked"]:
                continue
            c = r[key]
            i = ci_of[(r["model"], r["template"])]
            for b in (1, 2, 3, 4):
                M[i, b - 1] += c.get(b, 0)
            M[i, 4] += c.get("out", 0)
        if out_as_4:
            M[:, 3] += M[:, 4]
            M[:, 4] = 0
        return M

    langs_of = np.array([LANGS.index(meta[k][0]) for k in clusters])
    level_of = np.array([meta[k][1] for k in clusters])

    rng = np.random.default_rng(SEED)
    W = np.zeros((B, len(clusters)))
    for li in range(4):
        for lv in (1, 2, 3, 4):
            idx = np.where((langs_of == li) & (level_of == lv))[0]
            draws = rng.choice(idx, size=(B, len(idx)), replace=True)
            for k in range(len(idx)):
                np.add.at(W, (np.arange(B), draws[:, k]), 1)

    def shares(M, w):
        """w: (R, clusters) weights -> dict of arrays (R, lang, level) for each measure."""
        out = {}
        S = np.einsum("rc,cb->rcb", w, M)                     # (R, clusters, 5)
        agg = np.zeros((w.shape[0], 4, 4, 5))
        for li in range(4):
            for lv in (1, 2, 3, 4):
                m = (langs_of == li) & (level_of == lv)
                agg[:, li, lv - 1] = S[:, m].sum(axis=1)
        listed = agg[..., :4].sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["coverage"] = 100 * listed / agg.sum(-1)
            for b in range(4):
                out[f"band{b + 1}"] = 100 * agg[..., b] / listed
            for k in (1, 2, 3):                                # share of listed words above the ceiling of Lk
                out[f"above{k}"] = 100 * agg[..., k:4].sum(-1) / listed
            out["mean_band"] = (agg[..., :4] * np.arange(1, 5)).sum(-1) / listed
        out["listed"] = listed
        out["tokens"] = agg.sum(-1)
        return out

    def pval(d):
        d = d[~np.isnan(d)]
        return max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))

    def ci(x):
        x = x[~np.isnan(x)]
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    def holm(steps):
        keys = sorted(steps, key=lambda k: steps[k]["p"])
        running = 0.0
        for rank, k in enumerate(keys):
            running = max(running, min(1.0, (len(keys) - rank) * steps[k]["p"]))
            steps[k]["p_holm"] = running

    def analyse(M):
        """Step Lk -> Lk+1 is measured by the share of listed words above the ceiling of Lk (measure above<k>):
        the lists cannot tell a word below the lowest list level from one at it, so L1 and L2 differ only in
        words above band 1, L2 and L3 in words above band 2, L3 and L4 in words above band 3."""
        pt = shares(M, np.ones((1, len(clusters))))
        bt = shares(M, W)
        res = {"by_language": {}, "pooled": {}, "steps": {}, "steps_by_language": {}}
        for li, lang in enumerate(LANGS):
            res["by_language"][lang] = {lv: {k: float(pt[k][0, li, lv - 1]) for k in pt} for lv in (1, 2, 3, 4)}
            st = {}
            for a in (1, 2, 3):
                key = f"above{a}"
                d = bt[key][:, li, a] - bt[key][:, li, a - 1]
                st[f"L{a}-L{a + 1}"] = {"measure": key, "lower": float(pt[key][0, li, a - 1]),
                                        "upper": float(pt[key][0, li, a]),
                                        "diff": float(pt[key][0, li, a] - pt[key][0, li, a - 1]),
                                        "ci": ci(d), "p": pval(d)}
            holm(st)
            res["steps_by_language"][lang] = st
        for lv in (1, 2, 3, 4):                                # mean of the four languages
            res["pooled"][lv] = {k: float(np.nanmean(pt[k][0, :, lv - 1])) for k in pt
                                 if k not in ("listed", "tokens")}
            res["pooled"][lv]["tokens"] = float(pt["tokens"][0, :, lv - 1].sum())
        st = {}
        for a in (1, 2, 3):
            key = f"above{a}"
            lo, hi = pt[key][0, :, a - 1].mean(), pt[key][0, :, a].mean()
            d = bt[key][:, :, a].mean(axis=1) - bt[key][:, :, a - 1].mean(axis=1)
            st[f"L{a}-L{a + 1}"] = {"measure": key, "lower": float(lo), "upper": float(hi), "diff": float(hi - lo),
                                    "ci": ci(d), "p": pval(d)}
        holm(st)
        res["steps"] = st
        return res

    out = {"B": B, "seed": SEED, "clusters": len(clusters), "passages": len(rows),
           "passages_by_language_level": {f"{l}_L{v}": sum(1 for r in rows if r["lang"] == l and r["level"] == v)
                                          for l in LANGS for v in (1, 2, 3, 4)},
           "band_map": BAND,
           "main": analyse(sums()),
           "banked_only": analyse(sums(only_banked=True)),
           "with_question_options": analyse(sums("bands_full")),
           "out_of_list_as_band4": analyse(sums(out_as_4=True))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "profile.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "words.jsonl", "w", encoding="utf-8") as fh:      # every counted word, for spot checks
        for r in rows:
            fh.write(json.dumps({k: r[k] for k in ("model", "template", "text", "banked", "words")},
                                ensure_ascii=False) + "\n")

    def fmt_steps(st):
        return "; ".join(f"{k} {v['measure']} {v['lower']:.1f}->{v['upper']:.1f} ({v['diff']:+.1f} "
                         f"[{v['ci'][0]:+.1f},{v['ci'][1]:+.1f}] p={v['p']:.4f} holm={v['p_holm']:.4f})"
                         for k, v in st.items())

    m = out["main"]
    print("passages", len(rows), "clusters", len(clusters))
    for lang in LANGS:
        for lv in (1, 2, 3, 4):
            c = m["by_language"][lang][lv]
            print(f"{lang} L{lv} pass={out['passages_by_language_level'][f'{lang}_L{lv}']:3d} "
                  f"tok={c['tokens']:5.0f} cov={c['coverage']:5.1f} "
                  + " ".join(f"b{b}={c[f'band{b}']:5.1f}" for b in (1, 2, 3, 4))
                  + f" mean={c['mean_band']:.2f}")
        print("   ", fmt_steps(m["steps_by_language"][lang]))
    for name in ("main", "banked_only", "with_question_options", "out_of_list_as_band4"):
        a = out[name]
        print(name, {lv: f"mean={v['mean_band']:.2f} cov={v['coverage']:.1f}" for lv, v in a["pooled"].items()})
        print("   ", fmt_steps(a["steps"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
