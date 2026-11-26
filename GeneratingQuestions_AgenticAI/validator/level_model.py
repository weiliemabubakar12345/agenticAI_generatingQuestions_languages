# damida - 2026-11-20 - new (validator v3): a small frozen model that estimates P(the judge agrees with the claimed level) of an L3/L4 item from the word-list
#                       composition of its text and the size and structure of the item. Trained ONLY on the final run v3 (tools/train_level_model.py);
#                       v4 is the held-out test. Needs the tokenizer packages of validator/level_check.py.
"""
Features (11 numbers + level interactions): share of content words in band 1, 2, 3, 4 and outside the lists; log(1 + passage size: CJK characters, or English
words); log(1 + number of sentences); log(1 + length of the question); log(1 + mean length of an option); 1 for a listening item. The model is a logistic
regression on these features, the claimed level (one-hot) and the features multiplied by "level 3" and "level 4". Coefficients: validator/level_model_v3.json.
"""
import json
import math
import re
from pathlib import Path

from validator import level_check

MODEL_FILE = Path(__file__).resolve().parent / "level_model_v3.json"
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
_MODEL = {}


def _get(item, name, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def features(item, lang: str, level: int):
    f = level_check.level_facts(item, lang, level)
    if not f or f["words"] == 0:
        return None
    w, b = f["words"], f["bands"]
    text = str(_get(item, "text") or "")
    n = len(CJK.findall(text)) if not lang.startswith("en") else len(re.findall(r"[A-Za-z']+", text))
    sents = len([s for s in re.split(r"[。！？!?\.]\s*", text) if s.strip()])
    opts = _get(item, "options") or []
    olen = sum(len(str(o.get("content") if isinstance(o, dict) else o.content)) for o in opts) / max(len(opts), 1)
    section = _get(item, "section") or "reading"
    return [b[1] / w, b[2] / w, b[3] / w, b[4] / w, (w - f["listed"]) / w, math.log1p(n), math.log1p(sents),
            math.log1p(len(str(_get(item, "question") or ""))), math.log1p(olen), 1.0 if section == "listening" else 0.0]


def design(x, level: int):
    hot = [1.0 if level == k else 0.0 for k in (1, 2, 3, 4)]
    return list(x) + hot + [v * hot[2] for v in x] + [v * hot[3] for v in x]


def model():
    if not _MODEL:
        _MODEL.update(json.loads(MODEL_FILE.read_text(encoding="utf-8")))
    return _MODEL


def p_agree(item, lang: str, level: int):
    """P(the key-blind judge agrees that the item is of the claimed level); None when the text has no words to profile."""
    x = features(item, lang, level)
    if x is None:
        return None
    m = model()
    z = m["w"][0] + sum(wi * (v - mu) / sd for wi, v, mu, sd in zip(m["w"][1:], design(x, level), m["mu"], m["sd"]))
    return 1.0 / (1.0 + math.exp(-z))
