# damida - 2026-11-24 - edit: LANGUAGE_JUDGE_MODEL env (Claude through OpenRouter)
# damida - 2026-11-23 - new: language judge as a validator step (main.py --language-judge); prompt moved here from tools/judge_language.py
"""
Language judge: one Claude call per item that passed every other check. It answers one question the key-blind judge does not: is the language
of the item clean (no word of another language, no misspelling or non-word, no cut-off text, the right Chinese script, no grammar error that
changes the sense)? Stiff wording is listed as minor and does not fail the item.

On v4 (bank v2+blind, 354 items) this strict "language-only" prompt found 12 of the 15 language faults the survey raters reported on 48 items
(with the language rules: 13 of 15); the key-aware variant found 10 of 15 and is not used here (exp/check/language_judge_v4.md).
A failed item, or a failed call, is HELD for the operator (not rejected): the judge also flags intended wrong forms in distractors.
"""
import json
import logging
import os
import re
from typing import Any, Dict

logger = logging.getLogger(__name__)

PRICE = {"claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50), "anthropic/claude-sonnet-5.5": (2.00, 10.00)}
LANG = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Simplified Chinese", "zht": "Traditional Chinese", "es": "Spanish"}
SYSTEM = "You are a native-level proofreader and language assessment expert. You answer with raw JSON only."
PROMPT = """Proofread one multiple-choice item of a {lang} language test. The item was written by an AI and may contain language faults.
You are not told the answer; do not solve the item. Only judge the language of the text.

TEXT (stimulus / audio transcript):
{text}

QUESTION:
{question}

OPTIONS:
{options}

Major faults (any one makes language_ok false):
 a) a word or character of another language or script inside the text (for example English or Vietnamese words inside Korean; Latin words in a {lang} item unless it is a name or a standard abbreviation)
 b) a misspelling, a non-word or a wrongly written character (also in the options)
 c) garbled or cut-off text, a sentence that stops, a blank or bracket that does not match
 d) the wrong Chinese script for this item (the item must be {script}) - Chinese items only
 e) a grammar error or wrong particle that changes the meaning or makes the sentence ungrammatical
Minor faults (do NOT make language_ok false): stiff or translated-sounding wording, an odd but understandable collocation, repetition.

{key_note}Answer with JSON only:
{{"language_ok": true or false, "major": [{{"type": "a|b|c|d|e", "quote": "<the exact words>", "why": "<short>"}}], "minor": ["<short>"]}}"""


KEY_NOTE = """The correct option is {key}. The other options are distractors.
If the item tests the correct form, spelling, particle or greeting (the question asks which form is right, or which fits a blank), a wrong form in a
DISTRACTOR is intended and is NOT a fault. A fault in the text, the question or the correct option ({key}) is always a fault, and so is a distractor
fault in an item that does not test form (for example a typo in a distractor of a reading-comprehension question).
"""



def _get(x, name, default=None):
    return x.get(name, default) if isinstance(x, dict) else getattr(x, name, default)


def build_prompt(item: Any, lang: str, protocol: str = "language-only") -> str:
    opts = "\n".join(f"{_get(o, 'key')}. {_get(o, 'content')}" for o in _get(item, "options") or [])
    script = {"zhs": "Simplified Chinese characters only", "zht": "Traditional Chinese characters only"}.get(lang, "n/a")
    return PROMPT.format(lang=LANG.get(lang, lang), text=_get(item, "text") or "", question=_get(item, "question") or "", options=opts, script=script,
                         key_note=KEY_NOTE.format(key=_get(item, "correct_answer")) if protocol == "key-aware" else "")


def parse(raw: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        j = json.loads(m.group(0)) if m else None
    except Exception:
        j = None
    if not (j and isinstance(j.get("language_ok"), bool)):
        return {"parse_ok": False, "raw": (raw or "")[:500]}
    return {"parse_ok": True, "language_ok": j["language_ok"], "major": j.get("major") or [], "minor": j.get("minor") or []}


class LanguageJudge:
    """Claude language judge (key: ANTHROPIC_API_KEY in .env)."""

    def __init__(self, model: str = None):
        import anthropic
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
        model = model or os.environ.get("LANGUAGE_JUDGE_MODEL", "claude-sonnet-5-5")   # OpenRouter id via tools/via_openrouter_claude.sh
        self.client, self.model = anthropic.Anthropic(), model
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def judge(self, item: Any, lang: str) -> Dict[str, Any]:
        """{'language_ok': bool, 'major': [...], ...}; a failed call or an unreadable reply gives language_ok False with 'error'."""
        try:
            msg = self.client.messages.create(model=self.model, max_tokens=900, system=SYSTEM,
                                              messages=[{"role": "user", "content": build_prompt(item, lang)}])
        except Exception as exc:
            logger.warning(f"  [language judge] call failed ({exc}); item held for the operator")
            return {"language_ok": False, "error": f"call failed: {exc}", "major": []}
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += msg.usage.input_tokens
        self.usage["completion_tokens"] += msg.usage.output_tokens
        r = parse("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
        if not r["parse_ok"]:
            return {"language_ok": False, "error": "unreadable reply", "major": [], "raw": r["raw"]}
        return r
