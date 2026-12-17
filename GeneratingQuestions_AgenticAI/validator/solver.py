# damida - 2026-11-16 - new: blind solver, an LLM answers the item WITHOUT the key and judges every option
"""
Blind solve check: the second safeguard after the rule checks (validator/item_checks.py).

The first version of the reviewer (validator/evaluator.py) saw the key and was asked "is this item good?"; it tended to agree. The human
form showed it accepting items with no correct option (Korean blanks), two correct options, or a question the passage
cannot answer. (Since 2026-11-16 the reviewer is key-blind too; the solver stays a separate check with a model of another family.) The solver is asked a different question: it gets the item WITHOUT the key, must judge every option on
its own (for a blank: write the completed sentence first), and say whether the stimulus alone answers the question.

An item passes only when
  * the solver says the stimulus is enough to answer (answerable = true),
  * exactly one option is judged "correct", and that option is the key, and
  * the solver lists no "major" problem (question vs stimulus mismatch, wrong wording, placeholder text, ...).
Anything else -> the item is held for the operator (not banked). A solver CALL failure also holds the item.

The solver may be a different model from the reviewer (main.py --solver-model / --solver-provider). A stronger model
than the generator should be used; a 7-8B model solving its own items repeats its own mistakes.
"""

import json
import logging
import os
import re
from typing import Any, Dict

logger = logging.getLogger(__name__)

LANG_NAME = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese (Simplified)",
             "zht": "Chinese (Traditional)", "es": "Spanish"}

PROMPT = """You are an expert {lang_name} teacher taking a {lang_name} language test ({section} section).
The item below was written by an AI and MAY BE BROKEN. Do not assume it is well-formed. You are NOT told the key.

STIMULUS ({stim_kind}):
<<<
{stimulus}
>>>

QUESTION:
{question}

OPTIONS:
{options}

Judge every option on its own:
- If the question asks to fill a blank, first write the full sentence with the option put into the blank ("filled"),
  then judge whether that sentence is grammatical, natural, and fits the context. A sentence that repeats a verb
  ("카페에 가서 갔습니다"), uses the wrong particle form ("출구이 있습니다") or is otherwise unnatural is NOT correct.
- Otherwise judge whether the option answers the question AND is supported by the stimulus alone (no outside facts,
  no guessing about a passage that is missing or cut off).
- Two options that mean the same thing are either both correct or both incorrect.
status: "correct", "incorrect" or "unclear".

Then say whether the stimulus is enough to answer the question at all ("answerable"): false if the passage is
missing, cut off, only repeats the question, does not contain the blank the question asks about, names different
people than the question, or does not discuss what the question asks.
List concrete problems of the item in "problems", each with a severity:
- "major": a learner cannot answer reliably or the item teaches something wrong: the question asks about something
  the stimulus does not say (other people, other topic, a different addressee than in the text), a wrong or unnatural
  instruction or question wording in the target language (e.g. a verb that does not fit the task), the key is
  defensible only by outside knowledge, a distractor is also defensible, a placeholder or leftover such as
  "[INSERT CONTENT HERE]" or an unused blank marker.
- "minor": style only (spacing, slightly stiff wording) that does not change the answer.
Do not report the option letters or the instruction line ("阅读下文，选出正确答案") as problems. Empty list if none.

Answer with JSON only:
{{"options": [{{"key": "A", "filled": "<completed sentence or empty>", "status": "correct|incorrect|unclear",
"why": "<short>"}}, ...], "answerable": true|false,
"problems": [{{"severity": "major|minor", "problem": "<short>"}}, ...]}}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "options": {"type": "array", "items": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "filled": {"type": "string"},
                           "status": {"type": "string", "enum": ["correct", "incorrect", "unclear"]},
                           "why": {"type": "string"}},
            "required": ["key", "filled", "status", "why"], "additionalProperties": False}},
        "answerable": {"type": "boolean"},
        "problems": {"type": "array", "items": {
            "type": "object",
            "properties": {"severity": {"type": "string", "enum": ["major", "minor"]}, "problem": {"type": "string"}},
            "required": ["severity", "problem"], "additionalProperties": False}},
    },
    "required": ["options", "answerable", "problems"],
    "additionalProperties": False,
}
SYSTEM = "You are a careful language test taker and item reviewer. You answer with raw JSON only."

# damida - 2026-11-24 - solver v2 (option; the paper's validator uses v1): on the Qwen3.8 pilot and on v4 the v1 solver SAW most
# unanswerable items but labelled the problem "minor" (e.g. "option C is numerically equivalent", "the question 请选出正确答案 does not
# say what to select"), so they passed. v2 (a) lists problems that are always major and (b) asks for the evidence: the exact words of the
# stimulus that make the key correct; software checks that they are in the stimulus.
PROMPT_V2 = PROMPT.replace(
    """- "minor": style only (spacing, slightly stiff wording) that does not change the answer.""",
    """  ALWAYS major (never minor), also when you still found one best option:
    * a second option can also be defended from the stimulus (also "approximately equal", "arguably also correct");
    * the answer is not stated in the stimulus and has to be guessed or inferred from world knowledge;
    * the question does not say what to choose (only "choose the correct answer" with nothing to answer);
    * the stimulus stops before the information the question needs, or only repeats the question;
    * facts in the stimulus contradict each other (times, numbers, who did what);
    * an option names a speaker the learner cannot identify from the stimulus (e.g. man/woman when the speakers are only A and B).
- "minor": style only (spacing, slightly stiff wording) that does not change the answer.
Ask yourself: would a learner who fully understood the stimulus still hesitate between two options? If yes, that is a major problem.

EVIDENCE: copy, word for word, the shortest part of the STIMULUS (at most two sentences) that shows the key you chose is correct.
Leave it empty only for an item that tests form rather than content (a blank to fill, "choose what you heard", the reading of a word).""").replace(
    """"problems": [{{"severity": "major|minor", "problem": "<short>"}}, ...]}}""",
    """"problems": [{{"severity": "major|minor", "problem": "<short>"}}, ...], "evidence": "<exact words of the stimulus or empty>"}}""")
SCHEMA_V2 = json.loads(json.dumps(SCHEMA))
SCHEMA_V2["properties"]["evidence"] = {"type": "string"}
SCHEMA_V2["required"] = SCHEMA["required"] + ["evidence"]
# items that test form: no evidence sentence is expected
_FORM_Q = re.compile(r"빈칸|들어갈|들린 것|들은 것을 고르|空欄|入る|きいた とおり|聞いたとおり|よみかた|読み方|填|空格|空白|聽到|听到|blank|\bfill\b|complete the sentence|what you hear|matches what you hear|reading of", re.I)


def _get(item, name, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


_PREFIX = re.compile(r"^\s*[\(（]?[A-Da-d][\)）\.．:：]\s*")   # "(A) ", "A. " written by the generator


def build_prompt(item: Any, lang: str, v2: bool = False) -> str:
    opts = _get(item, "options") or []
    lines = []
    for o in opts:
        k = o.get("key") if isinstance(o, dict) else o.key
        c = o.get("content") if isinstance(o, dict) else o.content
        lines.append(f"{k}. {_PREFIX.sub('', str(c or '')).strip()}")
    section = _get(item, "section") or "reading"
    return (PROMPT_V2 if v2 else PROMPT).format(lang_name=LANG_NAME.get(lang, lang), section=section,
                         stim_kind="transcript of the audio" if section == "listening" else "text the learner reads",
                         stimulus=_get(item, "text") or "", question=_get(item, "question") or "",
                         options="\n".join(lines))


def decide(raw: Any, key: str, item: Any = None) -> Dict[str, Any]:
    """Turn the solver's JSON into a verdict: pass / hold, with the reason. With item (solver v2) the evidence is checked too."""
    if not isinstance(raw, dict) or not isinstance(raw.get("options"), list):
        return {"solver_verdict": "hold", "solver_reason": "solver returned no usable JSON", "solver_raw": raw}
    correct = sorted({str(o.get("key", "")).strip().upper() for o in raw["options"]
                      if isinstance(o, dict) and o.get("status") == "correct"})
    unclear = sorted({str(o.get("key", "")).strip().upper() for o in raw["options"]
                      if isinstance(o, dict) and o.get("status") == "unclear"})
    problems = [p if isinstance(p, dict) else {"severity": "major", "problem": str(p)} for p in raw.get("problems") or []]
    major = [p.get("problem", "") for p in problems if p.get("severity") == "major"]
    out = {"solver_correct": correct, "solver_unclear": unclear, "solver_answerable": raw.get("answerable"),
           "solver_problems": problems, "solver_options": raw["options"]}
    key = (key or "").strip().upper()
    if raw.get("answerable") is False:
        reason = "the stimulus does not answer the question"
    elif not correct:
        reason = "no option is correct" + (f" ({unclear} unclear)" if unclear else "")
    elif len(correct) > 1:
        reason = f"more than one option is correct: {correct}"
    elif correct[0] != key:
        reason = f"the solver's answer {correct[0]} is not the key {key}"
    elif major:
        reason = "major problem: " + "; ".join(major)
    elif item is not None and _evidence_missing(raw, item):
        out["solver_evidence"] = raw.get("evidence")
        reason = "no evidence in the stimulus for the key (the quoted words are not in the text, or nothing was quoted)"
    else:
        return {**out, "solver_verdict": "pass", "solver_reason": "exactly one correct option, equal to the key"}
    return {**out, "solver_verdict": "hold", "solver_reason": reason}


def _n(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    return "".join(ch for ch in s if ch.isalnum())


def _evidence_missing(raw: dict, item: Any) -> bool:
    """True when a content item gives no evidence, or evidence that is not in the stimulus (each fragment of 4+ characters must be)."""
    if _FORM_Q.search(str(_get(item, "question") or "")):
        return False
    ev = str(raw.get("evidence") or "").strip()
    text = _n(_get(item, "text") or "")
    if not ev:
        return True
    frags = [f for f in (_n(x) for x in re.split(r"\.\.\.|…|\n", ev)) if len(f) >= 4]
    return not frags or not all(f in text for f in frags)


def solve_item(client, item: Any, lang: str, v2: bool = False) -> Dict[str, Any]:
    """Run the blind solver on one item. client: LLMClient or AnthropicJSONClient (anything with generate_json). v2: solver v2."""
    try:
        if v2 and hasattr(client, "schema"):
            client.schema = SCHEMA_V2
        raw = client.generate_json(prompt=build_prompt(item, lang, v2=v2), system_prompt=SYSTEM)
    except Exception as exc:   # a broken solver must not let items through
        logger.warning(f"  [solver] call failed ({exc}); item held for the operator")
        return {"solver_verdict": "hold", "solver_reason": f"solver call failed: {exc}", "solver_error": True}
    return decide(raw, str(_get(item, "correct_answer") or ""), item if v2 else None)


class AnthropicJSONClient:
    """Minimal Claude client with the generate_json() interface of core.llm_client.LLMClient (solver only).
    Uses structured output with SCHEMA, so the reply is always the solver's JSON. Key: ANTHROPIC_API_KEY (.env)."""

    def __init__(self, model: str = "claude-haiku-5-5", effort: str = "medium"):
        import anthropic
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort
        self.schema = SCHEMA
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def generate_json(self, prompt: str, system_prompt: str = None, **_):
        msg = self.client.messages.create(
            model=self.model, max_tokens=4000, system=system_prompt or SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": self.schema}})
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += msg.usage.input_tokens
        self.usage["completion_tokens"] += msg.usage.output_tokens
        text = next((b.text for b in msg.content if b.type == "text"), "")
        return json.loads(text)


def make_solver_client(provider: str, model: str, temperature=None):
    """'anthropic' -> AnthropicJSONClient; any other provider -> core.llm_client.LLMClient at temperature 0."""
    if provider == "anthropic":
        return AnthropicJSONClient(model=model)
    from core.llm_client import LLMClient
    return LLMClient(provider=provider, model=model, temperature=0.0 if temperature is None else temperature)
