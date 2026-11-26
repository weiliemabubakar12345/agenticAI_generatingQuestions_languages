# damida - 2026-11-05 - new: reads the output contract (keys + rules) from each loc/prompts template
# damida - 2026-11-06 - edit: json_schema(strict_counts=...) for mode schema-strict (array lengths the template states)
"""
The output contract of a generator prompt, read from the prompt file itself.

The templates in loc/prompts are the specification: the [CRITICAL TEMPLATE CONTRACT] block
(en, ja, ko) or the JSON field list (zhs, zht) fixes the keys, and the rule lines fix values
such as "level" MUST be set strictly to 1. Nothing here is hand-coded per file, so a change
to a template changes the contract with it.

Only rules the template states explicitly are enforced. Single example values (e.g. zh
"discrimination: 0.75") are illustrations, not rules, and are not checked. Two rules are
applied to every template because they define the field: subTotal == number of
questionDetails, and guessing == correct options / options (0.0 when there are none).

json_schema() turns the keys and the fixed values into a JSON schema for structured output.
Ranges, counts and the audio prefix stay out of the schema (not every backend supports
minimum / minItems) and are checked by validator.format_check.
"""

import json
import re
from functools import lru_cache
from loc.prompt_loader import PROMPTS_DIR, resolve_prompt_path

# JSON type of every key the templates use. Text fields may be null in some templates
# (e.g. en L2 listening "description": null), so they allow null everywhere.
KEY_TYPES = {
    "id": "integer",
    "description": ["string", "null"],
    "picUrl": ["string", "null"],
    "audioUrl": ["string", "null"],
    "subTotal": "integer",
    "level": "integer",
    "difficulty": "number",
    "discrimination": "number",
    "guessing": "number",
    "category_id": "integer",
    "sequence": "integer",
    "isAnswer": "integer",
}

_NUM = r"(-?\d+(?:\.\d+)?)"


def _example_keys(text: str):
    """Keys of the JSON example after [CRITICAL TEMPLATE CONTRACT] (en, ja, ko)."""
    start = text.find("[CRITICAL TEMPLATE CONTRACT]")
    block = text[text.find("\n[", start):].strip()
    issue = None
    try:
        example = json.loads(block)
    except json.JSONDecodeError:
        # ko/level4_listening writes “...” instead of "..." in its example; read past it, but report it
        example = json.loads(block.replace("“", '"').replace("”", '"'))
        issue = "example JSON in the template is invalid (curly quotes)"
    item = example[0]
    detail = item["questionDetails"][0]
    choice = (detail.get("choices") or [{"description": None, "isAnswer": 0, "picUrl": None}])[0]
    return list(item), list(detail), list(choice), issue


def _field_list_keys(text: str):
    """Keys of the indented field list under 【JSON 输出格式规范】 (zhs, zht)."""
    levels = {0: [], 2: [], 4: []}
    for line in text.splitlines():
        m = re.match(r"^( *)- ([A-Za-z_]+):", line)
        if m and len(m.group(1)) in levels:
            levels[len(m.group(1))].append(m.group(2))
    return levels[0], levels[2], levels[4], None


def _rule(text: str, *patterns):
    for p in patterns:
        m = re.search(p, text, re.MULTILINE)
        if m:
            return m.groups() if len(m.groups()) > 1 else m.group(1)
    return None


@lru_cache(maxsize=None)
def load_contract(lang: str, level: int, section: str) -> dict:
    """Contract of loc/prompts/<lang>/level<level>_<section>.txt (same file the generator renders)."""
    path = resolve_prompt_path(lang, f"level{level}_{section}.txt")
    text = path.read_text(encoding="utf-8")
    has_example = "[CRITICAL TEMPLATE CONTRACT]" in text
    item_keys, detail_keys, choice_keys, issue = (_example_keys if has_example else _field_list_keys)(text)

    fixed_level = _rule(text, r'"level" MUST be set strictly (?:to|as a raw integer:) (\d+)', r"^- level: (\d+)")
    category = _rule(text, r'"category_id" MUST be set strictly to (\d+)', r"^- category_id: (\d+)")
    subtotal = _rule(text, r'"subTotal" MUST be set strictly to (\d+)')
    subtotal_min = _rule(text, r'"subTotal" MUST [^\n]*?\(minimum (\d+)\)')
    difficulty = _rule(text, rf'"difficulty" must be [^\n]*?range of {_NUM} to {_NUM}',
                       rf"^- difficulty: [^\n]*?介[于於] {_NUM} - {_NUM}")
    discrimination = _rule(text, rf'"discrimination" must be [^\n]*?range of {_NUM} to {_NUM}')
    prefix = next((p for p in ("BROWSER_TTS:", "BROWSER TTS:") if p in text), None)
    # ja L1/L2 listening: the rules say "BROWSER_TTS:<script>" but the example writes "<script>.mp3".
    # The generators read both forms, so both are accepted; the mismatch is reported.
    mp3_example = section == "listening" and re.search(r'"audioUrl": "[^"]+\.mp3"', text) is not None
    if mp3_example:
        issue = "; ".join(filter(None, [issue, "rules say BROWSER_TTS:<script>, example says <script>.mp3"]))

    return {
        "file": str(path.relative_to(PROMPTS_DIR.parent)),
        "lang": lang, "level": level, "section": section,
        # en/ja/ko: "a valid raw JSON array containing exactly one item object". zh does not say.
        "top_level": "array_of_one" if has_example else "unspecified",
        "item_keys": item_keys, "detail_keys": detail_keys, "choice_keys": choice_keys,
        "fixed": {k: int(v) for k, v in (("level", fixed_level), ("category_id", category),
                                          ("subTotal", subtotal)) if v is not None},
        "ranges": {k: (float(v[0]), float(v[1])) for k, v in (("difficulty", difficulty),
                                                              ("discrimination", discrimination)) if v},
        "subtotal_min": int(subtotal_min) if subtotal_min else None,
        "choices_per_question": 4,
        "allow_empty_choices": "empty array" in text,  # en L1 dictation: choices []
        "audio_prefix": prefix if section == "listening" else None,
        "audio_mp3_form": mp3_example,
        "template_issue": issue,
    }


def _object(keys, overrides=None):
    props = {}
    for k in keys:
        t = KEY_TYPES.get(k, ["string", "null"])
        props[k] = {"type": t}
    for k, v in (overrides or {}).items():
        if k in props:
            props[k] = v
    return {"type": "object", "properties": props, "required": list(keys), "additionalProperties": False}


def json_schema(contract: dict, strict_counts: bool = False) -> dict:
    """
    JSON schema of ONE template item, plus the wrapper that structured output needs.
    Strict structured output only accepts an object at the top level, while en/ja/ko ask for an
    array, so the API is asked for {"items": [item]} and the caller unwraps it to [item].

    strict_counts=True (mode "schema-strict") also fixes the array lengths the template itself states,
    so the decoder cannot return an empty "choices" list or the wrong number of items:
      choices          exactly choices_per_question (4), unless the template allows an empty list (en L1 dictation)
      questionDetails  exactly the template's fixed subTotal; else at least its stated minimum; else at least 1
      items            exactly one when the template asks for "exactly one item object"; else at least 1
    Nothing here is invented: each count is a rule of the template (see load_contract).
    """
    choices_schema = {"type": "array", "items": _object(contract["choice_keys"],
                                                       {"isAnswer": {"type": "integer", "enum": [0, 1]}})}
    if strict_counts and not contract["allow_empty_choices"]:
        n = contract["choices_per_question"]
        choices_schema.update(minItems=n, maxItems=n)
    detail = _object(contract["detail_keys"], {"choices": choices_schema})
    details_schema = {"type": "array", "items": detail}
    if strict_counts:
        fixed = contract["fixed"].get("subTotal")
        if fixed:
            details_schema.update(minItems=fixed, maxItems=fixed)
        else:
            details_schema.update(minItems=contract.get("subtotal_min") or 1)
    item_over = {"questionDetails": details_schema}
    for key, value in contract["fixed"].items():
        item_over[key] = {"type": "integer", "enum": [value]}
    item_over["audioUrl"] = {"type": "string"} if contract["section"] == "listening" else {"type": "null"}
    item = _object(contract["item_keys"], item_over)
    items_schema = {"type": "array", "items": item}
    if strict_counts:
        if contract["top_level"] == "array_of_one":
            items_schema.update(minItems=1, maxItems=1)
        else:
            items_schema.update(minItems=1)
    return {"type": "object", "properties": {"items": items_schema},
            "required": ["items"], "additionalProperties": False}
