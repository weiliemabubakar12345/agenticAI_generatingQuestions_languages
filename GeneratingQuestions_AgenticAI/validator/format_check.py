# damida - 2026-11-05 - new: checks raw LLM output against the template contract (parse / structure / contract)
# damida - 2026-11-05 - edit: structured-output reply must hold exactly one item (was not counted)
"""
Does the raw LLM output follow the template in loc/prompts? Three layers, each recorded
separately so format adherence can be compared across models:

  parse      the text is JSON (after removing a ```json fence, the one normalisation applied
             to every model alike; a fence is recorded as `fenced`, not counted as a failure)
  structure  top-level shape, keys and types are exactly those of the template
             (same JSON schema that structured output sends, see loc.template_contract)
  contract   values follow the template's rules: fixed level / category_id / subTotal,
             difficulty and discrimination ranges, subTotal == number of questionDetails,
             sequence 1..n, 4 distinct options with exactly one isAnswer = 1,
             guessing == correct / options, audioUrl null for reading and
             "<prefix><script>" for listening

The checker never repairs an item. It reports, and the caller decides (retry or keep).
"""

import json

from loc.template_contract import json_schema

_TYPES = {"string": str, "number": (int, float), "integer": int, "array": list, "object": dict,
          "null": type(None)}


def _type_ok(value, expected) -> bool:
    names = expected if isinstance(expected, list) else [expected]
    for name in names:
        if isinstance(value, bool) and name in ("number", "integer"):
            continue
        if isinstance(value, _TYPES[name]):
            return True
    return False


def _validate(value, schema, path, out):
    """Small JSON-schema validator for the subset json_schema() produces."""
    if "type" in schema and not _type_ok(value, schema["type"]):
        out.append(f"{path}: expected {schema['type']}, got {type(value).__name__}")
        return
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, dict) and "properties" in schema:
        props = schema["properties"]
        for key in schema.get("required", []):
            if key not in value:
                out.append(f"{path}: missing key '{key}'")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    out.append(f"{path}: extra key '{key}'")
        for key, sub in props.items():
            if key in value:
                _validate(value[key], sub, f"{path}.{key}", out)
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            _validate(v, schema["items"], f"{path}[{i}]", out)


def strip_fence(content: str):
    content = content.strip()
    if not content.startswith("```"):
        return content, False
    content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    if content.startswith("json"):
        content = content[4:].strip()
    return content, True


def _top_level(parsed, contract, wrapped, out):
    """Return the list of template items, recording a violation when the shape is not the template's."""
    if wrapped:  # structured output: {"items": [...]} by construction
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            if len(parsed["items"]) != 1 and contract["top_level"] == "array_of_one":
                out.append(f"top: {len(parsed['items'])} items, template asks for exactly one")
            return parsed["items"]
        out.append("top: structured output did not return {'items': [...]}")
        return [parsed] if isinstance(parsed, dict) else []
    if isinstance(parsed, list):
        if len(parsed) != 1:
            out.append(f"top: array with {len(parsed)} items, template asks for exactly one")
        return parsed
    if isinstance(parsed, dict):
        if contract["top_level"] == "array_of_one":
            out.append("top: object instead of the template's array")
        # Read the item anyway so the contract layer is still measured
        for key, val in parsed.items():
            if isinstance(val, list) and val and all(isinstance(v, dict) for v in val) and key != "questionDetails":
                out.append(f"top: items wrapped under key '{key}'")
                return val
        return [parsed]
    out.append(f"top: {type(parsed).__name__} is not a JSON object or array")
    return []


def _contract(item, contract, i, out):
    p = f"item[{i}]"
    for key, value in contract["fixed"].items():
        if item.get(key) != value:
            out.append(f"{p}.{key}: {item.get(key)!r}, template fixes {value}")
    for key, (lo, hi) in contract["ranges"].items():
        v = item.get(key)
        if not (_type_ok(v, "number") and lo <= v <= hi):
            out.append(f"{p}.{key}: {v!r} outside the template range {lo} to {hi}")

    details = item.get("questionDetails")
    if not isinstance(details, list) or not details:
        out.append(f"{p}.questionDetails: empty or missing")
        details = []
    if item.get("subTotal") != len(details):
        out.append(f"{p}.subTotal: {item.get('subTotal')!r} but {len(details)} questionDetails")
    if contract["subtotal_min"] and len(details) < contract["subtotal_min"]:
        out.append(f"{p}.questionDetails: {len(details)}, template asks for at least {contract['subtotal_min']}")

    guess = None
    for j, d in enumerate(details):
        q = f"{p}.questionDetails[{j}]"
        if not isinstance(d, dict):
            continue
        if d.get("sequence") != j + 1:
            out.append(f"{q}.sequence: {d.get('sequence')!r}, expected {j + 1}")
        choices = d.get("choices") if isinstance(d.get("choices"), list) else []
        n = contract["choices_per_question"]
        if len(choices) != n and not (contract["allow_empty_choices"] and not choices):
            out.append(f"{q}.choices: {len(choices)} options, template asks for {n}")
        if choices:
            answers = sum(1 for c in choices if isinstance(c, dict) and c.get("isAnswer") == 1)
            if answers != 1:
                out.append(f"{q}.choices: {answers} marked isAnswer=1, expected exactly 1")
            texts = [str(c.get("description") or "").strip() for c in choices if isinstance(c, dict)]
            if any(not t for t in texts):
                out.append(f"{q}.choices: empty option text")
            if len(set(texts)) != len(texts):
                out.append(f"{q}.choices: duplicate options")
        if guess is None:
            guess = (1 / len(choices)) if choices else 0.0
    g = item.get("guessing")
    if guess is not None and not (_type_ok(g, "number") and abs(g - guess) < 1e-6):
        out.append(f"{p}.guessing: {g!r}, expected {guess:g} (correct options / options)")

    audio = item.get("audioUrl")
    if contract["section"] == "reading":
        if audio is not None:
            out.append(f"{p}.audioUrl: reading item must have null")
    else:
        prefix = contract["audio_prefix"] or ""
        ok = isinstance(audio, str) and audio.startswith(prefix) and bool(audio[len(prefix):].strip())
        if contract["audio_mp3_form"] and isinstance(audio, str) and audio.lower().endswith(".mp3"):
            ok = ok or bool(audio[:-4].strip())
        if not ok:
            out.append(f"{p}.audioUrl: listening item must be \"{prefix}<script>\", got {str(audio)[:40]!r}")


def check_output(content: str, contract: dict, wrapped: bool = False) -> dict:
    """
    Check one raw LLM reply. `wrapped` is True when structured output asked for {"items": [...]}.
    Returns {"parse_ok", "fenced", "structure_ok", "contract_ok", "ok", "structure", "contract", "items"};
    "items" is the list of template items (unwrapped) or None when the reply is not JSON.
    """
    report = {"parse_ok": False, "fenced": False, "structure_ok": False, "contract_ok": False,
              "ok": False, "structure": [], "contract": [], "items": None}
    text, report["fenced"] = strip_fence(content or "")
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        report["structure"].append(f"parse: {exc}")
        return report
    report["parse_ok"] = True

    structure = report["structure"]
    items = _top_level(parsed, contract, wrapped, structure)
    item_schema = json_schema(contract)["properties"]["items"]["items"]
    for i, item in enumerate(items):
        _validate(item, item_schema, f"item[{i}]", structure)
    if not items:
        structure.append("top: no item")
    report["structure_ok"] = not structure

    for i, item in enumerate(items):
        if isinstance(item, dict):
            _contract(item, contract, i, report["contract"])
    report["contract_ok"] = bool(items) and not report["contract"]
    report["ok"] = report["structure_ok"] and report["contract_ok"]
    report["items"] = items
    return report
