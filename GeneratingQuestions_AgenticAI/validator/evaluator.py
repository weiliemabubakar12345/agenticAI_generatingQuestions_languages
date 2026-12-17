# damida - 2026-11-19 - edit (validator v2): prompt "item2" (validator/prompts/evaluate_item_v2.txt): the full template of the claimed level, the four levels compared, and the
#                        reviewer's own level (my_level); an accept whose level differs from the claim is held (reviewer_level_mismatch), not rejected
# damida - 2026-11-16 - edit: item prompt (validator/prompts/evaluate_item.txt) placeholders, own answer vs key
"""
Validator, LLM reviewer: judges an item before it enters the bank.

Scope is deliberately narrow. Structure is already guaranteed by the item schema, so the
reviewer is asked only for judgements that need knowledge of the language and of learners at
the target level: is the stimulus natural, does it fit the level, are the distractors
plausible, and is exactly one option defensible as the answer. For single words the word-list
code gate (vocab.py) supplies level facts, and the reviewer is told to respect them.

KNOWN LIMITATION, recorded on purpose: by default the reviewer runs on the same model that
wrote the item. Nikolovski et al. (2025) measured self-assessment bias of 1.3-1.5 points in
that setup. Every verdict is therefore logged with its reason, so agreement against human
review can be measured on a sample rather than assumed.
"""

import json
import logging

from pathlib import Path

from validator import vocab

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "loc" / "prompts"
ITEM_PROMPT = PROMPTS_DIR / "evaluate_item.txt"
SPEC_LINES, SPEC_CHARS = 14, 1400          # same excerpt of the template as tools/judge_items.py
FULL_SPEC_CHARS = 6000                     # prompt "item2": the whole template of the claimed level
SCRIPT_NOTE = {"zht": "Traditional Chinese characters only", "zhs": "Simplified Chinese characters only",
               "ja": "standard Japanese script", "ko": "Hangul", "en": "standard English spelling",
               "es": "standard Spanish spelling (written accents, ñ, opening ¿ and ¡)"}
LANGUAGE = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese (Simplified)",
            "zht": "Chinese (Traditional)", "es": "Spanish"}


def level_spec(lang: str, level: int, section: str, full: bool = False) -> str:
    """Opening lines of the item-writing template of this level and section (the level description); full=True: the whole template (v2 prompt)."""
    f = TEMPLATES_DIR / lang / f"level{level}_{section}.txt"
    if not f.exists():
        return "(no template description available)"
    lines = [l.rstrip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    if full:
        return "\n".join(lines)[:FULL_SPEC_CHARS]
    return "\n".join(lines[:SPEC_LINES])[:SPEC_CHARS]


def all_level_specs(lang: str, section: str) -> str:
    return "\n\n".join(f"LEVEL {lv}:\n{level_spec(lang, lv, section)}" for lv in (1, 2, 3, 4))


def load_prompt(lang: str, level: int, name: str) -> str:
    path = PROMPTS_DIR / lang / f"level{level}_{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8")

VALID_VERDICTS = {"accept", "reject"}


# Reasons that send an item to the operator. "word_not_in_list" is only recorded (code simply
# has no opinion), because gating on it would queue most phrases and sentences.
REVIEW_GATE_REASONS = {"reviewer_error", "reviewer_ignored_code_fact", "sources_disagree", "reviewer_level_mismatch"}


def review_flags(verdict: str, vocab_flag: str, facts: dict, lang: str, extra_reasons=()) -> dict:
    """Confidence from agreement, not from a number the model reports about itself."""
    reasons = list(extra_reasons)
    if verdict == "error":
        reasons.append("reviewer_error")            # used to be accepted silently
    if verdict == "accept" and vocab_flag in ("above_level", "below_level"):
        reasons.append("reviewer_ignored_code_fact")
    if vocab_flag == "unknown":
        reasons.append("word_not_in_list")
    if facts.get("available") and facts.get("status") in ("in_level", "above_level", "below_level"):
        sec = vocab.secondary_check(facts.get("text", ""), lang, facts.get("floor"), facts.get("target"))
        if sec is not None and sec["in_band"] != (facts["status"] == "in_level"):
            reasons.append("sources_disagree")
            facts["secondary"] = sec
    return {"review_reasons": reasons,
            "needs_review": bool(REVIEW_GATE_REASONS & set(reasons))}


def evaluate_item(llm_client, item, lang: str, level: int, use_vocab: bool = True,
                  target: str = None, level_label: str = None, prompt_level: int = None,
                  floor: str = None, prompt_text: str = None) -> dict:
    """
    Ask the reviewer to judge one assembled item.

    Returns {"verdict", "reason", "feedback", "needs_review", "review_reasons", ...}. On any parsing failure the item is
    ACCEPTED with verdict "error": a broken reviewer must not silently empty the bank,
    and the failure is visible in the log rather than hidden as a rejection.
    """
    distractors = [o.content for o in item.options if o.key != item.correct_answer]
    answer = next((o.content for o in item.options if o.key == item.correct_answer), "")

    # Vocabulary facts come from software, not from the reviewer. They are handed to the
    # reviewer as context AND logged on their own, so the lookup can be evaluated separately
    # from the model's verdict (merged-vs-separated comparison needs both).
    facts = vocab.item_facts(item, lang, level, target, floor) if use_vocab else {"available": False}
    vocab_text = vocab.render_for_prompt(facts)
    vocab_flag = vocab.flag(facts) if facts.get("available") else "off"

    # Only level 1 prompts exist. For a test at another level, the Level-1 prompt is reused
    # (prompt_level=1) and level_label rewrites its "Novice" wording to the level under test,
    # so the reviewer is asked about the right level instead of being told "beginner".
    # prompt_text (tests only) replaces the stored prompt, e.g. one wording shared by several languages
    base = prompt_text if prompt_text else load_prompt(lang, prompt_level or level, "evaluate")
    if level_label:
        who = f"a learner at {level_label}"
        base = (base.replace("ACTFL Novice / Level 1", level_label)
                    .replace("an absolute beginner (ACTFL Novice)", who)
                    .replace("beginner learners", f"learners at {level_label}")
                    .replace("a beginner", who)
                    .replace("ACTFL Novice", level_label))
    options_text = "\n".join(f"{o.key}. {o.content}" for o in item.options)
    v2_prompt = "{level_spec_full}" in base
    if v2_prompt:                        # prompt item2: the whole template of the claimed level and the four levels compared
        base = (base.replace("{level_spec_full}", level_spec(lang, level, item.section, full=True))
                    .replace("{all_level_specs}", all_level_specs(lang, item.section)))
    if "{level_spec}" in base or v2_prompt:          # the key-blind item prompt
        base = base.replace("{level_spec}", level_spec(lang, level, item.section))
        # the reading check names the key's reading ("The stated reading X matches"): keep it out of a key-blind
        # prompt; the code gate still uses it (vocab_flag, review gate)
        if facts.get("reading_check"):
            vocab_text = vocab.render_for_prompt({k: v for k, v in facts.items() if k != "reading_check"})
    prompt = (base
              .replace("{language}", LANGUAGE.get(lang, lang))
              .replace("{level_label}", level_label or f"Level {level}")
              .replace("{stimulus_kind}", "transcript of the audio" if item.section == "listening"
                       else "text the learner reads")
              .replace("{script_note}", SCRIPT_NOTE.get(lang, "the standard script"))
              .replace("{options}", options_text)
              .replace("{answer_key}", item.correct_answer)
              .replace("{vocabulary_facts}", vocab_text)
              .replace("{section}", item.section)
              .replace("{stimulus}", item.text)
              .replace("{question}", item.question)
              .replace("{answer}", answer)
              .replace("{distractors}", json.dumps(distractors, ensure_ascii=False)))

    try:
        raw = llm_client.generate_json(prompt=prompt, system_prompt=(
            "You are a senior language assessment reviewer. "
            "You always answer with raw JSON only."
        ))
    except Exception as exc:
        logger.warning(f"  [Stage 3] reviewer call failed ({exc}); flagged for operator review")
        return {"verdict": "error", "reason": f"reviewer call failed: {exc}", "feedback": "",
                "vocab_flag": vocab_flag, "vocab_facts": facts,
                **review_flags("error", vocab_flag, facts, lang)}

    if not isinstance(raw, dict):
        logger.warning("  [Stage 3] reviewer returned a non-object; flagged for operator review")
        return {"verdict": "error", "reason": "reviewer returned a non-object", "feedback": "",
                "vocab_flag": vocab_flag, "vocab_facts": facts,
                **review_flags("error", vocab_flag, facts, lang)}

    verdict = str(raw.get("verdict", "")).strip().lower()
    if verdict not in VALID_VERDICTS:
        logger.warning(f"  [Stage 3] unrecognised verdict {verdict!r}; flagged for operator review")
        return {"verdict": "error", "reason": f"unrecognised verdict {verdict!r}", "feedback": "",
                "vocab_flag": vocab_flag, "vocab_facts": facts,
                **review_flags("error", vocab_flag, facts, lang)}

    # The item prompt does not show the key; the reviewer solves the item itself. An accept whose own answer is not
    # the key (or is "none" / "several") means the key is wrong or not unique: count it as a reject.
    reason = str(raw.get("reason", "")).strip()
    my_answer = str(raw.get("my_answer", "")).strip().upper() if "my_answer" in raw else None
    if verdict == "accept" and my_answer is not None and my_answer != str(item.correct_answer).strip().upper():
        verdict = "reject"
        reason = f"reviewer's own answer {my_answer!r} differs from the key {item.correct_answer!r}. " + reason
    my_level = None
    if v2_prompt:
        try:
            my_level = int(str(raw.get("my_level", "")).strip()[:1])
        except ValueError:
            my_level = None
    extra = ["reviewer_level_mismatch"] if (v2_prompt and verdict == "accept" and my_level in (1, 2, 3, 4) and my_level != level) else []
    return {
        "verdict": verdict,
        "my_answer": my_answer,
        "my_level": my_level,
        "reason": reason,
        "feedback": str(raw.get("feedback", "")).strip(),
        "vocab_flag": vocab_flag,
        "vocab_facts": facts,
        **review_flags(verdict, vocab_flag, facts, lang, extra),
    }


LEVEL_BLIND_PROMPT = PROMPTS_DIR / "level_blind.txt"


def predict_level_blind(llm_client, item, lang: str):
    """Validator v3: the reviewer model names the level (1-4) of an item WITHOUT being told the claimed level (prompt "item2" named it at the top and
    the model repeated it for 1321 of 1322 items). Returns an int 1-4 or None when the reply is unusable."""
    base = LEVEL_BLIND_PROMPT.read_text(encoding="utf-8")
    options_text = "\n".join(f"{o.key}. {o.content}" for o in item.options)
    prompt = (base.replace("{language}", LANGUAGE.get(lang, lang))
                  .replace("{all_level_specs}", all_level_specs(lang, item.section))
                  .replace("{section}", item.section)
                  .replace("{stimulus_kind}", "transcript of the audio" if item.section == "listening" else "text the learner reads")
                  .replace("{stimulus}", item.text).replace("{question}", item.question).replace("{options}", options_text))
    try:
        raw = llm_client.generate_json(prompt=prompt, system_prompt="You are a senior language assessment reviewer. You always answer with raw JSON only.")
    except Exception as exc:
        logger.warning(f"  [level] blind level call failed ({exc})")
        return None
    try:
        lv = int(str(raw.get("level", "")).strip()[:1])
    except (ValueError, AttributeError):
        return None
    return lv if lv in (1, 2, 3, 4) else None
