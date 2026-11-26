# damida - 2026-11-05 - new: one generator call that must return the loc/prompts template; logs format adherence
# damida - 2026-11-05 - edit: optional retry_feedback (names the broken rules on a retry)
# damida - 2026-11-06 - edit: format mode schema-strict (schema with the template's array lengths)
# damida - 2026-11-17 - edit: optional vocabulary hint appended to the prompt (vocab_hint.py, env GENQ_VOCAB_HINT)
"""
Ask the LLM for one template item and check it against the template (validator.format_check).

The prompt text is the same in every mode; only what the API is told differs:

  schema  structured output with the template's JSON schema (response_format json_schema,
          strict). The backend constrains decoding, so keys and types cannot drift. Default.
  schema-strict  as schema, plus the array lengths the template states (4 choices, fixed subTotal, one item)
  prompt  no response_format at all: the template in the prompt is the only instruction.
          Measures how well a model follows the template on its own.
  legacy  the original behaviour (response_format json_object, retry only when the reply is
          not JSON, the reply is used even when it breaks the template). For comparing with
          earlier runs.

In schema and prompt mode a reply that breaks the template is retried, up to MAX_LLM_RETRIES
attempts for every model alike, and the call fails after that. With retry_feedback=True a retry
prompt ends with the rules the previous reply broke (built from the checker's output, the same
wording for every model; the first attempt is never changed). Off by default: it helps the model,
so runs with and without it are reported separately. Every attempt is appended to
<output_dir>/format_log.jsonl (tools/score_format.py summarises it). Accepted items are also
appended, exactly as the model wrote them, to <output_dir>/<lang>_template_items.json.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Tuple

from core.config import MAX_LLM_RETRIES
from core.llm_client import JSON_ONLY_SUFFIX
from agents.level_generators.vocab_hint import hint as vocab_hint
from loc.template_contract import json_schema, load_contract
from validator.format_check import check_output, strip_fence

logger = logging.getLogger(__name__)

FORMAT_MODES = ("schema", "schema-strict", "prompt", "legacy")


class TemplateFormatError(RuntimeError):
    """The model did not return the template after every allowed attempt."""


def _response_format(format_mode: str, contract: dict):
    if format_mode in ("schema", "schema-strict"):
        schema = json_schema(contract, strict_counts=(format_mode == "schema-strict"))
        return {"type": "json_schema", "json_schema": {"name": "template_item", "strict": True, "schema": schema}}
    if format_mode == "legacy":
        return {"type": "json_object"}
    return None


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_items(path: Path, items: list) -> None:
    bank = []
    if path.exists():
        try:
            bank = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"Could not read {path} ({exc}); starting a new template file")
    path.write_text(json.dumps(bank + items, ensure_ascii=False, indent=2), encoding="utf-8")


FEEDBACK_MAX_RULES = 5


def _feedback(prompt: str, violations: list) -> str:
    rules = "\n".join(f"- {v}" for v in violations[:FEEDBACK_MAX_RULES])
    return (f"{prompt}\n\nYour previous reply broke the template:\n{rules}\n"
            f"Write the whole item again so that it follows the template exactly.")


def request_template_items(llm_client, prompt: str, system_prompt: str, lang: str, level: int, mode: str,
                           format_mode: str = "schema", output_dir: Optional[Path] = None,
                           retry_feedback: bool = False) -> Tuple[Any, str]:
    """
    Returns (parsed, raw_text). In schema and prompt mode `parsed` is the list of template items
    (structured output's {"items": [...]} wrapper removed); in legacy mode it is the reply as parsed.
    """
    if format_mode not in FORMAT_MODES:
        raise ValueError(f"format_mode must be one of {FORMAT_MODES}, got {format_mode!r}")
    contract = load_contract(lang, level, mode)
    response_format = _response_format(format_mode, contract)
    hint_text, hint_words = vocab_hint(lang, level)
    prompt = prompt + hint_text  # empty unless GENQ_VOCAB_HINT names this language
    base_prompt = prompt
    full_prompt = f"{prompt}\n\n{JSON_ONLY_SUFFIX}"
    last_violations: list = []
    log_path = Path(output_dir) / "format_log.jsonl" if output_dir else None

    for attempt in range(1, MAX_LLM_RETRIES + 1):
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "provider": llm_client.provider, "model": llm_client.model,
                  "temperature": llm_client.temperature, "format_mode": format_mode,
                  "lang": lang, "level": level, "section": mode, "template": contract["file"],
                  "retry_feedback": retry_feedback, "attempt": attempt, "max_attempts": MAX_LLM_RETRIES}
        if hint_words:
            record["vocab_hint_words"] = hint_words
        if retry_feedback and attempt > 1 and last_violations:
            full_prompt = f"{_feedback(base_prompt, last_violations)}\n\n{JSON_ONLY_SUFFIX}"
            record["feedback_rules"] = last_violations[:FEEDBACK_MAX_RULES]
        kwargs = {"response_format": response_format} if response_format else {}
        t0 = time.perf_counter()
        try:
            raw = llm_client.send_request(prompt=full_prompt, system_prompt=system_prompt, **kwargs)
            content = raw["choices"][0]["message"]["content"] or ""
            record["finish_reason"] = raw["choices"][0].get("finish_reason")
            record["usage"] = usage = raw.get("usage") or {}
            # Ollama: prompt + reply reached num_ctx, so the start of the prompt may have been dropped
            if usage.get("num_ctx") and usage.get("total_tokens", 0) >= usage["num_ctx"]:
                record["context_full"] = True
                logger.warning(f"[{format_mode}] context full ({usage['total_tokens']} >= num_ctx "
                               f"{usage['num_ctx']}); raise OLLAMA_NUM_CTX")
        except Exception as exc:  # request failed: counts as an attempt, like a bad reply
            record.update(seconds=round(time.perf_counter() - t0, 2), error=f"{type(exc).__name__}: {exc}",
                          parse_ok=False, structure_ok=False, contract_ok=False, ok=False)
            if log_path:
                _append_jsonl(log_path, record)
            logger.error(f"[{format_mode}] attempt {attempt}: request failed: {exc}")
            continue
        record["seconds"] = round(time.perf_counter() - t0, 2)

        report = check_output(content, contract, wrapped=format_mode.startswith("schema"))
        record.update({k: report[k] for k in ("parse_ok", "fenced", "structure_ok", "contract_ok", "ok")})
        record["violations"] = last_violations = report["structure"] + report["contract"]
        if log_path:
            _append_jsonl(log_path, record)

        if format_mode == "legacy":
            if report["parse_ok"]:
                if not report["ok"]:
                    logger.warning(f"[legacy] reply breaks the template (used anyway): {record['violations'][:3]}")
                return json.loads(strip_fence(content)[0]), content
            continue
        if report["ok"]:
            if output_dir:
                _append_items(Path(output_dir) / f"{lang}_template_items.json", report["items"])
            return report["items"], content
        logger.warning(f"[{format_mode}] attempt {attempt}/{MAX_LLM_RETRIES} breaks the template: "
                       f"{record['violations'][:3]}")

    raise TemplateFormatError(f"No reply followed the template {contract['file']} after "
                              f"{MAX_LLM_RETRIES} attempts ({format_mode} mode)")
