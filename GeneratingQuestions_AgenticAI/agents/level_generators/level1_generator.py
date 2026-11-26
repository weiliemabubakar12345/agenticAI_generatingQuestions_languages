# agents/level_generators/level1_generator.py
# damida - 2026-11-11 - fix: listening: strip "BROWSER TTS:" too, never use the audio script as the question (tts_marker.py)
# damida - 2026-11-06 - edit: the bank item keeps the IRT fields (irt_fields)
# damida - 2026-11-05 - edit: LLM call goes through template_request (template check + format mode)
# damida - 2026-11-05 - edit: --retry-feedback passed through (optional, default off)
import logging
from typing import Any, Dict, Optional
from pathlib import Path
import json
from datetime import datetime

from core.llm_client import LLMClient
from loc.prompt_loader import render_prompt
from agents.level_generators.template_request import request_template_items
from schemas.items_schemas import ItemBatch, AssessmentItem, OptionChoice
from agents.level_generators.irt_fields import irt_fields
from agents.level_generators.tts_marker import strip_tts_marker, listening_question

logger = logging.getLogger(__name__)


class Level1Generator:
    """Specialist Generator for Level 1 Items (Words, Vocabulary & Short Phrases)."""

    def __init__(self, llm_client: LLMClient = None, format_mode: str = "schema", retry_feedback: bool = False):
        self.llm_client = llm_client or LLMClient()
        self.level = 1
        self.format_mode = format_mode
        self.retry_feedback = retry_feedback

    def generate(
        self,
        lang: str,
        topic: str,
        count: int = 5,
        mode: str = "reading",
        extra_vars: Dict[str, Any] = None,
        output_dir: Optional[Path] = None,
    ) -> ItemBatch:
        """Generates a batch of Level 1 items using localized templates and structured LLM validation."""
        logger.info(f"⚡ [Level 1] Generating {count} word/phrase items for lang='{lang}', topic='{topic}', mode='{mode}'")

        variables = {
            "topic": topic,
            "count": count,
            "level": self.level,
            "lang": lang,
            **(extra_vars or {}),
        }

        # 1. Render prompt from loc/prompts/{lang}/level1_{mode}.txt (falls back to en)
        formatted_prompt = render_prompt(
            lang=lang,
            level=self.level,
            variables=variables,
            filename=f"level{self.level}_{mode}.txt"
        )

        # 2. Query LLM and parse raw JSON (templates return arrays/dicts shaped per the prompt)
        # Request raw JSON and the original raw content string so it can be persisted
        result = request_template_items(
            self.llm_client,
            prompt=formatted_prompt,
            system_prompt="You are an expert language testing item writer specializing in ACTFL Novice level vocabulary and short phrases.",
            lang=lang,
            level=self.level,
            mode=mode,
            format_mode=self.format_mode,
            output_dir=output_dir,
            retry_feedback=self.retry_feedback,
        )

        if isinstance(result, tuple):
            raw_parsed, raw_text = result
        else:
            raw_parsed, raw_text = result, None

        raw = raw_parsed

        # Persist the raw LLM output when an output_dir is provided
        if output_dir and raw_text:
            try:
                ts = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
                filename_json = Path(output_dir) / f"llm_raw_{lang}_lvl{self.level}_{ts}.json"
                filename_txt = Path(output_dir) / f"llm_raw_{lang}_lvl{self.level}_{ts}.raw.txt"
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                with open(filename_txt, 'w', encoding='utf-8') as ftxt:
                    ftxt.write(raw_text)
                # Also write pretty-printed parsed JSON
                with open(filename_json, 'w', encoding='utf-8') as fj:
                    json.dump(raw_parsed, fj, ensure_ascii=False, indent=2)
                logger.info(f"💾 Saved raw LLM output to {filename_json} and {filename_txt}")
            except Exception as e:
                logger.warning(f"⚠️ Failed to persist raw LLM output: {e}")

        # Normalize raw to a list of item dicts
        if isinstance(raw, list):
            items_list = raw
        elif isinstance(raw, dict) and isinstance(raw.get("items"), list):
            items_list = raw.get("items")
        elif isinstance(raw, dict):
            items_list = [raw]
        else:
            items_list = []

        import uuid

        # Convert prompt-specific item format into AssessmentItem model instances
        converted_items = []
        for idx, it in enumerate(items_list):
            qd = None
            if isinstance(it.get("questionDetails"), list) and it.get("questionDetails"):
                qd = it.get("questionDetails")[0]

            # Check audioUrl for listening stimulus
            raw_audio = it.get("audioUrl") or (qd.get("audioUrl") if qd else "") or ""
            is_listening = bool(raw_audio) or (mode == "listening")

            clean_spoken_text = ""
            if raw_audio:
                clean_spoken_text = strip_tts_marker(raw_audio)   # damida 2026-11-11: also "BROWSER TTS:" (zh)

            # Determine primary text (stimulus) and question text
            if is_listening and clean_spoken_text:
                primary_text = clean_spoken_text
            else:
                primary_text = it.get("description") or (qd.get("description") if qd else "")

            # Build options
            raw_choices = None
            if qd and isinstance(qd.get("choices"), list):
                raw_choices = qd.get("choices")
            elif isinstance(it.get("choices"), list):
                raw_choices = it.get("choices")

            option_objs = []
            correct_key = None
            if raw_choices and isinstance(raw_choices, list):
                for i, ch in enumerate(raw_choices):
                    key = chr(65 + i)  # 'A', 'B', ...
                    content = ch.get("description") if isinstance(ch, dict) else str(ch)
                    option_objs.append(OptionChoice(key=key, content=content))
                    try:
                        if isinstance(ch, dict) and int(ch.get("isAnswer", 0)) == 1:
                            correct_key = key
                    except Exception:
                        pass

            q_desc = qd.get("description") if qd and qd.get("description") else ""
            # damida 2026-11-11: a listening item never shows its audio script as the question (zh templates speak it)
            question_text = (listening_question(qd, it) if is_listening
                             else q_desc or it.get("question") or primary_text)

            item_id = it.get("id") or f"{lang}_l1_{uuid.uuid4().hex[:6]}"

            assessment = AssessmentItem(
                id=item_id,
                section="listening" if is_listening else "reading",
                text=primary_text,
                phonetic=None,
                translation=None,
                question=question_text,
                options=option_objs,
                correct_answer=correct_key or (option_objs[0].key if option_objs else "A"),
                explanation=it.get("explanation") or None,
                audioUrl=None,
                **irt_fields(it, len(option_objs)),
            )

            converted_items.append(assessment)

        item_batch = ItemBatch(
            lang=lang,
            level=self.level,
            section=mode,
            topic=topic,
            count=len(converted_items),
            items=converted_items,
        )

        logger.info(f"✅ [Level 1] Successfully generated {len(item_batch.items)} items.")
        return item_batch