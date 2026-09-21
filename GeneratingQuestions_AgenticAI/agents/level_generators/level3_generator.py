# agents/level_generators/level3_generator.py
import logging
from typing import Any, Dict, Optional
from pathlib import Path
import json
from datetime import datetime

from core.llm_client import LLMClient
from loc.prompt_loader import render_prompt
from schemas.items_schemas import ItemBatch, AssessmentItem, OptionChoice

logger = logging.getLogger(__name__)


class Level3Generator:
    """Specialist Generator for Level 3 Items (Short Passages, Paragraphs, Narrative Contexts)."""

    def __init__(self, llm_client: LLMClient = None):
        self.llm_client = llm_client or LLMClient()
        self.level = 3

    def generate(
        self,
        lang: str,
        topic: str,
        count: int = 3,
        mode: str = "reading",
        extra_vars: Dict[str, Any] = None,
        output_dir: Optional[Path] = None,
    ) -> ItemBatch:
        logger.info(f"⚡ [Level 3] Generating {count} passage items for lang='{lang}', topic='{topic}', mode='{mode}'")

        variables = {
            "topic": topic,
            "count": count,
            "level": self.level,
            "lang": lang,
            **(extra_vars or {}),
        }

        formatted_prompt = render_prompt(
            lang=lang,
            level=self.level,
            variables=variables,
            filename=f"level{self.level}_{mode}.txt"
        )

        result = self.llm_client.generate_json(
            prompt=formatted_prompt,
            system_prompt="You are an expert language testing item writer specializing in CEFR Band B level short passages, medium dialogues, paragraphs, and narrative contexts.",
            return_raw=True,
        )

        if isinstance(result, tuple):
            raw_parsed, raw_text = result
        else:
            raw_parsed, raw_text = result, None

        raw = raw_parsed

        # Persist raw output when output_dir provided
        if output_dir and raw_text:
            try:
                ts = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
                filename_json = Path(output_dir) / f"llm_raw_{lang}_lvl{self.level}_{ts}.json"
                filename_txt = Path(output_dir) / f"llm_raw_{lang}_lvl{self.level}_{ts}.raw.txt"
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                with open(filename_txt, 'w', encoding='utf-8') as ftxt:
                    ftxt.write(raw_text)
                with open(filename_json, 'w', encoding='utf-8') as fj:
                    json.dump(raw_parsed, fj, ensure_ascii=False, indent=2)
                logger.info(f"💾 Saved raw LLM output to {filename_json} and {filename_txt}")
            except Exception as e:
                logger.warning(f"⚠️ Failed to persist raw LLM output: {e}")

        if isinstance(raw, list):
            items_list = raw
        elif isinstance(raw, dict) and isinstance(raw.get("items"), list):
            items_list = raw.get("items")
        elif isinstance(raw, dict):
            items_list = [raw]
        else:
            items_list = []

        import uuid

        converted_items = []
        for idx, it in enumerate(items_list):
            raw_audio = it.get("audioUrl") or ""
            is_listening = bool(raw_audio) or (mode == "listening")

            clean_spoken_text = ""
            if raw_audio:
                clean_spoken_text = str(raw_audio).replace("BROWSER_TTS:", "").strip()
                if clean_spoken_text.lower().endswith(".mp3"):
                    clean_spoken_text = clean_spoken_text[:-4].strip()

            if is_listening and clean_spoken_text:
                primary_text = clean_spoken_text
            else:
                primary_text = it.get("description") or ""

            question_details_list = it.get("questionDetails")
            if not isinstance(question_details_list, list) or not question_details_list:
                question_details_list = [{}]

            for q_idx, qd in enumerate(question_details_list):
                raw_choices = None
                if isinstance(qd, dict) and isinstance(qd.get("choices"), list):
                    raw_choices = qd.get("choices")
                elif isinstance(it.get("choices"), list):
                    raw_choices = it.get("choices")

                option_objs = []
                correct_key = None
                if raw_choices and isinstance(raw_choices, list):
                    for i, ch in enumerate(raw_choices):
                        key = chr(65 + i)
                        content = ch.get("description") if isinstance(ch, dict) else str(ch)
                        option_objs.append(OptionChoice(key=key, content=content))
                        try:
                            if isinstance(ch, dict) and int(ch.get("isAnswer", 0)) == 1:
                                correct_key = key
                        except Exception:
                            pass

                q_desc = qd.get("description") if isinstance(qd, dict) and qd.get("description") else ""
                question_text = q_desc or it.get("question") or primary_text

                item_id = it.get("id")
                if not item_id:
                    item_id = f"{lang}_l3_{uuid.uuid4().hex[:6]}"
                    if len(question_details_list) > 1:
                        item_id = f"{item_id}_q{q_idx+1}"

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

        logger.info(f"✅ [Level 3] Successfully generated {len(item_batch.items)} items.")
        return item_batch