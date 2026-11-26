# agents/generator_agent.py
# damida - 2026-11-05 - edit: llm_client and format_mode are passed on to the level generator
# damida - 2026-11-05 - edit: --retry-feedback passed through (optional, default off)
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from core.config import OUTPUT_DIR, DEFAULT_LANGUAGE
from core.tts_engine import TTSEngine
from agents.level_generators import get_level_generator
from schemas.items_schemas import ItemBatch, AssessmentItem
from utils.audio_helper import build_audio_output_path, sanitize_filename, ensure_mp3_extension

logger = logging.getLogger(__name__)


class GeneratorAgent:
    """
    Manager / Orchestrator Agent for Smart Polingo.
    Coordinates Level Generators, Dynamic Section Balancing, Deduplication,
    Batch Loop Management, and Audio Synthesis.
    """

    def __init__(
        self,
        lang: str = DEFAULT_LANGUAGE,
        level: int = 1,
        count: int = 10,
        topic: str = "daily_life",
        section: str = "auto",
        output_dir: Optional[Path] = None,
        generate_audio: bool = True,
        output_file: Optional[str] = None,
        llm_client=None,
        format_mode: str = "schema",
        retry_feedback: bool = False,
    ):
        self.lang = lang
        self.level = level
        self.count = count
        self.topic = topic
        self.section = section
        self.output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
        self.generate_audio = generate_audio
        self.output_file = Path(output_file) if output_file else self.output_dir / f"{lang}_items.json"
        self.llm_client = llm_client      # None: each level generator builds its own from .env
        self.retry_feedback = retry_feedback
        self.format_mode = format_mode    # schema | prompt | legacy (agents/level_generators/template_request.py)

    # --- 1. Deduplication Fingerprinting ---
    def get_item_fingerprint(self, item: Dict[str, Any]) -> str:
        """Computes a unique string fingerprint to detect duplicate items."""
        if not isinstance(item, dict):
            return "unknown"

        text = item.get("text", "").strip().lower()
        question = item.get("question", "").strip().lower()
        options = item.get("options", [])
        
        option_contents = sorted([
            opt.get("content", "").strip().lower()
            for opt in options
            if isinstance(opt, dict) and opt.get("content")
        ])
        
        options_str = ",".join(option_contents)
        return f"{text}|{question}|{options_str}"

    # --- 2. Avoidance List Extractor ---
    def get_existing_avoidance_list(self, existing_items: List[Dict[str, Any]]) -> List[str]:
        """Creates a human-readable list of generated items for prompt avoidance."""
        avoid_items = []
        for item in existing_items:
            if not isinstance(item, dict):
                continue

            text = item.get("text")
            if text:
                avoid_items.append(f"Text/Sentence: '{text.strip()}'")
            
            question = item.get("question")
            if question:
                avoid_items.append(f"Question: '{question.strip()}'")

        return avoid_items[:50]  # Cap at top 50 to avoid prompt context blowout

    # --- 3. Persistence Helpers ---
    def load_existing_items(self) -> List[Dict[str, Any]]:
        if self.output_file.exists():
            try:
                with open(self.output_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    items = data.get("items", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                    cleaned_items = []
                    # Normalize audio_path to audioUrl if present
                    for it in items:
                        if isinstance(it, dict):
                            url = it.get("audioUrl") or it.get("audio_path")
                            if url:
                                it["audioUrl"] = ensure_mp3_extension(url)
                            it.pop("audio_path", None)  # Remove audio_path to avoid confusion
                            cleaned_items.append(it)
                        else:
                            cleaned_items.append(it)
                    return cleaned_items
            except Exception as e:
                logger.warning(f"⚠️ Failed to read existing JSON bank at {self.output_file}: {e}")
        return []

    def save_items(self, items: List[Dict[str, Any]]):
        try:
            # Ensure audioUrl is present and audio_path is removed
            cleaned_items = []
            for it in items:
                if isinstance(it, dict):
                    clean_it = dict(it)
                    url = clean_it.get("audioUrl") or clean_it.get("audio_path")
                    if url:
                        clean_it["audioUrl"] = ensure_mp3_extension(url)
                    clean_it.pop("audio_path", None)
                    cleaned_items.append(clean_it)
                else:
                    cleaned_items.append(it)

            # Structure payload to match ItemBatch schema format
            output_payload = {
                "lang": self.lang,
                "level": self.level,
                "topic": self.topic,
                "count": len(cleaned_items),
                "items": cleaned_items
            }

            with open(self.output_file, "w", encoding="utf-8") as f:
                json.dump(output_payload, f, indent=2, ensure_ascii=False)
            logger.info(f"💾 Saved {len(cleaned_items)} items to {self.output_file}")
            
        except Exception as e:
            logger.error(f"❌ Failed to write items to {self.output_file}: {e}")

    # --- 4. Main Generation & Round Management Loop ---
    async def run_generation_pipeline(
        self,
        level: int,
        topic: str,
        target_count: int = 10,
        max_rounds: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Executes the batch retry loop until target_count items are generated.
        Applies dynamic section balancing (Listening vs Reading).
        """
        existing_items = self.load_existing_items()
        existing_fingerprints = {self.get_item_fingerprint(it) for it in existing_items}

        logger.info(f"📂 Loaded {len(existing_items)} existing items from {self.output_file.name}.")

        generator = get_level_generator(level, self.llm_client, self.format_mode, self.retry_feedback)
        total_generated: List[Dict[str, Any]] = []
        round_num = 1

        tts_engine = TTSEngine()

        while len(total_generated) < target_count and round_num <= max_rounds:
            remaining_needed = target_count - len(total_generated)
            print(f"\n🚀 === Batch Round {round_num} (Need {remaining_needed} more items) ===")

            # Dynamic Section Balancing Across Loaded + New Items
            all_current = existing_items + total_generated
            listening_count = sum(1 for it in all_current if isinstance(it, dict) and (it.get("audioUrl") or it.get("section") == "listening"))
            reading_count = sum(1 for it in all_current if isinstance(it, dict) and not (it.get("audioUrl") or it.get("section") == "listening"))

            # Determine the target section
            if self.section in ["listening", "reading"]:
                target_section = self.section
            else:
                target_section = "listening" if listening_count <= reading_count else "reading"

            print(
                f"--- Target: [{target_section.upper()} SECTION] "
                f"(Bank State: 🎧 {listening_count} Listening / 📖 {reading_count} Reading) ---"
            )

            avoid_list = self.get_existing_avoidance_list(existing_items + total_generated)
            
            try:
                # Request generation from Level Specialist Generator
                item_batch: ItemBatch = generator.generate(
                    lang=self.lang,
                    topic=topic,
                    count=1,  # Generate 1 item per loop pass to strictly control fingerprints
                    mode=target_section,
                    extra_vars={"avoid_list": avoid_list},
                    output_dir=self.output_dir,
                )
            except Exception as e:
                logger.error(f"❌ Error during generation in round {round_num}: {e}")
                round_num += 1
                continue
            
            # Process items and check fingerprints
            for item in item_batch.items:
                item_dict = item.model_dump()

                # Process TTS audio if enabled and section is listening
                if self.generate_audio and target_section == "listening":
                    text_to_speak = item_dict.get("text", "")
                    # Limit content-based filename prefix to avoid OS length limit
                    safe_content = sanitize_filename(text_to_speak[:30])
                    audio_path = build_audio_output_path(
                        base_dir=self.output_dir,
                        lang=self.lang,
                        item_id=safe_content
                    )
                    
                    # Synthesize audio using TTSEngine and capture returned path
                    generated = await tts_engine.generate_audio(
                        text=text_to_speak,
                        output_path=audio_path,
                        lang=self.lang
                    )
                    # If generation succeeded, generated is the path string; verify file exists
                    try:
                        if generated and Path(generated).exists():
                            # Store relative audio path ending with .mp3
                            raw_url = f"audio/{self.lang.lower()}/{audio_path.name}"
                            item_dict["audioUrl"] = ensure_mp3_extension(raw_url)
                        else:
                            logger.warning(f"⚠️ Audio generation returned no file for item {item_dict.get('id')}")
                            item_dict["audioUrl"] = None
                    except Exception as e:
                        logger.warning(f"⚠️ Error while verifying generated audio file: {e}")
                        item_dict["audioUrl"] = None
                else:
                    item_dict["audioUrl"] = None

                fingerprint = self.get_item_fingerprint(item_dict)
                if fingerprint in existing_fingerprints:
                    print(f"⚠️ Duplicate detected (fingerprint: {fingerprint}). Skipping item.")
                else:
                    existing_fingerprints.add(fingerprint)
                    total_generated.append(item_dict)
                    print(f"✅ Item accepted! Fingerprint: {fingerprint}")

            round_num += 1

        # Summary reporting and persistence
        combined_items = existing_items + total_generated
        self.save_items(combined_items)

        if len(total_generated) >= target_count:
            print("\n==========================================")
            print(f"🎉 Target reached! Successfully generated {len(total_generated)} new items:")
            print("==========================================")
        else:
            print(f"\n⚠️ Reached safety cap. Generated {len(total_generated)}/{target_count} requested items.")

        return total_generated

    async def generate_content(self) -> ItemBatch:
        """Entrypoint called by main.py"""
        new_items = await self.run_generation_pipeline(
            level=self.level,
            topic=self.topic,
            target_count=self.count,
        )
        return ItemBatch(
            lang=self.lang,
            level=self.level,
            section=self.section,
            topic=self.topic,
            count=len(new_items),
            items=[AssessmentItem(**it) for it in new_items]
        )