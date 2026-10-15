"""
ValidatedGeneratorAgent: the generator (GeneratorAgent) with the validator placed in front of the bank.

Run it with:  python main.py --validate ...

Flow of one generated item (matches the project flow diagram):

    generate (level generator, v1)
      -> validator   : code gate (word-list level check, validator.vocab)
                       + second source (en only) + LLM reviewer (validator.evaluator)
      -> review gate : needs_review items are held in review_queue.json for the operator
      -> duplicate   : fingerprint check against the bank (existing GeneratorAgent logic)
      -> schema      : AssessmentItem (pydantic) is already enforced when the item is generated
      -> audio       : TTS, listening items only, AFTER the gate so held items cost no synthesis
      -> bank        : {lang}_items.json

Not built yet (dashed in the diagram): word-list grounding of the generator, the operator
approval step, a separate duplicate-checker agent. GeneratorAgent itself is NOT modified.

Scope note: the validator was tested on word-level items. For L3/L4 (paragraphs,
conversations) the code gate mostly abstains ("unknown"), so the LLM reviewer carries the
judgement there. Say so when reporting results.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.generator_agent import GeneratorAgent
from agents.level_generators import get_level_generator
from core.tts_engine import TTSEngine
from validator import vocab
from validator.evaluator import evaluate_item
from utils.audio_helper import build_audio_output_path, sanitize_filename, ensure_mp3_extension

logger = logging.getLogger(__name__)

# v1 language codes -> the code the word lists and reviewer prompts use
VOCAB_LANG = {"en": "en", "ja": "ja", "ko": "ko", "zhs": "zhs", "zht": "zht"}  # zhs/zht load zhs.csv / zht.csv
LANG_NAME = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese", "zht": "Chinese"}
# Languages with a stored reviewer prompt in validator/prompts/<lang>/; others use the generic one.
STORED_PROMPT = {"en", "ja", "ko"}
GENERIC_PROMPT = Path(__file__).resolve().parent.parent / "validator" / "prompts" / "evaluate_generic.txt"

# Only a level-1 reviewer prompt exists, so levels 2-4 reuse it with the level named here.
LEVEL_LABELS = {
    "ja": {1: None, 2: "Level 2 (CEFR Band A / A1 & A2)", 3: "Level 3 (CEFR Band B / JLPT N3-N2)",
           4: "Level 4 (CEFR Band C / JLPT N1+)"},
    "en": {1: None, 2: "Level 2 (CEFR Band A equivalent)", 3: "Level 3 (CEFR Band B / Intermediate equivalent)",
           4: "Level 4 (CEFR Band C / Advanced equivalent)"},
    "ko": {1: None, 2: "Level 2 (CEFR Band A / TOPIK I Level 2 equivalent)",
           3: "Level 3 (CEFR Band B / TOPIK II Level 3-4 equivalent)",
           4: "Level 4 (CEFR Band C / TOPIK II Level 5-6 equivalent)"},
    "zh": {1: None, 2: "Level 2 (CEFR Band A / HSK 2.0 levels 3-4 and TOCFL Band A)",
           3: "Level 3 (CEFR Band B / HSK 2.0 levels 5-6 and TOCFL Band B)",
           4: "Level 4 (CEFR Band C / HSK 3.0 levels 7-9 and TOCFL Band C)"},
}


MAX_CONSECUTIVE_FAILURES = 3


class ValidatedGeneratorAgent(GeneratorAgent):
    def __init__(self, *args, reviewer_llm=None, use_vocab: bool = True, review_gate: bool = True,
                 generator_factory=None, tts_engine=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reviewer_llm = reviewer_llm
        self.use_vocab = use_vocab
        self.review_gate = review_gate
        self.generator_factory = generator_factory or get_level_generator
        self.tts_engine = tts_engine
        self.stats = {"generated": 0, "rejected_by_reviewer": 0, "reviewer_errors": 0,
                      "held_for_review": 0, "duplicates": 0, "banked": 0,
                      "vocab_flags": {}, "review_reasons": {}}
        self.review_log: List[Dict[str, Any]] = []
        self.queue_file = self.output_dir / "review_queue.json"
        vlang = VOCAB_LANG.get(self.lang)
        if self.use_vocab and vlang and not vocab.available(vlang):
            logger.warning(
                "No word list found for '%s' (data/vocab). The validator will run WITHOUT the code gate: "
                "the reviewer gets no vocabulary facts and every item is flagged 'unavailable'. "
                "Build the lists with tools/fetch_vocab.py (and tools/build_zh_tocfl.py for Chinese), "
                "or pass --no-vocab to silence this.", self.lang)

    # ---- validator ----
    def _validate(self, item) -> Dict[str, Any]:
        vlang = VOCAB_LANG.get(self.lang, self.lang)
        label = LEVEL_LABELS.get(vlang[:2], {}).get(self.level)
        prompt_text = None
        if self.lang not in STORED_PROMPT:
            prompt_text = GENERIC_PROMPT.read_text(encoding="utf-8").replace(
                "{language}", LANG_NAME.get(self.lang, self.lang))
        return evaluate_item(self.reviewer_llm, item, vlang, self.level, use_vocab=self.use_vocab,
                             level_label=label, prompt_level=1, prompt_text=prompt_text)

    def _load_queue(self) -> List[Dict[str, Any]]:
        if self.queue_file.exists():
            try:
                return json.loads(self.queue_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning(f"Could not read {self.queue_file} ({exc}); starting an empty queue")
        return []

    async def run_generation_pipeline(self, level: int, topic: str, target_count: int = 10,
                                      max_rounds: int = 10) -> List[Dict[str, Any]]:
        existing_items = self.load_existing_items()
        fingerprints = {self.get_item_fingerprint(it) for it in existing_items}
        generator = self.generator_factory(level)
        tts = self.tts_engine if self.tts_engine is not None else (TTSEngine() if self.generate_audio else None)
        queue = self._load_queue()
        banked: List[Dict[str, Any]] = []
        # Rejections consume rounds (one item per round), so allow more rounds than v1's 10.
        max_rounds = max(max_rounds, target_count * 4)
        round_num = 1
        consecutive_failures = 0   # generator errors in a row; a dead endpoint must not run to the round cap

        while len(banked) < target_count and round_num <= max_rounds:
            all_current = existing_items + banked
            listening = sum(1 for it in all_current if isinstance(it, dict)
                            and (it.get("audioUrl") or it.get("section") == "listening"))
            reading = len(all_current) - listening
            if self.section in ("listening", "reading"):
                target_section = self.section
            else:
                target_section = "listening" if listening <= reading else "reading"
            print(f"\n=== Round {round_num}/{max_rounds}: banked {len(banked)}/{target_count}, "
                  f"section {target_section} ===")

            try:
                batch = generator.generate(lang=self.lang, topic=topic, count=1, mode=target_section,
                                           extra_vars={"avoid_list": self.get_existing_avoidance_list(all_current)},
                                           output_dir=self.output_dir)
            except Exception as exc:
                logger.error(f"Error during generation in round {round_num}: {exc}")
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    logger.error(f"{consecutive_failures} generation failures in a row: stopping. Check that the "
                                 f"LLM endpoint is reachable (Kaggle session running, OLLAMA_BASE_URL in .env current). "
                                 f"Items banked so far are kept.")
                    break
                round_num += 1
                continue
            consecutive_failures = 0

            for item in batch.items:
                self.stats["generated"] += 1
                review = self._validate(item)
                flag = review.get("vocab_flag")
                if flag:
                    self.stats["vocab_flags"][flag] = self.stats["vocab_flags"].get(flag, 0) + 1
                for why in review.get("review_reasons", []):
                    self.stats["review_reasons"][why] = self.stats["review_reasons"].get(why, 0) + 1
                entry = {"id": item.id, "text": item.text, "section": item.section,
                         "verdict": review["verdict"], "reason": review["reason"], "vocab_flag": flag,
                         "needs_review": review.get("needs_review"),
                         "review_reasons": review.get("review_reasons")}

                # A rejection that rests on a list fact the second source contradicts is not trustworthy
                # (e.g. 'market': our list A2, Oxford A1). Hold it for the operator instead of discarding.
                if (review["verdict"] == "reject" and self.review_gate
                        and "sources_disagree" in (review.get("review_reasons") or [])):
                    self.stats["held_for_review"] += 1
                    self.stats["rejected_but_sources_disagree"] = self.stats.get("rejected_but_sources_disagree", 0) + 1
                    entry["outcome"] = "held_for_review"
                    self.review_log.append(entry)
                    queue.append({**entry, "reviewer_reason": review["reason"],
                                  "secondary": (review.get("vocab_facts") or {}).get("secondary"),
                                  "item": item.model_dump()})
                    print(f"Held for operator review: {item.text!r} (reviewer rejected, but the word lists disagree)")
                    continue
                if review["verdict"] == "reject":
                    self.stats["rejected_by_reviewer"] += 1
                    entry["outcome"] = "rejected"
                    self.review_log.append(entry)
                    print(f"Rejected by reviewer: {item.text!r}: {review['reason']}")
                    continue
                if review["verdict"] == "error":
                    self.stats["reviewer_errors"] += 1

                item_dict = item.model_dump()
                if self.review_gate and review.get("needs_review"):
                    self.stats["held_for_review"] += 1
                    entry["outcome"] = "held_for_review"
                    self.review_log.append(entry)
                    queue.append({**entry, "reviewer_reason": review["reason"],
                                  "secondary": (review.get("vocab_facts") or {}).get("secondary"),
                                  "item": item_dict})
                    print(f"Held for operator review: {item.text!r} ({review.get('review_reasons')})")
                    continue

                fp = self.get_item_fingerprint(item_dict)
                if fp in fingerprints:
                    self.stats["duplicates"] += 1
                    entry["outcome"] = "duplicate"
                    self.review_log.append(entry)
                    print(f"Duplicate skipped: {item.text!r}")
                    continue
                fingerprints.add(fp)

                # audio only for items that passed everything, so held or rejected items cost nothing
                item_dict["audioUrl"] = None
                if tts is not None and item.section == "listening":
                    audio_path = build_audio_output_path(base_dir=self.output_dir, lang=self.lang,
                                                         item_id=sanitize_filename(item.text[:30]))
                    try:
                        generated = await tts.generate_audio(text=item.text, output_path=audio_path, lang=self.lang)
                        if generated and Path(generated).exists():
                            item_dict["audioUrl"] = ensure_mp3_extension(f"audio/{self.lang.lower()}/{audio_path.name}")
                        else:
                            logger.warning(f"Audio generation returned no file for {item.id}")
                    except Exception as exc:
                        logger.warning(f"Audio generation failed for {item.id}: {exc}")

                # A listening item without its audio is unusable. Hold it for the operator instead of
                # banking it silently (v1 banked it with audioUrl=None).
                if (self.review_gate and tts is not None and item.section == "listening"
                        and not item_dict.get("audioUrl")):
                    self.stats["held_for_review"] += 1
                    self.stats["audio_failed"] = self.stats.get("audio_failed", 0) + 1
                    entry["outcome"] = "held_for_review"
                    entry["review_reasons"] = list(entry.get("review_reasons") or []) + ["audio_failed"]
                    self.review_log.append(entry)
                    queue.append({**entry, "reviewer_reason": review["reason"], "secondary": None, "item": item_dict})
                    fingerprints.discard(fp)
                    print(f"Held for operator review: {item.text!r} (audio_failed)")
                    continue

                entry["outcome"] = "banked"
                self.review_log.append(entry)
                banked.append(item_dict)
                self.stats["banked"] += 1
                print(f"Banked: {item.text!r}")
            round_num += 1
            self._persist(existing_items, banked, queue)   # a Ctrl+C or crash must not lose finished work

        self._persist(existing_items, banked, queue)
        self._print_summary(target_count, len(banked), round_num - 1, max_rounds)
        return banked

    def _persist(self, existing_items, banked, queue):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_items(existing_items + banked)
        self.queue_file.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
        (self.output_dir / "validation_log.json").write_text(
            json.dumps({"stats": self.stats, "reviews": self.review_log}, ensure_ascii=False, indent=2),
            encoding="utf-8")

    def _print_summary(self, target, got, rounds, max_rounds):
        s = self.stats
        n = s["generated"] or 1
        print("\n" + "=" * 58)
        print(f"Banked                     : {got} / {target} requested ({rounds} rounds, cap {max_rounds})")
        print(f"Generated (all rounds)     : {s['generated']}")
        print(f"Rejected by reviewer       : {s['rejected_by_reviewer']}")
        print(f"Held for operator review   : {s['held_for_review']} / {s['generated']} "
              f"({100 * s['held_for_review'] / n:.0f}% of generated; see review_queue.json)")
        print(f"Reviewer errors            : {s['reviewer_errors']} (held for operator when the gate is on)")
        if s.get("rejected_but_sources_disagree"):
            print(f"Rejected but lists disagree: {s['rejected_but_sources_disagree']}  (held for operator, not discarded)")
        if s.get("audio_failed"):
            print(f"Audio failed (held)        : {s['audio_failed']}  (Edge-TTS problem; see the log above)")
        print(f"Duplicates skipped         : {s['duplicates']}")
        print(f"Vocabulary lookup flags    : {s['vocab_flags']}")
        print(f"Review reasons (all items) : {s['review_reasons']}  (word_not_in_list is noted, not gated)")
        print("=" * 58)
