# damida - 2026-11-24 - edit: normalize_speaker_labels() for listening items (with --language-rules)
# damida - 2026-11-24 - edit: solver_v2 option (main.py --solver-v2)
# damida - 2026-11-24 - edit: with --language-rules, fill_shared_blanks() runs on each generated batch before the rule checks
# damida - 2026-11-23 - edit: with --language-rules, option labels written into the option text are stripped before the rule checks;
#                       optional language judge (validator/language_judge.py, main.py --language-judge) holds items with a language fault
# damida - 2026-11-05 - edit: default generator factory uses the agent's llm_client and format_mode
# damida - 2026-11-16 - edit: reviewer prompt "item" (validator/prompts/evaluate_item.txt, key-blind) for every item;
#                       "legacy" keeps the old key-visible Level-1 prompt for all items (paper runs until 2026-11-16)
# damida - 2026-11-16 - edit: rule checks (validator/item_checks.py) before the reviewer, blind solver
#                       (validator/solver.py) after it; both found faults the human form showed
"""
ValidatedGeneratorAgent: the generator (GeneratorAgent) with the validator placed in front of the bank.

Run it with:  python main.py --validate ...

Flow of one generated item (matches the project flow diagram):

    generate (level generator, v1)
      -> rule checks : validator.item_checks (no LLM): broken items rejected, suspicious ones held
      -> validator   : code gate (word-list level check, validator.vocab)
                       + second source (en only) + LLM reviewer (validator.evaluator)
      -> review gate : needs_review items are held in review_queue.json for the operator
      -> solver      : validator.solver answers the item without the key; unless exactly one option is correct,
                       equal to the key, and no major problem is named, the item is held for the operator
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
from validator.evaluator import evaluate_item, predict_level_blind
from validator.item_checks import check_item, fill_shared_blanks, fix_script, normalize_speaker_labels, strip_option_labels, verdict as rule_verdict
from validator.solver import solve_item
from utils.audio_helper import build_audio_output_path, sanitize_filename, ensure_mp3_extension

logger = logging.getLogger(__name__)

# v1 language codes -> the code the word lists and reviewer prompts use
VOCAB_LANG = {"en": "en", "ja": "ja", "ko": "ko", "zhs": "zhs", "zht": "zht", "es": "es"}  # zhs/zht load zhs.csv / zht.csv; es loads es.csv (ELELex)
LANG_NAME = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese", "zht": "Chinese", "es": "Spanish"}
# Languages with a stored reviewer prompt in validator/prompts/<lang>/; others use the generic one.
STORED_PROMPT = {"en", "ja", "ko"}
GENERIC_PROMPT = Path(__file__).resolve().parent.parent / "validator" / "prompts" / "evaluate_generic.txt"
ITEM_PROMPT = Path(__file__).resolve().parent.parent / "validator" / "prompts" / "evaluate_item.txt"
ITEM_PROMPT_V2 = Path(__file__).resolve().parent.parent / "validator" / "prompts" / "evaluate_item_v2.txt"   # validator v2 (2026-11-19)
# Level names of the current mapping (README section 1, paper Table 1), used by the item prompt
ITEM_LEVEL_LABELS = {
    "en": {1: "Level 1 (below CEFR A1)", 2: "Level 2 (CEFR A1-A2)", 3: "Level 3 (CEFR B1-B2)", 4: "Level 4 (CEFR C1-C2)"},
    "ja": {1: "Level 1 (below JLPT N5)", 2: "Level 2 (JLPT N5-N4)", 3: "Level 3 (JLPT N3-N2)", 4: "Level 4 (JLPT N1)"},
    "ko": {1: "Level 1 (below TOPIK 1)", 2: "Level 2 (TOPIK 1-2)", 3: "Level 3 (TOPIK 3-4)", 4: "Level 4 (TOPIK 5-6)"},
    "zh": {1: "Level 1 (TOCFL Novice 1-2)", 2: "Level 2 (TOCFL Band A)", 3: "Level 3 (TOCFL Band B)",
           4: "Level 4 (TOCFL Band C)"},
    "es": {1: "Level 1 (below CEFR A1)", 2: "Level 2 (CEFR A1-A2)", 3: "Level 3 (CEFR B1-B2)", 4: "Level 4 (CEFR C1-C2)"},
}

# Only a level-1 reviewer prompt exists, so levels 2-4 reuse it with the level named here.
LEVEL_LABELS = {
    "ja": {1: None, 2: "Level 2 (CEFR Band A / A1 & A2)", 3: "Level 3 (CEFR Band B / JLPT N3-N2)",
           4: "Level 4 (CEFR Band C / JLPT N1+)"},
    "en": {1: None, 2: "Level 2 (CEFR Band A equivalent)", 3: "Level 3 (CEFR Band B / Intermediate equivalent)",
           4: "Level 4 (CEFR Band C / Advanced equivalent)"},
    "ko": {1: None, 2: "Level 2 (CEFR Band A / TOPIK I Level 2 equivalent)",
           3: "Level 3 (CEFR Band B / TOPIK II Level 3-4 equivalent)",
           4: "Level 4 (CEFR Band C / TOPIK II Level 5-6 equivalent)"},
    "es": {1: None, 2: "Level 2 (CEFR Band A / DELE A1-A2 equivalent)", 3: "Level 3 (CEFR Band B / DELE B1-B2 equivalent)",
           4: "Level 4 (CEFR Band C / DELE C1-C2 equivalent)"},
    "zh": {1: None, 2: "Level 2 (CEFR Band A / HSK 2.0 levels 3-4 and TOCFL Band A)",
           3: "Level 3 (CEFR Band B / HSK 2.0 levels 5-6 and TOCFL Band B)",
           4: "Level 4 (CEFR Band C / HSK 3.0 levels 7-9 and TOCFL Band C)"},
}


MAX_CONSECUTIVE_FAILURES = 3


class ValidatedGeneratorAgent(GeneratorAgent):
    def __init__(self, *args, reviewer_llm=None, use_vocab: bool = True, review_gate: bool = True,
                 generator_factory=None, tts_engine=None, item_checks: bool = True, solver_llm=None,
                 reviewer_prompt: str = "item", rules_v2: bool = False, rules_v3: bool = False, blind_level: bool = False, lang_rules: bool = False, language_judge=None, solver_v2: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.rules_v2 = rules_v2
        self.rules_v3 = rules_v3
        self.lang_rules = lang_rules
        self.solver_v2 = solver_v2
        self.language_judge = language_judge     # validator.language_judge.LanguageJudge or None (main.py --language-judge)
        self.blind_level = blind_level
        self.reviewer_llm = reviewer_llm
        self.item_checks = item_checks
        self.reviewer_prompt = reviewer_prompt
        self.solver_llm = solver_llm
        self.use_vocab = use_vocab
        self.review_gate = review_gate
        self.generator_factory = generator_factory or (
            lambda lvl: get_level_generator(lvl, self.llm_client, self.format_mode, self.retry_feedback))
        self.tts_engine = tts_engine
        self.stats = {"generated": 0, "rejected_by_rules": 0, "held_by_rules": 0, "held_by_solver": 0,
                      "rule_issues": {}, "rejected_by_reviewer": 0, "reviewer_errors": 0,
                      "held_for_review": 0, "duplicates": 0, "banked": 0,
                      "vocab_flags": {}, "review_reasons": {}}
        self.review_log: List[Dict[str, Any]] = []
        self.queue_file = self.output_dir / "review_queue.json"
        vlang = VOCAB_LANG.get(self.lang)
        if self.use_vocab and vlang and not vocab.available(vlang):
            logger.warning(
                "No word list found for '%s' (data/vocab). The validator will run WITHOUT the code gate: "
                "the reviewer gets no vocabulary facts and every item is flagged 'unavailable'. "
                "Build the lists with tools/fetch_vocab.py (and tools/build_zh_tocfl.py for Chinese; Spanish: tools/fetch_vocab.py es), "
                "or pass --no-vocab to silence this.", self.lang)

    # ---- validator ----
    def _validate(self, item) -> Dict[str, Any]:
        vlang = VOCAB_LANG.get(self.lang, self.lang)
        # The stored Level-1 prompts were written for single spoken words and show the key, so the model tends to
        # agree with it. Every item gets the key-blind item prompt: it checks completeness and question vs stimulus,
        # and the reviewer's own answer is compared with the key in code. reviewer_prompt="legacy": old behaviour.
        if getattr(self, "reviewer_prompt", "item") in ("item", "item2"):
            path = ITEM_PROMPT_V2 if self.reviewer_prompt == "item2" else ITEM_PROMPT
            return evaluate_item(self.reviewer_llm, item, vlang, self.level, use_vocab=self.use_vocab,
                                 level_label=ITEM_LEVEL_LABELS.get(vlang[:2], {}).get(self.level),
                                 prompt_text=path.read_text(encoding="utf-8"))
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
                                 f"LLM endpoint is reachable (Kaggle session running, OLLAMA_BASE_URL in .env current), "
                                 f"or, if the endpoint answers, whether the model follows the template "
                                 f"(format_log.jsonl). Items banked so far are kept.")
                    break
                round_num += 1
                continue
            consecutive_failures = 0

            # language rules: a passage shared by a question set keeps its blank only in the item that asks about it
            if self.lang_rules and self.item_checks:
                n_fill = fill_shared_blanks(batch.items)
                if n_fill:
                    self.stats["shared_blanks_filled"] = self.stats.get("shared_blanks_filled", 0) + n_fill

            for item in batch.items:
                self.stats["generated"] += 1

                # language rules: an option's own label written into its text ("A 商店") is removed first (a formatting repair, not a hold)
                if self.lang_rules and self.item_checks:
                    if item.section == "listening" and normalize_speaker_labels(item, self.lang):
                        self.stats["speaker_labels_normalized"] = self.stats.get("speaker_labels_normalized", 0) + 1
                    if self.lang in ("zhs", "zht") and fix_script(item, self.lang):   # damida 2026-11-26: mixed-script item rewritten into the requested script
                        self.stats["script_fixed"] = self.stats.get("script_fixed", 0) + 1
                    n_lab = strip_option_labels(item)
                    if n_lab:
                        self.stats["option_labels_stripped"] = self.stats.get("option_labels_stripped", 0) + 1

                # rule checks first: broken items cost no reviewer call
                issues = check_item(item, self.lang, level, item.section, v2=self.rules_v2, v3=self.rules_v3, lang_rules=self.lang_rules) if self.item_checks else []
                rv = rule_verdict(issues)
                for iss in issues:
                    self.stats["rule_issues"][iss.code] = self.stats["rule_issues"].get(iss.code, 0) + 1
                if rv == "reject" or (rv == "hold" and self.review_gate):
                    entry = {"id": item.id, "text": item.text, "section": item.section, "verdict": f"rules_{rv}",
                             "reason": "; ".join(i.detail for i in issues), "vocab_flag": None,
                             "needs_review": rv == "hold", "review_reasons": [f"rule:{i.code}" for i in issues],
                             "rule_issues": [i.as_dict() for i in issues]}
                    if rv == "reject":
                        self.stats["rejected_by_rules"] += 1
                        entry["outcome"] = "rejected"
                        self.review_log.append(entry)
                        print(f"Rejected by rule checks: {item.text[:60]!r}: {entry['reason']}")
                    else:
                        self.stats["held_by_rules"] += 1
                        self.stats["held_for_review"] += 1
                        entry["outcome"] = "held_for_review"
                        self.review_log.append(entry)
                        queue.append({**entry, "reviewer_reason": None, "secondary": None, "item": item.model_dump()})
                        print(f"Held for operator review (rule checks): {item.text[:60]!r}: {entry['reason']}")
                    continue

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

                # validator v3: the reviewer model names the level WITHOUT the claim; an L3/L4 item it places below the claimed level is held
                if self.blind_level and level >= 3 and self.review_gate:
                    bl = predict_level_blind(self.reviewer_llm, item, self.lang)
                    entry["blind_level"] = bl
                    if bl is not None and bl < level:
                        self.stats["held_for_review"] += 1
                        self.stats["held_by_blind_level"] = self.stats.get("held_by_blind_level", 0) + 1
                        entry["outcome"] = "held_for_review"
                        entry["review_reasons"] = list(entry.get("review_reasons") or []) + ["blind_level_below_claim"]
                        self.review_log.append(entry)
                        queue.append({**entry, "reviewer_reason": review["reason"], "secondary": None, "item": item_dict})
                        print(f"Held for operator review (blind level {bl} < claimed {level}): {item.text[:60]!r}")
                        continue

                # blind solver: the item must have exactly one correct option, the key, and no major problem
                if self.solver_llm is not None:
                    sv = solve_item(self.solver_llm, item, self.lang, v2=self.solver_v2)
                    entry["solver"] = {k: v for k, v in sv.items() if k != "solver_options"}
                    if sv["solver_verdict"] != "pass" and self.review_gate:
                        self.stats["held_by_solver"] += 1
                        self.stats["held_for_review"] += 1
                        entry["outcome"] = "held_for_review"
                        entry["review_reasons"] = list(entry.get("review_reasons") or []) + ["solver_disagrees"]
                        self.review_log.append(entry)
                        queue.append({**entry, "reviewer_reason": review["reason"], "secondary": None,
                                      "solver_options": sv.get("solver_options"), "item": item_dict})
                        print(f"Held for operator review (solver): {item.text[:60]!r}: {sv['solver_reason']}")
                        continue

                # language judge (optional, last because it costs a Claude call): a language fault holds the item for the operator
                if self.language_judge is not None:
                    lj = self.language_judge.judge(item, self.lang)
                    entry["language_judge"] = lj
                    if not lj.get("language_ok") and self.review_gate:
                        self.stats["held_by_language_judge"] = self.stats.get("held_by_language_judge", 0) + 1
                        self.stats["held_for_review"] += 1
                        entry["outcome"] = "held_for_review"
                        entry["review_reasons"] = list(entry.get("review_reasons") or []) + ["language_judge"]
                        self.review_log.append(entry)
                        queue.append({**entry, "reviewer_reason": review["reason"], "secondary": None, "item": item_dict})
                        print(f"Held for operator review (language): {item.text[:60]!r}: {[m.get('quote') for m in lj.get('major', [])][:3]}")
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
        print(f"Rejected by rule checks    : {s['rejected_by_rules']}  (held by rules: {s['held_by_rules']})")
        print(f"Rule issues                : {s['rule_issues']}")
        print(f"Held by the solver         : {s['held_by_solver']}")
        if "held_by_language_judge" in s or self.language_judge is not None:
            print(f"Held by the language judge : {s.get('held_by_language_judge', 0)}")
        if s.get("option_labels_stripped"):
            print(f"Option labels removed      : {s['option_labels_stripped']} items")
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
