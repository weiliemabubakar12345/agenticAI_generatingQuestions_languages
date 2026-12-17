# damida - 2026-11-24 - edit: --solver-v2
# damida - 2026-11-23 - edit: --language-judge (validator/language_judge.py); language rules on by default (--no-language-rules)
# damida - 2026-11-05 - edit: --retry-feedback passed through (optional, default off)
import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict
import os
# damida - 2026-11-05 - edit: --provider/--model/--temperature/--format-mode for testing different models
# damida - 2026-11-21 - edit: --language-rules (hold items with another language's characters or words, or open brackets)
# damida - 2026-11-20 - edit: --blind-level (blind level guess on its own; --validator-v2 --blind-level = the validator of the paper)
# damida - 2026-11-19 - edit (validator v2): --validator-v2 (rule checks v2 + reviewer prompt item2); the blind solver is no longer silently off:
#                        without a solver model/key the run stops unless --no-solver is given
# damida - 2026-11-16 - edit: --reviewer-prompt, --no-item-checks, --solver-model, --solver-provider for the new validator steps
from core.config import DEFAULT_PROVIDER
from core.llm_client import LLMClient

# Import core orchestrator from agents module
from agents.generator_agent import GeneratorAgent
from agents.level_generators.template_request import FORMAT_MODES
from utils.chinese_converter import convert_chinese, convert_item_dict

logger = logging.getLogger(__name__)

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for the Smart Polingo CLI."""
    parser = argparse.ArgumentParser(
        description="Smart Polingo: Agentic Multi-lingual Content Generator"
    )
    parser.add_argument(
        "--lang", "-l",
        type=str,
        default="en",
        choices=["en", "zhs", "zht", "es", "fr", "de", "ja", "ko", "ru"],
        help="Language code for the content generation."
    )
    parser.add_argument(
        "--level",
        "-lvl",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Target level (1: Words/Phrases, 2: Short Sentences, 3: Paragraphs, 4: Conversations)",
    )
    parser.add_argument(
        "--count",
        "-c",
        type=int,
        default=10,
        help="Number of items to generate (default: 10)",
    )
    parser.add_argument(
        "--topic",
        "-t",
        type=str,
        default="daily_life",
        help="Target topic or theme (e.g., 'ordering_food', 'travel', 'business')",
    )
    parser.add_argument(
        "--section",
        "-s",
        type=str,
        choices=["listening", "reading", "auto"],
        default="auto",
        help="Target skill section mode (default: auto)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="./output",
        help="Directory path to save generated JSON and audio files",
    )
    parser.add_argument(
        "--no-audio",
        action="store_false",
        dest="generate_audio",
        help="Disable Edge-TTS audio generation",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Check every generated item with the validator (word-list code gate + LLM reviewer) "
             "and hold unsure items in review_queue.json for the operator",
    )
    parser.add_argument(
        "--no-vocab",
        action="store_false",
        dest="use_vocab",
        help="With --validate: do not use the word-list code gate (reviewer gets no vocabulary facts)",
    )
    parser.add_argument(
        "--no-review-gate",
        action="store_false",
        dest="review_gate",
        help="With --validate: do not hold unsure items for the operator; bank them",
    )
    parser.add_argument(
        "--evaluator-model",
        type=str,
        default=None,
        help="With --validate: model for the reviewer (default: same model as the generator, "
             "so self-assessment bias applies)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --validate: stub generator and reviewer, no LLM or TTS (tests the flow only)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=DEFAULT_PROVIDER,
        choices=["ollama", "openrouter", "openai", "groq"],
        help="LLM provider for the generator (default: DEFAULT_LLM_PROVIDER in .env)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Generator model (default: the provider's model in .env). Also the reviewer's, unless --evaluator-model is set",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for every LLM call (default: provider default). Fix it when comparing models",
    )
    parser.add_argument(
        "--retry-feedback",
        action="store_true",
        help="On a retry, append the template rules the previous reply broke (same wording for every model). "
             "Helps the model, so report runs with and without it separately",
    )
    parser.add_argument(
        "--reviewer-prompt",
        choices=["item", "item2", "legacy"],
        default="item",
        help="--validate: 'item' (default) = key-blind validator/prompts/evaluate_item.txt for every item; "
             "'legacy' = the key-visible Level-1 prompt for every item (runs before 2026-11-16)",
    )
    parser.add_argument(
        "--validator-v2",
        dest="validator_v2",
        action="store_true",
        help="--validate: validator v2 = rule checks v2 (validator/item_checks.py) and the reviewer prompt 'item2' "
             "(full level template, level prediction); needs the packages of validator/level_check.py for the lexical check",
    )
    parser.add_argument(
        "--validator-v3",
        dest="validator_v3",
        action="store_true",
        help="--validate: validator v3 = validator v2 + the frozen level model (validator/level_model.py) + a level the reviewer names without the "
             "claimed level (items placed below their claimed level are held); needs the packages of validator/level_check.py",
    )
    parser.add_argument(
        "--blind-level",
        dest="blind_level",
        action="store_true",
        help="--validate: the reviewer names the level of a Level 3/4 item WITHOUT being told the claimed level; an item placed below its "
             "claimed level is held. With --validator-v2 this is the validator reported in the paper (validator v2 + blind level guess)",
    )
    parser.add_argument(
        "--language-rules",
        dest="language_rules",
        action="store_true",
        default=True,
        help="--validate: language rules (validator/item_checks.py check 12; no tokenizer needed): hold items with characters or words of another "
             "language, brackets that do not close, one character of the other Chinese script, a misplaced Korean blank, an option written next to "
             "its blank; strip option labels from option text. ON by default since 2026-11-23 (this flag is kept for old commands)",
    )
    parser.add_argument(
        "--no-language-rules",
        dest="language_rules",
        action="store_false",
        help="--validate: turn the language rules off. Needed to reproduce the validator reported in the paper "
             "(--validator-v2 --blind-level --no-language-rules), which was frozen before these rules existed",
    )
    parser.add_argument(
        "--language-judge",
        dest="language_judge",
        nargs="?",
        const="claude-sonnet-5-5",
        default=None,
        help="--validate: after all other checks, a Claude language judge (validator/language_judge.py) holds items with a language fault "
             "(another language, misspelling/non-word, cut-off text, wrong Chinese script, grammar). Optional model, default claude-sonnet-5-5; "
             "needs ANTHROPIC_API_KEY. Added 2026-11-23 after the survey raters' comments; not part of the validator reported as v1/v2",
    )
    parser.add_argument(
        "--no-item-checks",
        dest="item_checks",
        action="store_false",
        help="--validate: skip the rule checks (validator/item_checks.py) that run before the reviewer",
    )
    parser.add_argument(
        "--solver-model",
        type=str,
        default=None,
        help="--validate: model of the blind solver (validator/solver.py). Default: claude-haiku-5-5 (anthropic) when "
             "ANTHROPIC_API_KEY is set, else off. Use a model stronger than the generator",
    )
    parser.add_argument(
        "--solver-v2",
        dest="solver_v2",
        action="store_true",
        help="--validate: solver v2 (validator/solver.py): problems that are always major (a second defensible option, an answer that is "
             "not stated, ...) and an evidence quote that must be in the stimulus. Added 2026-11-24; not part of the validator of the paper",
    )
    parser.add_argument(
        "--no-solver",
        dest="solver",
        action="store_false",
        help="--validate: turn the blind solver off (items with no or two correct options can then reach the bank)",
    )
    parser.add_argument(
        "--solver-provider",
        type=str,
        default=None,
        help="Provider of --solver-model: anthropic, openai, groq, openrouter, ollama (default: --provider)",
    )
    parser.add_argument(
        "--format-mode",
        type=str,
        choices=list(FORMAT_MODES),
        default="schema",
        help="schema: structured output with the template's JSON schema; prompt: template in the prompt only; "
             "legacy: old json_object behaviour. Every attempt is logged to format_log.jsonl",
    )

    return parser.parse_args()


def merge_json_outputs(output_dir="./output", target_lang="en", output_filename=None):
    """
    Merges batch_{lang}.json and {lang}_items.json into a single master file.
    Supports any target language ('ja', 'ko', 'en', 'zhs', etc.).
    """
    if output_filename is None:
        output_filename = f"{target_lang}_all_levels.json"

    combined_items = []
    seen_fingerprints = set()

    files_to_merge = [
        os.path.join(output_dir, f"{target_lang}_items.json"),
        os.path.join(output_dir, f"batch_{target_lang}.json")
    ]

    for file_path in files_to_merge:
        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    
                    # Unwrap dictionary if data is wrapped inside a key like {"items": [...]}
                    if isinstance(data, dict):
                        data = data.get("items", [])

                    if isinstance(data, list):
                        for item in data:
                            if not isinstance(item, dict):
                                continue

                            # Normalize audio_path to audioUrl
                            if "audio_path" in item:
                                if not item.get("audioUrl"):
                                    item["audioUrl"] = item.get("audio_path")
                                item.pop("audio_path", None)

                            # Compound deduplication key
                            text_key = (item.get("text") or "").strip().lower()
                            q_key = (item.get("question") or "").strip().lower()
                            opts = sorted([
                                opt.get("content", "").strip().lower()
                                for opt in item.get("options", [])
                                if isinstance(opt, dict) and opt.get("content")
                            ])
                            fp = f"{text_key}|{q_key}|{','.join(opts)}"
                            if fp not in seen_fingerprints:
                                seen_fingerprints.add(fp)
                                combined_items.append(item)
            except Exception as e:
                logger.error(f"Error reading {file_path} during merge: {e}")

    destination_path = os.path.join(output_dir, output_filename)
    with open(destination_path, "w", encoding="utf-8") as f:
        json.dump(combined_items, f, ensure_ascii=False, indent=2)

    logger.info(f"🔄 [{target_lang.upper()}] Automatically merged {len(combined_items)} items into {destination_path}")


def build_validated_agent(args: argparse.Namespace):
    """GeneratorAgent with the validator in front of the bank (main.py --validate)."""
    from agents.validated_agent import ValidatedGeneratorAgent

    if args.lang not in ("en", "ja", "ko", "zhs", "zht", "es"):
        raise SystemExit(f"--validate supports en, ja, ko, zhs, zht, es (got {args.lang!r})")

    factory = None
    audio = args.generate_audio
    if args.dry_run:
        from validator.dry_run import DryGenerator, DryReviewer
        reviewer = DryReviewer()
        factory = lambda lvl: DryGenerator(args.lang, lvl)
        audio = False
    elif args.evaluator_model:
        reviewer = LLMClient(provider=args.provider, model=args.evaluator_model, temperature=args.temperature)
    else:
        reviewer = LLMClient(provider=args.provider, model=args.model, temperature=args.temperature)
        logger.warning("Reviewer uses the SAME model as the generator (self-assessment bias applies). "
                       "Use --evaluator-model to change.")

    solver = None
    if args.solver and not args.dry_run:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
        model, provider = args.solver_model, args.solver_provider
        if not model and os.environ.get("ANTHROPIC_API_KEY"):
            model, provider = "claude-haiku-5-5", provider or "anthropic"
        if model:
            from validator.solver import make_solver_client
            solver = make_solver_client(provider or args.provider, model)
            logger.info(f"Blind solver: {model} ({provider or args.provider})")
    if solver is None and not args.dry_run:
        if args.solver:
            raise SystemExit("The blind solver is required but no solver is configured (no --solver-model and no ANTHROPIC_API_KEY). "
                             "Set one, or pass --no-solver to run without it: then items with no or two correct options can reach the bank.")
        logger.warning("The blind solver is OFF (--no-solver). Items with no or two correct options can reach the bank "
                       "(see validator/solver.py).")

    if args.dry_run and args.language_rules:
        logger.info("Dry run: language rules off (the stub writes English placeholder text in every language)")
    return ValidatedGeneratorAgent(
        lang=args.lang,
        level=args.level,
        count=args.count,
        topic=args.topic,
        section=args.section,
        output_dir=Path(args.output_dir),
        generate_audio=audio,
        reviewer_llm=reviewer,
        use_vocab=args.use_vocab,
        review_gate=args.review_gate,
        generator_factory=factory,
        llm_client=None if args.dry_run else build_generator_client(args),
        format_mode=args.format_mode,
        retry_feedback=args.retry_feedback,
        item_checks=args.item_checks,
        reviewer_prompt=("item2" if (args.validator_v2 or args.validator_v3) and args.reviewer_prompt == "item" else args.reviewer_prompt),
        rules_v2=args.validator_v2 or args.validator_v3,
        rules_v3=args.validator_v3,
        lang_rules=args.language_rules and not args.dry_run,   # the dry-run stub writes English placeholder text in every language
        blind_level=args.blind_level or args.validator_v3,
        solver_llm=solver,
        language_judge=_language_judge(args),
        solver_v2=args.solver_v2,
    )


def _language_judge(args: argparse.Namespace):
    if not args.language_judge or args.dry_run:
        return None
    from validator.language_judge import LanguageJudge
    logger.info(f"Language judge: {args.language_judge} (anthropic)")
    return LanguageJudge(model=args.language_judge)


def build_generator_client(args: argparse.Namespace) -> LLMClient:
    client = LLMClient(provider=args.provider, model=args.model, temperature=args.temperature)
    logger.info(f"🤖 Generator: {client.provider} / {client.model} | temperature={client.temperature} "
                f"| format mode={args.format_mode} | retry feedback={args.retry_feedback}")
    return client


async def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the content generation pipeline based on the provided arguments."""
    
    logger.info(
        f"🚀 Starting Smart Polingo Generator | Lang={args.lang.upper()} | Level={args.level} | Section={args.section}"
    )
    
    if args.validate:
        generator_agent = build_validated_agent(args)
    else:
        generator_agent = GeneratorAgent(
            lang=args.lang,
            level=args.level,
            count=args.count,
            topic=args.topic,
            section=args.section,
            output_dir=Path(args.output_dir),
            generate_audio=args.generate_audio,
            llm_client=build_generator_client(args),
            format_mode=args.format_mode,
            retry_feedback=args.retry_feedback,
        )
    
    result = await generator_agent.generate_content()
    
    items_data = result.model_dump() if hasattr(result, "model_dump") else result
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # What this run actually cost. Every response carried a "usage" block all along; it
    # was parsed and discarded, so no v1 run could be compared with anything.
    usage = dict(LLMClient.TOTAL_USAGE)
    (output_dir / "token_usage.json").write_text(
        json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8")
    if usage["calls"]:
        logger.info(f"🔢 Tokens: {usage['total_tokens']:,} total "
                    f"({usage['prompt_tokens']:,} in / {usage['completion_tokens']:,} out) "
                    f"over {usage['calls']} calls")
    
    # 1. Note: GeneratorAgent already saved the cumulative items to f"{args.lang}_items.json" as a flat list.
    logger.info(f"💾 Cumulative items successfully saved to {output_dir / f'{args.lang}_items.json'} via GeneratorAgent")
    
    # 2. Auto-generate twin file if target language is Chinese (zhs or zht)
    if args.lang in ["zhs", "zht"]:
        twin_lang = "zht" if args.lang == "zhs" else "zhs"
        
        # Load the cumulative items list from the newly saved lang_items.json
        lang_items_file = output_dir / f"{args.lang}_items.json"
        cumulative_items = []
        if lang_items_file.exists():
            try:
                with open(lang_items_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        cumulative_items = data.get("items", [])
                    elif isinstance(data, list):
                        cumulative_items = data
            except Exception as e:
                logger.error(f"Error loading {lang_items_file} for twin conversion: {e}")

        twin_items_data = [convert_item_dict(item, target=twin_lang) for item in cumulative_items]

        twin_out_file = output_dir / f"{twin_lang}_items.json"
        with open(twin_out_file, "w", encoding="utf-8") as f:
            json.dump(twin_items_data, f, ensure_ascii=False, indent=2)
        logger.info(f"💾 Auto-generated twin items for [{twin_lang.upper()}] saved to {twin_out_file}")

        # Also save twin batch
        twin_batch_data = convert_item_dict(items_data, target=twin_lang)
        twin_batch_data["lang"] = twin_lang
        twin_batch_file = output_dir / f"batch_{twin_lang}.json"
        with open(twin_batch_file, "w", encoding="utf-8") as f:
            json.dump(twin_batch_data, f, ensure_ascii=False, indent=2)

        # Merge twin files
        merge_json_outputs(output_dir=args.output_dir, target_lang=twin_lang)
        logger.info(f"🔄 Converted {len(twin_items_data)} items from [{args.lang.upper()}] to [{twin_lang.upper()}]")
    
    # Save batch output JSON
    out_file = output_dir / f"batch_{args.lang}.json"
    data_to_save = items_data

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data_to_save, f, ensure_ascii=False, indent=2)

    logger.info(f"🎉 Successfully generated items! Output saved to: {out_file}")

    # Automatically trigger merge using the target language passed in CLI!
    merge_json_outputs(output_dir=args.output_dir, target_lang=args.lang)

    return result


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    args = parse_arguments()
    
    try:
        asyncio.run(run_pipeline(args))
    except KeyboardInterrupt:
        logger.warning("\nExecution canceled by user.")
        sys.exit(1)
    except Exception as e:
        logger.critical(f"Fatal error during pipeline run: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()