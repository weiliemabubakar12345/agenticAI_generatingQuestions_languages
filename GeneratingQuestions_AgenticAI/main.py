import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict
import os
from core.llm_client import LLMClient

# Import core orchestrator from agents module
from agents.generator_agent import GeneratorAgent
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

    if args.lang not in ("en", "ja", "ko", "zhs", "zht"):
        raise SystemExit(f"--validate supports en, ja, ko, zhs, zht (got {args.lang!r})")

    factory = None
    audio = args.generate_audio
    if args.dry_run:
        from validator.dry_run import DryGenerator, DryReviewer
        reviewer = DryReviewer()
        factory = lambda lvl: DryGenerator(args.lang, lvl)
        audio = False
    elif args.evaluator_model:
        reviewer = LLMClient(model=args.evaluator_model)
    else:
        reviewer = LLMClient()
        logger.warning("Reviewer uses the SAME model as the generator (self-assessment bias applies). "
                       "Use --evaluator-model to change.")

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
    )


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
            generate_audio=args.generate_audio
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