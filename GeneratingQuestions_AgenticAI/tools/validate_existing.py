# damida - 2026-11-16 - edit: --reviewer-prompt (item / legacy), recorded in settings.json and every result line
# damida - 2026-11-11 - new: run the repo's validator (ValidatedGeneratorAgent._validate = code gate + LLM reviewer)
#                       on items that were already generated, without generating anything again
"""
Apply the validator of `main.py --validate` to the items already saved by finished runs.

    python tools/validate_existing.py --reviewer-model gemma3:12b \
        exp/fmt/qwen2.5_7b_schema exp/fmt/llama3.1_8b_schema_primary \
        exp/fmt/granite3.3_8b_schema exp/fmt/aya-expanse_8b_schema \
        --out exp/validate/reviewer_gemma3_12b

Why this equals --validate for every item: in agents/validated_agent.py each generated item goes
generate -> _validate(item) -> reject / hold / duplicate check -> bank, and nothing from the
validator is fed back to the generator. So the verdict for an item does not depend on whether the
validator ran during generation. This script calls the SAME method (ValidatedGeneratorAgent._validate,
unbound, on an object with the same attributes), with the reviewer at the generation temperature
(main.py: LLMClient(provider, model=--evaluator-model, temperature=--temperature)).

Input per template folder: {lang}_items.json (the unique items of that run; duplicates were already
dropped by GeneratorAgent's fingerprint check, which in --validate also runs after the validator).
Output: <out>/results.jsonl, one line per item (verdict, reason, vocab flag, review reasons,
seconds and reviewer tokens). Resumable: items already in results.jsonl are skipped.
Safety: a reviewer CALL failure (endpoint down) is not written as a result; the run stops.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.validated_agent import ValidatedGeneratorAgent  # noqa: E402
from core.llm_client import LLMClient  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from result_index import load_indexed  # noqa: E402
from schemas.items_schemas import AssessmentItem  # noqa: E402


def template_dirs(run: Path):
    for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        parts = d.name.split("_")            # e.g. zhs_l3_listening
        if len(parts) == 3 and parts[1].startswith("l") and parts[1][1:].isdigit():
            yield d, parts[0], int(parts[1][1:]), parts[2]


def load_items(d: Path, lang: str):
    f = d / f"{lang}_items.json"
    if not f.exists():
        return []
    data = json.loads(f.read_text(encoding="utf-8"))
    return data["items"] if isinstance(data, dict) else data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--reviewer-model", required=True)
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--temperature", type=float, default=0.7, help="same as the generation runs (default 0.7)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reviewer-prompt", choices=["item", "item2", "legacy"], default="item",
                    help="item: validator/prompts/evaluate_item.txt (default); legacy: the Level-1 prompt (paper runs)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many NEW items (test runs)")
    ap.add_argument("--price-in", type=float, default=0.0, help="US$ per 1M input tokens (for the spend cap)")
    ap.add_argument("--price-out", type=float, default=0.0, help="US$ per 1M output tokens")
    ap.add_argument("--max-usd", type=float, default=0.0, help="stop before the estimated spend of this run passes this")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    res_file = args.out / "results.jsonl"
    done = set(load_indexed(res_file, {r.name: r for r in args.runs}))   # (run, template, position)
    (args.out / "settings.json").write_text(json.dumps({
        "reviewer_model": args.reviewer_model, "provider": args.provider, "temperature": args.temperature,
        "use_vocab": True, "reviewer_prompt": args.reviewer_prompt, "max_usd": args.max_usd, "runs": [str(r) for r in args.runs]}, indent=2), encoding="utf-8")

    reviewer = LLMClient(provider=args.provider, model=args.reviewer_model, temperature=args.temperature)
    new = 0

    def spent():
        return (reviewer.usage["prompt_tokens"] * args.price_in + reviewer.usage["completion_tokens"] * args.price_out) / 1e6

    with res_file.open("a", encoding="utf-8") as out:
        for run in args.runs:
            for d, lang, level, section in template_dirs(run):
                for idx, raw in enumerate(load_items(d, lang)):
                    key = (run.name, d.name, idx)
                    if key in done:
                        continue
                    if args.max_usd and spent() + 0.005 > args.max_usd:
                        print(f"!! spend cap reached: ~US${spent():.3f} of {args.max_usd}. Stopping (resumable).")
                        return 2
                    item = AssessmentItem(**raw)
                    agent = SimpleNamespace(lang=lang, level=level, reviewer_llm=reviewer, use_vocab=True,
                                            reviewer_prompt=args.reviewer_prompt)
                    before = dict(reviewer.usage)
                    t0 = time.time()
                    review = ValidatedGeneratorAgent._validate(agent, item)
                    secs = round(time.time() - t0, 2)
                    if review["verdict"] == "error" and review["reason"].startswith("reviewer call failed"):
                        print(f"!! reviewer call failed on {key}: {review['reason']}. Nothing written; stopping.")
                        return 1
                    rec = {"run": run.name, "template": d.name, "lang": lang, "level": level, "section": section,
                           "idx": idx, "item_id": raw.get("id"), "verdict": review["verdict"], "reason": review["reason"],
                           "feedback": review.get("feedback", ""), "vocab_flag": review.get("vocab_flag"),
                           "needs_review": review.get("needs_review"),
                           "review_reasons": review.get("review_reasons"), "seconds": secs,
                           "reviewer_usage": {k: reviewer.usage[k] - before.get(k, 0) for k in reviewer.usage},
                           "reviewer_model": args.reviewer_model, "reviewer_prompt": args.reviewer_prompt,
                           "my_answer": review.get("my_answer"), "my_level": review.get("my_level")}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    new += 1
                    print(f"{key} {review['verdict']} flag={rec['vocab_flag']} {secs}s", flush=True)
                    if args.limit and new >= args.limit:
                        return 0
    print(f"done: {new} new items; estimated spend this run US${spent():.3f} (list prices)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
