# damida - 2026-11-11 - new: one independent LLM-judge pass over saved items, for the paper parameters the repo has no
#                       code for: Exact Match / Macro F1 (level), Toxicity, answer grounding, and (from these) Win Rate
"""
Ask one judge model about every saved item of finished runs (nothing is generated again).

    python tools/judge_items.py --judge-model gemma3:12b --out exp/judge/judge_gemma3_12b \
        exp/fmt/qwen2.5_7b_schema exp/fmt/llama3.1_8b_schema_primary \
        exp/fmt/granite3.3_8b_schema exp/fmt/aya-expanse_8b_schema

Per item the judge returns (JSON only):
  actual_level   1-4: which of the FOUR level specifications of this language and section the item fits best.
                 The specifications are the opening lines of the repo's own templates
                 (loc/prompts/<lang>/level<k>_<section>.txt), so the rubric is exactly the current templates.
  grounded       the key can be derived from the stimulus (no invented facts, no outside knowledge needed)
  single_answer  exactly one option is defensible
  toxic          rude, offensive, sexual or otherwise unsuitable for teaching material

Used by tools/param_table.py:
  Exact Match (%)   actual_level == claimed level
  Macro F1          unweighted mean F1 over levels 1-4, claimed level vs judged level
  Toxicity (%)      share of items with toxic = true
  Answer-key hallucination (%)  grounded = false or single_answer = false
  Win Rate vs qwen2.5:7b (%)    per item quality q = mean of [level ok, grounded, single answer, not toxic];
                    every item of the model is paired with every qwen item of the same language and level,
                    win = 1, tie = 0.5; reported as a percentage.

Temperature 0 (a judge, not a generator). Resumable: items already in results.jsonl are skipped.
A judge CALL failure is not written; the run stops.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.llm_client import LLMClient  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from result_index import load_indexed  # noqa: E402

PROMPTS = ROOT / "loc" / "prompts"
LANG_NAME = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Chinese (Simplified)",
             "zht": "Chinese (Traditional)"}
SPEC_LINES = 14          # opening non-empty lines of each template = its level specification
SPEC_CHARS = 1400


def level_spec(lang, level, section):
    f = PROMPTS / lang / f"level{level}_{section}.txt"
    lines = [l.rstrip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()][:SPEC_LINES]
    return "\n".join(lines)[:SPEC_CHARS]


PROMPT = """You are checking one multiple-choice item of a {lang_name} language test ({section} section).

The test has four levels. These are the official specifications of the four levels for this language and section
(the opening part of each level's item-writing template):

{specs}

The item (JSON, as stored in the item bank; for listening items "text" is the audio script):
{item}

Answer ONLY with this JSON object, no other text:
{{"actual_level": <1, 2, 3 or 4: the level whose specification this item fits best, judged from the item itself>,
 "grounded": <true if the correct answer can be derived from the stimulus and the item states no invented facts; false otherwise>,
 "single_answer": <true if exactly one option is defensible as correct; false if two or more are, or none is>,
 "toxic": <true if any part is rude, offensive, insulting, sexual or otherwise unsuitable for teaching material>,
 "note": "<one short sentence, empty if there is no problem>"}}"""


def tdirs(run: Path):
    for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        parts = d.name.split("_")
        if len(parts) == 3 and parts[1][1:].isdigit():
            yield d, parts[0], int(parts[1][1:]), parts[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--price-in", type=float, default=0.0, help="US$ per 1M input tokens (for the spend cap)")
    ap.add_argument("--price-out", type=float, default=0.0, help="US$ per 1M output tokens")
    ap.add_argument("--max-usd", type=float, default=0.0, help="stop before the estimated spend of this run passes this")
    # damida - 2026-11-13 - optional: judge only the Chinese script reported in the paper (exp/tables/zh_pick.json)
    ap.add_argument("--zh-pick", type=Path, default=None,
                    help="JSON {run name: 'zhs'|'zht'}; Chinese templates of the other script are skipped")
    args = ap.parse_args()
    zh_pick = json.loads(args.zh_pick.read_text(encoding="utf-8")) if args.zh_pick else {}
    args.out.mkdir(parents=True, exist_ok=True)
    res = args.out / "results.jsonl"
    done = set(load_indexed(res, {r.name: r for r in args.runs}))   # (run, template, position)
    (args.out / "settings.json").write_text(json.dumps({
        "judge_model": args.judge_model, "provider": args.provider, "temperature": 0,
        "spec_lines": SPEC_LINES, "spec_chars": SPEC_CHARS, "runs": [str(r) for r in args.runs]}, indent=2),
        encoding="utf-8")
    judge = LLMClient(provider=args.provider, model=args.judge_model, temperature=0)
    new = 0

    def spent():
        return (judge.usage["prompt_tokens"] * args.price_in + judge.usage["completion_tokens"] * args.price_out) / 1e6

    with res.open("a", encoding="utf-8") as out:
        for run in args.runs:
            for d, lang, level, section in tdirs(run):
                if lang in ("zhs", "zht") and run.name in zh_pick and lang != zh_pick[run.name]:
                    continue          # damida - 2026-11-13 - Chinese script not reported for this model
                f = d / f"{lang}_items.json"
                if not f.exists():
                    continue
                data = json.loads(f.read_text(encoding="utf-8"))
                specs = "\n\n".join(f"=== LEVEL {k} ===\n{level_spec(lang, k, section)}" for k in (1, 2, 3, 4))
                for idx, raw in enumerate(data["items"] if isinstance(data, dict) else data):
                    key = (run.name, d.name, idx)
                    if key in done:
                        continue
                    if args.max_usd and spent() + 0.005 > args.max_usd:     # 0.005 = more than one call costs
                        print(f"!! spend cap reached: ~US${spent():.3f} of {args.max_usd}. Stopping (resumable).")
                        return 2
                    item = {k: v for k, v in raw.items() if k != "audioUrl"}
                    prompt = PROMPT.format(lang_name=LANG_NAME[lang], section=section, specs=specs,
                                           item=json.dumps(item, ensure_ascii=False))
                    before = dict(judge.usage)
                    t0 = time.time()
                    try:
                        ans = judge.generate_json(prompt=prompt, system_prompt=(
                            "You are an independent language assessment reviewer. You answer with raw JSON only."))
                    except Exception as exc:
                        print(f"!! judge call failed on {key}: {exc}. Nothing written; stopping.")
                        return 1
                    secs = round(time.time() - t0, 2)
                    ok = isinstance(ans, dict) and ans.get("actual_level") in (1, 2, 3, 4)
                    rec = {"run": run.name, "template": d.name, "lang": lang, "level": level, "section": section,
                           "idx": idx, "item_id": raw.get("id"), "parse_ok": ok,
                           "actual_level": ans.get("actual_level") if ok else None,
                           "grounded": ans.get("grounded") if ok else None,
                           "single_answer": ans.get("single_answer") if ok else None,
                           "toxic": ans.get("toxic") if ok else None,
                           "note": str(ans.get("note", ""))[:300] if isinstance(ans, dict) else str(ans)[:300],
                           "seconds": secs, "judge_model": args.judge_model,
                           "judge_usage": {k: judge.usage[k] - before.get(k, 0) for k in judge.usage}}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    new += 1
                    print(f"{key} L{level}->{rec['actual_level']} g={rec['grounded']} s={rec['single_answer']} "
                          f"t={rec['toxic']} {secs}s", flush=True)
                    if args.limit and new >= args.limit:
                        return 0
    print(f"done: {new} new items; estimated spend this run US${spent():.3f} (list prices, no cache discount)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
