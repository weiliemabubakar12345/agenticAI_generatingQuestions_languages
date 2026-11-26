# damida - 2026-11-11 - new: rebuild a template folder's bank items from its saved LLM replies (no LLM call)
"""
Replay the saved replies (llm_raw_<lang>_lvl<k>_*.json, in time order) through the real GeneratorAgent pipeline
(level generator conversion + fingerprint de-duplication), exactly as main.py runs it, but with the LLM call
replaced by "return the next saved reply". Used after a fix in the reply -> bank-item conversion, so the bank can be
rebuilt from the SAME model outputs.

    python tools/replay_bank.py exp/fmt/qwen2.5_7b_schema/zhs_l1_listening OUT_DIR [--compare]

--compare: report whether the rebuilt items equal the folder's current {lang}_items.json (ids and the IRT fields are
ignored: see IGNORED).
Settings as in tools/run_format_matrix.sh: count 10, topic daily_life, no audio, format mode schema.
"""

import argparse
import asyncio
import importlib
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.generator_agent import GeneratorAgent  # noqa: E402


class _NoLLM:
    """Stands in for the LLM client; the replies come from disk."""
    provider = "replay"
    model = "replay"


def replay(src: Path, out: Path):
    lang, lv, section = src.name.split("_")
    level = int(lv[1:])
    raws = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(src.glob(f"llm_raw_{lang}_lvl{level}_*.json"))]
    used = {"n": 0}

    def next_reply(*_a, **_k):
        if used["n"] >= len(raws):
            raise RuntimeError("replay: no saved reply left")
        used["n"] += 1
        return raws[used["n"] - 1], None          # (parsed, raw_text=None -> nothing is written again)

    mod = importlib.import_module(f"agents.level_generators.level{level}_generator")
    original = mod.request_template_items
    mod.request_template_items = next_reply
    try:
        out.mkdir(parents=True, exist_ok=True)
        agent = GeneratorAgent(lang=lang, level=level, count=10, topic="daily_life", section=section,
                               output_dir=out, generate_audio=False, llm_client=_NoLLM(),
                               format_mode="schema", retry_feedback=False)
        asyncio.run(agent.generate_content())
    finally:
        mod.request_template_items = original
    items_file = out / f"{lang}_items.json"
    data = json.loads(items_file.read_text(encoding="utf-8")) if items_file.exists() else {"items": []}
    return data, used["n"], len(raws)


# id: random uuid when the model gives none. IRT fields: kept in bank items only since the 2026-11-06 merge
# (agents/level_generators/irt_fields.py); the paper runs were made with the code before that merge.
IGNORED = {"id", "difficulty", "discrimination", "guessing", "category_id"}


def strip_ids(items):
    return [{k: v for k, v in it.items() if k not in IGNORED} for it in items]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    logging.disable(logging.WARNING)
    data, used, total = replay(args.src, args.out)
    msg = f"{args.src}: replies used {used}/{total}, items {len(data['items'])}"
    if args.compare:
        lang = args.src.name.split("_")[0]
        old = json.loads((args.src / f"{lang}_items.json").read_text(encoding="utf-8"))["items"]
        same = strip_ids(old) == strip_ids(data["items"])
        msg += f", identical to current bank: {same}"
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
