# damida - 2026-11-20 - new: blind level prediction (validator v3) over items that already exist, without generating anything again
"""
    python tools/level_blind_existing.py --reviewer-model gemma3:12b --out exp/validate/level_blind_gemma3_12b_v4 RUN...
One line per item: run, template, idx, lang, level (claimed), blind_level (1-4 or null), seconds. Resumable. A model-call failure is not a result: 3 in a row stop the run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.llm_client import LLMClient  # noqa: E402
from result_index import load_indexed  # noqa: E402
from schemas.items_schemas import AssessmentItem  # noqa: E402
from validate_existing import load_items, template_dirs  # noqa: E402
from validator.evaluator import predict_level_blind  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--reviewer-model", required=True)
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--levels", default="1234", help="only items of these claimed levels (e.g. 34)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = a.out / "results.jsonl"
    done = set(load_indexed(res, {r.name: r for r in a.runs}))
    llm = LLMClient(provider=a.provider, model=a.reviewer_model, temperature=a.temperature)
    new, fails = 0, 0
    with res.open("a", encoding="utf-8") as out:
        for run in a.runs:
            for d, lang, level, section in template_dirs(run):
                if str(level) not in a.levels:
                    continue
                for idx, raw in enumerate(load_items(d, lang)):
                    key = (run.name, d.name, idx)
                    if key in done:
                        continue
                    t0 = time.time()
                    lv = predict_level_blind(llm, AssessmentItem(**raw), lang)
                    if lv is None:
                        fails += 1
                        if fails >= 3:
                            print("!! three unusable replies in a row; stopping"); return 1
                    else:
                        fails = 0
                    out.write(json.dumps({"run": run.name, "template": d.name, "lang": lang, "level": level, "section": section, "idx": idx,
                                          "item_id": raw.get("id"), "blind_level": lv, "seconds": round(time.time() - t0, 2)}, ensure_ascii=False) + "\n")
                    out.flush(); new += 1
                    print(f"{key} claimed {level} -> {lv}", flush=True)
                    if a.limit and new >= a.limit:
                        return 0
    print(f"done: {new} new items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
