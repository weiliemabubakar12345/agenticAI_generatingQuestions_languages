"""
Run the LLM reviewer (validator) on items that already exist, under three conditions,
to answer one question: does the validator judge an item correctly when the item really
IS at the level being claimed?

    python tools/review_items.py exp/groundtruth/ja_items.json \
        --reviewer-model gemma4:12b --repeats 3 --output-dir exp/groundtruth/review

Conditions (each item is judged under each):
  A  WRONG LEVEL   reviewer told the target is Novice / JLPT N5, word list on.
                   A JLPT N1 word is above that level, so a good validator rejects.
  B  RIGHT LEVEL   reviewer told the target is the item's true level (--true-label,
                   --true-target), word list on. A correct item should be accepted.
  C  RIGHT LEVEL, NO LIST   as B but without the word-list facts: what the model manages alone.

Items must carry "expected" outcomes in the sidecar ground_truth_meta.json, or you read
the table by eye. The script never edits the item files. --dry-run uses a stub that always
accepts, to check the plumbing without a model.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from validator.evaluator import evaluate_item  # noqa: E402

# expected verdict per (item id suffix, condition). "reject" means a good validator rejects.
EXPECTED = {
    "pos": {"A": "reject", "B": "accept", "C": "accept"},
    "neg_wrongkey": {"A": "reject", "B": "reject", "C": "reject"},
    # N5-easy item: fine at N5 (A); far too easy when the claimed level is N1 (B, C)
    "easy": {"A": "accept", "B": "reject", "C": "reject"},
}


class StubLLM:
    model = "stub"

    def generate_json(self, prompt, system_prompt=None, **kw):
        return {"verdict": "accept", "reason": "stub", "feedback": ""}


def as_item(d):
    return NS(text=d["text"], section=d.get("section", "reading"), question=d["question"],
              options=[NS(key=o["key"], content=o["content"]) for o in d["options"]],
              correct_answer=d["correct_answer"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items_file")
    ap.add_argument("--reviewer-model", required=False, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--true-label", default="JLPT N1", help="level wording shown to the reviewer in B and C")
    ap.add_argument("--true-target", default="N1", help="word-list level used in B")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data = json.loads(Path(args.items_file).read_text(encoding="utf-8"))
    lang = data["lang"]

    if args.dry_run:
        llm = StubLLM()
    else:
        from core.llm_client import LLMClient
        llm = LLMClient(model=args.reviewer_model)
    print(f"Reviewer model: {getattr(llm, 'model', '?')}   repeats: {args.repeats}")

    conditions = {
        "A": dict(use_vocab=True, target="N5", level_label=None),
        "B": dict(use_vocab=True, target=args.true_target, level_label=args.true_label),
        "C": dict(use_vocab=False, target=None, level_label=args.true_label),
    }
    results = []
    for d in data["items"]:
        item = as_item(d)
        for cond, kw in conditions.items():
            for r in range(args.repeats):
                out = evaluate_item(llm, item, lang, 1, prompt_level=1, **kw)
                results.append({"item": d["id"], "condition": cond, "run": r + 1,
                                "verdict": out["verdict"], "reason": out["reason"],
                                "feedback": out["feedback"], "vocab_flag": out.get("vocab_flag"),
                                "vocab_facts": out.get("vocab_facts")})

    print(f"\n{'item':28} {'cond':4} {'verdicts':28} {'expected':9} match  vocab_flag")
    for d in data["items"]:
        key = ("pos" if d["id"].endswith("_pos") else "neg_wrongkey" if "neg_wrongkey" in d["id"]
               else "easy" if "_easy_" in d["id"] else None)
        for cond in conditions:
            rows = [x for x in results if x["item"] == d["id"] and x["condition"] == cond]
            tally = Counter(x["verdict"] for x in rows)
            exp = EXPECTED.get(key, {}).get(cond, "?")
            match = "-" if exp == "?" else ("YES" if tally.get(exp, 0) == len(rows) else
                                            "PARTLY" if tally.get(exp, 0) else "NO")
            print(f"{d['id']:28} {cond:4} {dict(tally)!s:28} {exp:9} {match:6} {rows[0]['vocab_flag']}")
    print("\nFirst reason per item/condition:")
    seen = set()
    for x in results:
        k = (x["item"], x["condition"])
        if k not in seen:
            seen.add(k)
            print(f"  {x['item']} [{x['condition']}] {x['verdict']}: {x['reason']}")

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "review_results.json").write_text(json.dumps(
            {"model": getattr(llm, "model", None), "args": vars(args), "results": results},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved to {out / 'review_results.json'}")


if __name__ == "__main__":
    main()
