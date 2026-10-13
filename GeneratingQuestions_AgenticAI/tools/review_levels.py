"""
Per-level ground-truth test for the reviewer (validator), Japanese.

    python tools/review_levels.py exp/groundtruth/ja_items_levels.json \
        --reviewer-model gemma4:12b --repeats 1 --output-dir exp/groundtruth/review_levels_gemma

Each item id ends in its true JLPT level (ja_lvl_N3 ...). Every item is shown to the
reviewer with three claims: the TRUE level, one level HARDER and one level EASIER (where
they exist), each with the word list ON and OFF. Expected: accept only at the true level.
A call prints a progress line, so a long run is not silent.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from validator.evaluator import evaluate_item  # noqa: E402

ORDER = ["N5", "N4", "N3", "N2", "N1"]  # easiest -> hardest


class StubLLM:
    model = "stub"

    def generate_json(self, prompt, system_prompt=None, **kw):
        return {"verdict": "accept", "reason": "stub", "feedback": ""}


def as_item(d):
    return NS(text=d["text"], section=d.get("section", "reading"), question=d["question"],
              options=[NS(key=o["key"], content=o["content"]) for o in d["options"]],
              correct_answer=d["correct_answer"])


def claims_for(true):
    i = ORDER.index(true)
    out = [(true, "true")]
    if i + 1 < len(ORDER):
        out.append((ORDER[i + 1], "harder"))
    if i > 0:
        out.append((ORDER[i - 1], "easier"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items_file")
    ap.add_argument("--reviewer-model", default=None)
    ap.add_argument("--repeats", type=int, default=1)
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
    print(f"Reviewer model: {getattr(llm, 'model', '?')}   repeats: {args.repeats}", flush=True)

    plan = []
    for d in data["items"]:
        true = d["id"].rsplit("_", 1)[1]
        for claim, rel in claims_for(true):
            for lst in (True, False):
                plan.append((d, true, claim, rel, lst))
    total = len(plan) * args.repeats
    results, n = [], 0
    for d, true, claim, rel, lst in plan:
        item = as_item(d)
        for r in range(args.repeats):
            n += 1
            out = evaluate_item(llm, item, lang, 1, prompt_level=1, use_vocab=lst,
                                target=claim if lst else None, level_label=f"JLPT {claim}")
            expected = "accept" if rel == "true" else "reject"
            results.append({"item": d["id"], "true_level": true, "claimed": claim, "relation": rel,
                            "list": lst, "run": r + 1, "expected": expected,
                            "verdict": out["verdict"], "reason": out["reason"],
                            "vocab_flag": out.get("vocab_flag"), "vocab_facts": out.get("vocab_facts")})
            print(f"[{n}/{total}] {d['id']} claimed {claim} ({rel}) list={'on' if lst else 'off'} "
                  f"-> {out['verdict']}", flush=True)

    print(f"\n{'true':5} {'claimed':8} {'relation':8} {'list':5} {'verdicts':22} expected  match")
    for d, true, claim, rel, lst in plan:
        rows = [x for x in results if x["item"] == d["id"] and x["claimed"] == claim and x["list"] == lst]
        tally = Counter(x["verdict"] for x in rows)
        exp = rows[0]["expected"]
        match = "YES" if tally.get(exp, 0) == len(rows) else "PARTLY" if tally.get(exp, 0) else "NO"
        print(f"{true:5} {claim:8} {rel:8} {'on' if lst else 'off':5} {dict(tally)!s:22} {exp:8} {match}")

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "review_levels.json").write_text(json.dumps(
            {"model": getattr(llm, "model", None), "args": vars(args), "results": results},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved to {out / 'review_levels.json'}")


if __name__ == "__main__":
    main()
