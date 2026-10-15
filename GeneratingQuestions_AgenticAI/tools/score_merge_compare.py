"""
Score the three merge sweeps (TOCFL only / merged-easier / merged-harder) against BOTH truths.

    python tools/score_merge_compare.py

Reads exp/sweep_merge_{tocfl,easy,hard}/gemma4_12b.json and exp/groundtruth/zh_items_conflict.json.
The same LLM verdicts are scored twice: against the TOCFL level (tocfl_level) and against the HSK-based project level
(hsk_project_level). zh bands do not overlap, so a claim is correct only when it equals the item's project level.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ITEMS = {d["id"]: d for d in json.loads((ROOT / "exp/groundtruth/zh_items_conflict.json").read_text(encoding="utf-8"))["items"]}
RUNS = [("TOCFL only", "tocfl"), ("merged: easier level", "easy"), ("merged: harder level", "hard")]
TRUTH = {"TOCFL truth": lambda d: int(d["true_level"]), "HSK truth": lambda d: int(d["hsk_project_level"])}


def score(rows, truth):
    wrong = [r for r in rows if r["claimed"] != truth(ITEMS[r["item"]]) and r["verdict"] != "error"]
    right = [r for r in rows if r["claimed"] == truth(ITEMS[r["item"]]) and r["verdict"] != "error"]
    code = [r for r in rows if r["vocab_flag"] in ("ok", "above_level", "below_level")]
    code_ok = sum((r["vocab_flag"] == "ok") == (r["claimed"] == truth(ITEMS[r["item"]])) for r in code)
    return {"wrong_rejected": sum(r["verdict"] == "reject" for r in wrong), "wrong_n": len(wrong),
            "right_accepted": sum(r["verdict"] == "accept" for r in right), "right_n": len(right),
            "code_right": code_ok, "code_n": len(code), "abstain": len(rows) - len(code)}


def main():
    out = []
    print(f"{'list':24} {'truth':12} wrong rejected | correct accepted | code right/decided (abstain)")
    for name, tag in RUNS:
        p = ROOT / f"exp/sweep_merge_{tag}/gemma4_12b.json"
        if not p.exists():
            print(f"{name:24} MISSING {p}")
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
        for tname, truth in TRUTH.items():
            s = score(rows, truth)
            out.append({"list": name, "truth": tname, **s})
            print(f"{name:24} {tname:12} {s['wrong_rejected']:>3}/{s['wrong_n']:<3}        | {s['right_accepted']:>3}/{s['right_n']:<3}          | "
                  f"{s['code_right']}/{s['code_n']} ({s['abstain']})")
    (ROOT / "exp/sweep_merge_scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved exp/sweep_merge_scores.json")


if __name__ == "__main__":
    sys.exit(main())
