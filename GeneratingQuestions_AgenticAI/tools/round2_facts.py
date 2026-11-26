# damida - 2026-11-18 - new: counts quoted in the text of the paper that no table gives (held items, code-gate flags, reviewer
# precision, copy of the stimulus). Same item set as the paper tables (main runs, one Chinese script per model).
"""
    ROUND=2 ../.venv_genq/bin/python tools/round2_facts.py [--zh-pick exp/tables/zh_pick.json]
    ROUND=1 ../.venv_genq/bin/python tools/round2_facts.py --zh-pick exp/backup_round1_20261118/tables/zh_pick.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import evalsrc  # noqa: E402
import analyze_items  # noqa: E402
import param_table as P  # noqa: E402
from result_index import load_indexed  # noqa: E402
from schemas.items_schemas import AssessmentItem  # noqa: E402
from validator import vocab  # noqa: E402

CODE_BAD = ("above_level", "below_level", "reading_mismatch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zh-pick", type=Path, default=ROOT / "exp/tables/zh_pick.json")
    args = ap.parse_args()
    pick = json.loads(args.zh_pick.read_text())
    runs = [(m, ROOT / p) for m, p in evalsrc.RUNS]
    dirs = {p.name: p for _, p in runs}
    val = load_indexed(ROOT / evalsrc.VAL[0], dirs)
    judge = load_indexed(ROOT / evalsrc.JUDGE[0], dirs)
    extra = {(r["run"], r["template"], r["idx"]): r
             for r in map(json.loads, (ROOT / evalsrc.CHECKS).read_text(encoding="utf-8").splitlines()) if r}
    tot = collections.Counter()
    for m, run in runs:
        c = collections.Counter()
        for d in sorted(p for p in run.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            lang, lv, sec = d.name.split("_")
            if lang in ("zhs", "zht") and lang != pick[run.name]:
                continue
            level = int(lv[1:])
            examples = analyze_items.collect_template_examples(P.prompts_of(run), lang, level)
            f = d / f"{lang}_items.json"
            if not f.exists():
                continue
            for _, raw in analyze_items.load_raw_items(d):
                r = analyze_items.evaluate_item(raw, level, examples)
                c["raw"] += 1
                c["leak"] += r["leaked"]
                c["stim_copied"] += bool(analyze_items.get_stimulus_text(raw) in r["leaked_values"])
            for idx, raw in enumerate(json.loads(f.read_text(encoding="utf-8"))["items"]):
                key = (run.name, d.name, idx)
                v, j, e = val[key], judge[key], extra[key]
                facts = vocab.item_facts(AssessmentItem(**raw), lang, level)
                flag = vocab.flag(facts) if facts.get("available") else "unavailable"
                c["items"] += 1
                invalid_content = j.get("grounded") is False or j.get("single_answer") is False
                c["invalid_content"] += invalid_content
                rej = v["verdict"] == "reject"
                c["rev_reject"] += rej
                c["rev_reject_invalid"] += rej and invalid_content
                c["rev_reject_own_answer_differs"] += rej and v.get("my_answer") not in (None, "", "NONE") and False
                if flag in CODE_BAD:
                    c["gate_flagged"] += 1
                    c["gate_flagged_rev_reject"] += rej
                if v["verdict"] == "accept" and v.get("needs_review"):
                    c["held_reviewer_vs_gate"] += 1
                    if flag in CODE_BAD:
                        c["held_gate_flag"] += 1
                if rej:
                    c["discarded_reviewer"] += 1
                elif v.get("needs_review"):
                    c["held_gate_conflict"] += 1
                elif e["rules"] == "reject":
                    c["discarded_rule"] += 1
                elif e["rules"] == "hold":
                    c["held_rule"] += 1
                elif e.get("solver_verdict") != "pass":
                    c["held_solver"] += 1
                else:
                    c["kept"] += 1
        print(m, dict(c))
        tot.update(c)
    print("TOTAL", dict(tot))
    n = tot["items"]
    print(f"kept {tot['kept']} ({100 * tot['kept'] / n:.1f}%), held {tot['held_rule'] + tot['held_solver'] + tot['held_gate_conflict']} "
          f"(rule {tot['held_rule']}, solver {tot['held_solver']}, gate {tot['held_gate_conflict']}), discarded rev {tot['discarded_reviewer']} rule {tot['discarded_rule']}")
    print(f"reviewer rejections invalid by content: {100 * tot['rev_reject_invalid'] / tot['rev_reject']:.1f}% of {tot['rev_reject']}; "
          f"share of content-invalid items rejected: {100 * tot['rev_reject_invalid'] / tot['invalid_content']:.1f}% of {tot['invalid_content']}")


main()
