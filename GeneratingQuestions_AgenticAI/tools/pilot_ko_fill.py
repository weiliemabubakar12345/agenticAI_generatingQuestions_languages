# damida - 2026-11-24 - edit: --src/--dst/--repair
# damida - 2026-11-24 - new: Korean part of the Qwen3.8 pilot again with fill_shared_blanks() (run qwen3.8_27b_schema_p1r)
"""
    ../.venv_lex/bin/python -W ignore -B tools/pilot_ko_fill.py                                     # p1 -> p1r (fill_shared_blanks)
    (2026-11-24 a second repair, drop_revealed_reply -> run p1s, was tried and removed: the four Korean L1 "choose the reply" items it changed
    became unanswerable, because their distractors were also fitting replies; their p1s results are kept as a record.)

Copies the eight Korean templates of exp/fmt/qwen3.8_27b_schema_p1, applies validator.item_checks.fill_shared_blanks() per template, and
copies the results of every evaluation step (rules+solver, reviewer, blind level, key-blind judge, language judge) of the items that did
NOT change into the p1r result files, run name renamed. The tools then evaluate only the changed items (they skip what is already there),
so the comparison p1 vs p1r differs only where the fill changed the text.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from validator.item_checks import fill_shared_blanks  # noqa: E402

STEP_DIRS = ["exp/check/solver_haiku_{}", "exp/validate/reviewer_gemma3_12b_item2_{}", "exp/validate/level_blind_gemma3_12b_{}",
             "exp/judge/judge_sonnet55_blind_{}", "exp/judge/language_sonnet55_{}"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="p1")
    ap.add_argument("--dst", default="p1r")
    ap.add_argument("--repair", choices=["fill"], default="fill", help="fill = fill_shared_blanks")
    a = ap.parse_args()
    SRC, DST = f"qwen3.8_27b_schema_{a.src}", f"qwen3.8_27b_schema_{a.dst}"
    STEPS = {d.format(a.src): d.format(a.dst) for d in STEP_DIRS}
    src, dst = ROOT / "exp/fmt" / SRC, ROOT / "exp/fmt" / DST
    if dst.exists():
        raise SystemExit(f"{dst} exists; delete it to rebuild")
    dst.mkdir(parents=True)
    (dst / "TEMPLATES.txt").write_text((src / "TEMPLATES.txt").read_text())
    changed = set()
    for d in sorted(p for p in src.iterdir() if p.is_dir() and p.name.startswith("ko_")):
        (dst / d.name).mkdir()
        data = json.loads((d / "ko_items.json").read_text(encoding="utf-8"))
        items = data["items"] if isinstance(data, dict) else data
        before = [it["text"] for it in items]
        n = fill_shared_blanks(items)
        changed |= {(d.name, i) for i, it in enumerate(items) if it["text"] != before[i]}
        (dst / d.name / "ko_items.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.copy(d / "format_log.jsonl", dst / d.name / "format_log.jsonl")
        print(f"{d.name}: {len(items)} items, {n} filled")
    for a, b in STEPS.items():
        fa, fb = ROOT / a / "results.jsonl", ROOT / b / "results.jsonl"
        fb.parent.mkdir(parents=True, exist_ok=True)
        keep = []
        for line in fa.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["run"] == SRC and r["template"].startswith("ko_") and (r["template"], r["idx"]) not in changed:
                r["run"] = DST
                r["copied_from"] = SRC
                keep.append(json.dumps(r, ensure_ascii=False))
        fb.write_text("\n".join(keep) + "\n", encoding="utf-8")
        print(f"{b}: seeded {len(keep)} unchanged items")
    (ROOT / "exp/fmt" / DST / "CHANGED.json").write_text(json.dumps(sorted(changed)))
    print(f"changed items: {len(changed)}")


if __name__ == "__main__":
    main()
