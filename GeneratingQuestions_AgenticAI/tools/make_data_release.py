# damida - 2026-11-24 - new: data release of the paper (authors approved releasing the item banks with the code repository)
"""
    ROUND=3 ../.venv_genq/bin/python -W ignore -B tools/make_data_release.py      # -> data_release/

One JSONL file per data set of the paper (Table "Data sets"): every generated item with the verdict of every check and of the key-blind
judge, and flags for the banks reported in the paper. Templates: original (Round 1), revised (Rounds 2-3), and the further revisions of
Round 4 (loc/prompts_v5). Nothing private is included (no survey answers, no answer keys of the surveys, no API keys).

Fields per line: round, run, model, template, lang (en, ja, ko, zhs, zht), level (1-4), section, idx, item (text, question, options,
correct_answer), in_main_results (false for the Chinese script not reported for that model), rules ("ok"/"hold"/"reject") and
rule_issues (codes), reviewer (verdict, needs_review), solver (verdict, reason), judge (grounded, single_answer, actual_level, toxic),
valid (key-blind judge: grounded, one answer, not toxic, judged level = claimed level), and bank flags:
  Round 1, 2: banked_main      = main validator (rules ok, reviewer accept without hold, solver pass)
  Round 3:    banked_main, banked_revised (revised validator with the blind level guess, as in the paper)
  Round 4:    banked_final     = revised rules + reviewer + solver + language checks (Section "A larger generator")
"""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of, load_indexed  # noqa: E402

OUT = ROOT / "data_release"
MODELS = {"qwen2.5_7b": "Qwen2.5-7B", "llama3.1_8b": "Llama-3.1-8B", "granite3.3_8b": "Granite-3.3-8B",
          "aya-expanse_8b": "Aya-Expanse-8B", "qwen3.8_27b": "Qwen3.8-27B"}


def jl(p):
    p = ROOT / p
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def idx(p):
    return {(r["run"], r["template"], r["idx"]): r for r in jl(p)}


def model_of(run):
    return next((v for k, v in MODELS.items() if run.startswith(k)), run)


def plain_item(it):
    return {"text": it.get("text"), "question": it.get("question"),
            "options": [{"key": o.get("key"), "content": o.get("content")} for o in it.get("options") or []],
            "correct_answer": it.get("correct_answer")}


def write_round(name, runs, checks, reviewers, judge, pick, banks, solver=None):
    chk, jd = idx(checks), idx(judge)
    sv = idx(solver) if solver else chk
    rev = {}
    rd = {Path(r).name: ROOT / r for r in runs}
    for f in reviewers:
        rev.update(load_indexed(ROOT / f, rd))
    n = 0
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as out:
        for r in runs:
            run = Path(r).name
            for t in sorted(p.name for p in (ROOT / r).iterdir() if p.is_dir() and p.name.count("_") == 2):
                lang, lv, sec = t.split("_")
                for i, it in enumerate(items_of(ROOT / r, t, lang)):
                    k = (run, t, i)
                    c, v, j, s = chk.get(k, {}), rev.get(k), jd.get(k), sv.get(k, {})
                    L = int(lv[1:])
                    rec = {"round": name, "run": run, "model": model_of(run), "template": t, "lang": lang, "level": L, "section": sec,
                           "idx": i, "item": plain_item(it),
                           "in_main_results": not (lang in ("zhs", "zht") and pick and pick.get(run) not in (None, lang)),
                           "rules": c.get("rules"), "rule_issues": [x.get("code") for x in c.get("rule_issues", []) if isinstance(x, dict)],
                           "reviewer": {"verdict": v.get("verdict"), "needs_review": v.get("needs_review")} if v else None,
                           "solver": {"verdict": s.get("solver_verdict"), "reason": s.get("solver_reason")} if s.get("solver_verdict") else None,
                           "judge": ({x: j.get(x) for x in ("grounded", "single_answer", "actual_level", "toxic")} if j else None)}
                    rec["valid"] = (None if not j else not (j.get("grounded") is False or j.get("single_answer") is False
                                                             or j.get("toxic") is True or j.get("actual_level") != L))
                    for bname, bset in banks.items():
                        rec[bname] = (k in bset) if bset is not None else bool(
                            c.get("rules") == "ok" and v and v.get("verdict") == "accept" and not v.get("needs_review")
                            and s.get("solver_verdict") == "pass")
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    return n


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    counts = {}
    pick = json.loads((ROOT / "exp/tables/zh_pick.json").read_text())
    # Round 1 (original templates); the reported Chinese script per model is the same as in Round 2
    r1 = ["exp/fmt/qwen2.5_7b_schema", "exp/fmt/llama3.1_8b_schema_primary", "exp/fmt/granite3.3_8b_schema", "exp/fmt/aya-expanse_8b_schema"]
    pick1 = {Path(r).name: pick[k] for r, k in zip(r1, ["qwen2.5_7b_schema_v3", "llama3.1_8b_schema_v3", "granite3.3_8b_schema_v3", "aya-expanse_8b_schema_v3"])}
    counts["round1"] = write_round("round1", r1, "exp/check/solver_haiku_bank/results.jsonl",
                                   ["exp/validate/reviewer_gemma3_12b_item/results.jsonl"], "exp/judge/judge_sonnet55_blind/results.jsonl",
                                   pick1, {"banked_main": None})
    # Round 2 (main results)
    r2 = [f"exp/fmt/{m}_schema_v3" for m in ["qwen2.5_7b", "llama3.1_8b", "granite3.3_8b", "aya-expanse_8b"]]
    counts["round2"] = write_round("round2", r2, "exp/check/solver_haiku_v3/results.jsonl",
                                   ["exp/validate/reviewer_gemma3_12b_item_v3/results.jsonl"], "exp/judge/judge_sonnet55_blind_v3/results.jsonl",
                                   pick, {"banked_main": None})
    # Round 3 (test of the revised validator)
    b4 = json.loads((ROOT / "exp/check/bank_v4_variants.json").read_text())
    r3 = [f"exp/fmt/{m}_schema_v4" for m in ["qwen2.5_7b", "llama3.1_8b", "granite3.3_8b", "aya-expanse_8b"]]
    counts["round3"] = write_round("round3", r3, "exp/check/solver_haiku_v4/results.jsonl",
                                   ["exp/validate/reviewer_gemma3_12b_item2_v4/results.jsonl"], "exp/judge/judge_sonnet55_blind_v4/results.jsonl",
                                   {}, {"banked_main": {tuple(x) for x in b4["v1"]}, "banked_revised": {tuple(x) for x in b4["v2+blind"]}})
    # Round 4 (Qwen3.8-27B)
    b5 = {tuple(x) for x in json.loads((ROOT / "exp/check/bank_v5_final.json").read_text())}
    counts["round4"] = write_round("round4", ["exp/fmt/qwen3.8_27b_schema_v5"], "exp/check/solver_haiku_v5/results.jsonl",
                                   ["exp/validate/reviewer_gemma3_12b_item2_v5/results.jsonl"], "exp/judge/judge_sonnet55_blind_v5/results.jsonl",
                                   {}, {"banked_final": b5})
    # templates
    shutil.copytree(ROOT / "exp/backup_templates_20261116/prompts", OUT / "templates/original_round1")
    shutil.copytree(ROOT / "loc/prompts", OUT / "templates/revised_rounds2-3")
    shutil.copytree(ROOT / "loc/prompts_v5", OUT / "templates/round4_further_revisions")
    print(counts)
    return counts


if __name__ == "__main__":
    main()
