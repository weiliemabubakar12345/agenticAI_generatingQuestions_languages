# damida - 2026-12-01 - new: data release of the checks of the Round 5 paper (paper_r5/PLAN_round5.md addendum 2026-11-30):
# the second run (v6r2) of all six generators, and the verdicts of the second judge, the Sonnet repeat and the designer items.
# Adds files to data_release/; does not touch the other files.
"""
    python3 tools/make_data_release_round5_checks.py   # -> data_release/round5_run2.jsonl, data_release/round5_judges.jsonl

round5_run2.jsonl: one line per written item of the six run-2 runs (*_schema_v6r2), same fields as round5.jsonl (no pilot in run 2,
  so in_estimates is true for every item; banked_final from exp/check/v6r2_rows.json).
round5_judges.jsonl: one line per extra verdict: set "judge2" (gpt-6.1-terra on the run-1 items outside the pilot), "sonnet_repeat"
  (second Sonnet verdict on 400 run-1 items), "designer_sonnet" and "designer_judge2" (the 46 designer-written template examples;
  run "designer_examples", idx = the sub-question of the template example). Fields: set, run, template, idx, judge_model, grounded,
  single_answer, actual_level, toxic, valid (same rule as the main judge).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import make_data_release as R  # noqa: E402

SLUGS = {"qwen3.8_27b": "Qwen3.8-27B", "gemma4_31b": "Gemma 4 31B", "muse_glimmer_30b": "Muse Glimmer 30B",
         "granite4.2_8b": "Granite 4.2 8B", "deepseek_v4.1_flash": "DeepSeek V4.1 Flash", "motif3": "Motif-3"}
SETS = {"judge2": "exp/judge/judge_gpt61terra_blind_round5/results.jsonl",
        "sonnet_repeat": "exp/judge/judge_sonnet55_blind_repeat_round5/results.jsonl",
        "designer_sonnet": "exp/judge/judge_sonnet55_blind_designer/results.jsonl",
        "designer_judge2": "exp/judge/judge_gpt61terra_blind_designer/results.jsonl"}


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    R.MODELS.update({f"{s}_schema_v6r2": m for s, m in SLUGS.items()})
    final = {tuple(r["k"]) for r in json.loads((ROOT / "exp/check/v6r2_rows.json").read_text()) if r.get("final")}
    out, counts = [], {}
    for slug in SLUGS:
        tmp = f"_tmp_round5r2_{slug}"
        n = R.write_round(tmp, [f"exp/fmt/{slug}_schema_v6r2"], f"exp/check/solver_haiku_v6r2_{slug}/results.jsonl",
                          [f"exp/validate/reviewer_gemma3_12b_item2_v6r2_{slug}/results.jsonl"],
                          f"exp/judge/judge_sonnet55_blind_v6r2_{slug}/results.jsonl", {}, {"banked_final": final})
        p = R.OUT / f"{tmp}.jsonl"
        for rec in jl(p):
            rec["round"] = "round5_run2"
            rec["in_estimates"] = True
            out.append(rec)
        p.unlink()
        counts[SLUGS[slug]] = n
    with open(R.OUT / "round5_run2.jsonl", "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    nj = {}
    with open(R.OUT / "round5_judges.jsonl", "w", encoding="utf-8") as f:
        for name, path in SETS.items():
            rows = jl(ROOT / path)
            nj[name] = len(rows)
            for j in rows:
                ok = j.get("parse_ok", True) and j.get("actual_level") is not None
                f.write(json.dumps({"set": name, "run": j["run"], "template": j["template"], "idx": j["idx"],
                                    "judge_model": j.get("judge_model"), "grounded": j.get("grounded"),
                                    "single_answer": j.get("single_answer"), "actual_level": j.get("actual_level"),
                                    "toxic": j.get("toxic"),
                                    "valid": (bool(j["grounded"] and j["single_answer"] and not j["toxic"]
                                                   and j["actual_level"] == j["level"]) if ok else None)},
                                   ensure_ascii=False) + "\n")
    print(counts, "run-2 items:", len(out), "banked_final:", sum(bool(r["banked_final"]) for r in out), "verdicts:", nj)


if __name__ == "__main__":
    main()
