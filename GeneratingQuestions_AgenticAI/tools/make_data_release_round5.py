# damida - 2026-12-01 - edit: survey4 field banked_final (was the S3 bank) renamed banked_s3; banked_final = final bank (S4)
# damida - 2026-11-30 - new: data release of the Round 5 paper (paper_r5/): items of the five newer generators, and the anonymised
# native-speaker ratings of Survey 4. Adds files to data_release/ and does NOT rebuild the Round 1-4 files (tools/make_data_release.py
# deletes data_release/ and would drop the script fixes of tools/fix_script_release.py).
"""
    python3 tools/make_data_release_round5.py      # -> data_release/round5.jsonl, data_release/survey4_ratings.jsonl

round5.jsonl: one line per written item of the five Round 5 runs (*_schema_v6), same fields as round4.jsonl, plus
  in_estimates  false for the 80 screening-pilot items per model, which the paper leaves out of every estimate
  banked_final  revised rules + reviewer (item2) + solver + language checks, as in Round 4; null for pilot items (not computed)
The Round 5 reference (Qwen3.8-27B) is round4.jsonl. Templates: those of Round 4 (data_release/templates/).
survey4_ratings.jsonl: one line per rated item: source item (run, template, idx), model, group, claimed level, the rater's answer, number
of correct options and level, and the scored fields. No timestamps, self-descriptions or comments (nothing that could identify a rater).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import make_data_release as R  # noqa: E402

SLUGS = {"gemma4_31b": "Gemma 4 31B", "muse_glimmer_30b": "Muse Glimmer 30B", "granite4.2_8b": "Granite 4.2 8B",
         "deepseek_v4.1_flash": "DeepSeek V4.1 Flash", "motif3": "Motif-3"}
SURVEY = ROOT.parent / "paper_r5/survey4"


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    R.MODELS.update({f"{s}_schema_v6": m for s, m in SLUGS.items()})
    rows = json.loads((ROOT / "exp/check/v6_rows.json").read_text())
    final = {tuple(r["k"]) for r in rows if r.get("final")}
    in_est = {tuple(r["k"]) for r in rows}
    out, counts = [], {}
    for slug in SLUGS:
        run = f"exp/fmt/{slug}_schema_v6"
        tmp = f"_tmp_round5_{slug}"
        n = R.write_round(tmp, [run], f"exp/check/solver_haiku_v6_{slug}/results.jsonl",
                          [f"exp/validate/reviewer_gemma3_12b_item2_v6_{slug}/results.jsonl"],
                          f"exp/judge/judge_sonnet55_blind_v6_{slug}/results.jsonl", {}, {"banked_final": final})
        p = R.OUT / f"{tmp}.jsonl"
        for rec in jl(p):
            k = (rec["run"], rec["template"], rec["idx"])
            rec["round"] = "round5"
            rec["in_estimates"] = k in in_est
            if not rec["in_estimates"]:
                rec["banked_final"] = None
            out.append(rec)
        p.unlink()
        counts[SLUGS[slug]] = n
    with open(R.OUT / "round5.jsonl", "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # Survey 4, anonymised
    key = json.loads((SURVEY / "PRIVATE_answer_key.json").read_text(encoding="utf-8"))
    res = {r["id"]: r for r in json.loads((SURVEY / "PRIVATE_results.json").read_text(encoding="utf-8"))["per_item"]}
    fin = {(r["run"], r["template"], str(r["idx"])): r["banked_final"] for r in out}
    with open(R.OUT / "survey4_ratings.jsonl", "w", encoding="utf-8") as f:
        for iid, k in key.items():
            r = res.get(iid)
            f.write(json.dumps({"survey_item": iid, "set": k["set"], "run": k["run"], "template": k["template"], "idx": k["idx"],
                                "model": k["model"], "group": k["group"], "claimed_level": k["claimed_level"], "banked_s3": k["banked"],
                                "banked_final": bool(fin[(k["run"], k["template"], str(k["idx"]))]),
                                "key_shown": k["key_shown"], "rater_answer": r and r["answer"], "rater_exactly_one_correct": r and r["one"],
                                "rater_level": r and r["rlevel"], "human_content_valid": r and r["content_valid"],
                                "human_valid": r and r["valid"], "judge_content_valid": r and r["judge_cv"]}, ensure_ascii=False) + "\n")
    print(counts, "items:", len(out), "in estimates:", sum(r["in_estimates"] for r in out), "banked_final:",
          sum(bool(r["banked_final"]) for r in out), "survey items:", len(key))


if __name__ == "__main__":
    main()
