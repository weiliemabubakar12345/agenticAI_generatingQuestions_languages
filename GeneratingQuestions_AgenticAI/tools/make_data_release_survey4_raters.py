# damida - 2026-12-01 - new: Survey 4 release update. (1) survey4_ratings.jsonl: the field that was called banked_final held the bank
# BEFORE the language gate (stage S3); it is renamed banked_s3, and banked_final now holds the final bank (S4) from round5.jsonl.
# (2) survey4_ratings_all_raters.jsonl: one line per item and rater (rater 1 = primary rater, the first complete response of a set;
# raters 2-3 = the later complete responses of the same form). Anonymised: no timestamps, self-descriptions or comments.
"""
    python3 tools/make_data_release_survey4_raters.py --responses ../paper_r5/survey4/PRIVATE_responses_20261201_3raters.xlsx
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import score_survey_round2 as S  # noqa: E402

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--responses", type=Path, required=True); a = ap.parse_args()
    D = ROOT / "data_release"
    key = json.loads((ROOT.parent / "paper_r5/survey4/PRIVATE_answer_key.json").read_text(encoding="utf-8"))
    final = {(r["run"], r["template"], str(r["idx"])): r["banked_final"] for r in map(json.loads, open(D / "round5.jsonl", encoding="utf-8"))}
    old = [json.loads(l) for l in open(D / "survey4_ratings.jsonl", encoding="utf-8") if l.strip()]
    if "banked_s3" not in old[0]:
        new = []
        for r in old:
            r2 = {}
            for k, v in r.items():
                if k == "banked_final":
                    r2["banked_s3"] = v
                    r2["banked_final"] = bool(final[(r["run"], r["template"], str(r["idx"]))])
                else:
                    r2[k] = v
            new.append(r2)
        (D / "survey4_ratings.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), encoding="utf-8")
    sets = S.parse(S.read_tables([a.responses]), key)
    lines = []
    for iid, k in key.items():
        for n, resp in enumerate(sets[k["set"]], 1):
            r = S.norm(resp["ratings"][iid], k)
            lines.append({"survey_item": iid, "set": k["set"], "rater": n, "run": k["run"], "template": k["template"], "idx": k["idx"],
                          "model": k["model"], "group": k["group"], "claimed_level": k["claimed_level"], "key_shown": k["key_shown"],
                          "rater_answer": r["answer"], "rater_exactly_one_correct": r["one"], "rater_level": r["rlevel"],
                          "human_content_valid": r["content_valid"], "human_valid": r["valid"], "judge_content_valid": S.judge_content(k)})
    (D / "survey4_ratings_all_raters.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8")
    print(len(lines), "rater lines;", sum(1 for r in lines if r["rater"] == 1), "primary")

if __name__ == "__main__":
    main()
