# damida - 2026-11-17 - new: which judge and reviewer results the paper tables are computed from
"""
EVAL_SET=blind (default): judge = Claude Sonnet 5.5 without the key (tools/judge_blind.py), reviewer = gemma3:12b with the
key-blind item prompt. EVAL_SET=original: the first analysis, judge and reviewer gpt-4.1-mini with the key shown.
The backup of the tables of the original set is in exp/backup_tables_original_judge_20261117.
Run folders of the converted Traditional-Chinese banks (*_zht_from_zhs) are covered by the *_zhtconv result files.
"""
import os

SETS = {
    "original": {"val": ["exp/validate/reviewer_gpt41mini/results.jsonl", "exp/validate/reviewer_gpt41mini_zhtconv/results.jsonl"],
                 "judge": ["exp/judge/judge_gpt41mini/results.jsonl", "exp/judge/judge_gpt41mini_zhtconv/results.jsonl"]},
    "blind": {"val": ["exp/validate/reviewer_gemma3_12b_item/results.jsonl",
                      "exp/validate/reviewer_gemma3_12b_item_zhtconv/results.jsonl"],
              "judge": ["exp/judge/judge_sonnet55_blind/results.jsonl"]},
}
# damida - 2026-11-18 - ROUND=2 (default): generation with the fixed templates + Chinese vocabulary hint (exp/fmt/*_v2); ROUND=1: first runs
ROUND = os.environ.get("ROUND", "3")
if ROUND in ("2", "3"):       # 3 = final run: round 2 for en/ja/ko, round 2b (Chinese without the vocabulary hint) for zhs/zht
    _sfx = "v" + ROUND
    SETS["blind"] = {"val": [f"exp/validate/reviewer_gemma3_12b_item_{_sfx}/results.jsonl",
                             f"exp/validate/reviewer_gemma3_12b_item_{_sfx}_zhtconv/results.jsonl"],
                     "judge": [f"exp/judge/judge_sonnet55_blind_{_sfx}/results.jsonl"]}
    _D = {"Qwen2.5-7B": f"qwen2.5_7b_schema_{_sfx}", "Llama-3.1-8B": f"llama3.1_8b_schema_{_sfx}",
          "Granite-3.3-8B": f"granite3.3_8b_schema_{_sfx}", "Aya-Expanse-8B": f"aya-expanse_8b_schema_{_sfx}"}
    CHECKS = f"exp/check/solver_haiku_{_sfx}/results.jsonl"
else:
    _D = {"Qwen2.5-7B": "qwen2.5_7b_schema", "Llama-3.1-8B": "llama3.1_8b_schema_primary",
          "Granite-3.3-8B": "granite3.3_8b_schema", "Aya-Expanse-8B": "aya-expanse_8b_schema"}
    CHECKS = "exp/check/solver_haiku_bank/results.jsonl"
RUNS = [(m, "exp/fmt/" + d) for m, d in _D.items()]
CONV = {m: "exp/fmt/" + d + "_zht_from_zhs" for m, d in _D.items()}
SET = os.environ.get("EVAL_SET", "blind")
VAL, JUDGE = SETS[SET]["val"], SETS[SET]["judge"]
