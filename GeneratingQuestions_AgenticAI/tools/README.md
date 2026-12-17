# tools/ : what each script is for

Run from the project folder (`GeneratingQuestions_AgenticAI`), for example `../.venv_genq/bin/python tools/ablation.py`.
Two environments: `../.venv_genq` (generation, judges, tables) and `../.venv_lex` (tokenizers: spaCy, fugashi, kiwipiepy, jieba; needed by `validator/level_check.py`,
`lexical_profile.py`, `validator_compare.py`, `check_bank.py --v2`). Scripts that write into `exp/` never overwrite a result of another script.

## 1. Word lists and band checks
`fetch_vocab.py` (`fetch_vocab.py es` builds the Spanish list `data/vocab/es.csv` from ELELex), `build_zh_list.py`, `build_zh_tocfl.py` (build `data/vocab/`), `check_bands.py`, `check_vocab.py`, `check_item_vocab.py`, `sweep_bands.py`, `sweep_validators.py`

## 2. Generation runs and format adherence
`run_format_matrix.sh`, `run_format_subset.sh`, `score_format.py`, `probe_model.py`, `make_converted_run.py` (Chinese twin bank in the other script), `make_round3.py` (merge of the final data, round 3 = v3)

## 3. Validation and judging of saved items (no regeneration)
`validate_existing.py` (reviewer, prompts `item` / `item2`), `check_bank.py` (rule checks and blind solver; `--v2`, `--v3`, `--solve-all`), `level_blind_existing.py` (blind level guess, resumable),
`judge_blind.py`, `judge_claude.py`, `judge_items.py` (key-blind judge), `compare_judges.py`, `review_items.py`, `review_levels.py`, `check_heldout.py`, `replay_bank.py`

## 4. Validator revision (second and third round)
`validator_compare.py` (v1 / v2 / v2 + blind level on the same items, cluster bootstrap), `train_level_model.py` (exploratory level model, trained on v3 only),
`latex_validator_table.py` (the table of the paper from the compare files)

## 5. Repair loop (additional experiment)
`repair_items.py`, `repair_eval.py`, `repair_compare.py`, `repair_compare_full.py`, `repair_selective.py` (exploratory), `run_repair_server.sh`, `repair_poll_mac.sh`

## 6. Statistics, tables and figures of the paper
`evalsrc.py` (data sources; `ROUND`), `result_index.py`, `bootstrap_stats.py`, `stats_tables.py`, `ablation.py`, `compare_models.py`, `analyze_items.py`, `param_table.py`, `judge_tables.py`,
`rounds_table.py`, `hint_table.py`, `zh_scripts_table.py`, `lexical_profile.py`, `lexical_table.py`, `round2_facts.py`, `paper_numbers_by_judge.py`, `latex_tables.py`, `latex_tables_revision.py`,
`paper_figures.py`, `draw_flowchart_main.py` (Figure 1 of the paper: as built + revised validator + planned human steps, matches Algorithm 1), `draw_flowchart.py` (older as-built figure, 2026-11-17), `draw_flowchart_human_loop.py` (intermediate figure with the human steps, no longer in the paper)

## 7. Human evaluation
`make_gform.py` + `score_gform.py` (round-1 questionnaire), `make_survey_sheet.py` (survey sheet for native speakers/experts: 12 validator-passed items per language from the bank of the paper's validator; needs `validator_compare.py --tag v4 --dump-bank exp/check/bank_v4_variants.json`; output `paper_draft/survey/`), `make_survey_forms.py` (Apps Script for ONE Google Form from the CSVs; page 1 branches to the language), `judge_language.py` (language-quality judge: typos, foreign words, cut-off text; text only, no key) + `language_eval.py` (effect of `--language-rules` on the v4 banks; output `exp/check/language_eval_v4.md`, `--rules 2` for the rules of 2026-11-23) + `language_gate_eval.py` (rules + language judge as a hold, before/after table and survey faults; `exp/check/language_gate_v4.md`), `score_survey.py` (scores returned responses; analysis declared in `paper_draft/survey/README.md`)

## 8. Server and monitoring scripts (NTUST server, Mac poller)
`run_round2_server.sh`, `run_round3_server.sh`, `run_v4_server.sh`, `run_v4_review2_server.sh`, `run_blind_level_server.sh`, `supervise_v4.sh`, `supervise_review2.sh`, `v4_poll_mac.sh`, `v4_supervise_mac.sh`, `v4_monitor_mac.sh`,
`run_hsk_gt.bat`, `run_merge_compare.bat`, `run_newbands.bat`, `score_merge_compare.py` (Windows runs of the first round)

Data naming: `exp/fmt/<model>_schema[_v2|_v3|_v4]`: first round, second round, final round (v3 = round 2 EN/JA/KO + Chinese without hint), third run (v4, fresh generation used as the held-out test).

## 9. Round 4: a larger generator (run v5, Qwen3.8-27B)
`run_qwen38_pilot.sh`, `pilot_compare.py`, `pilot_ko_fill.py` (Pilot B), `run_v5.sh` (generation + validator + judge), `v5_repair.py` (formatting repairs,
also used in Round 5), `v5_report.py`, `v5_bootstrap.py`, `via_openrouter_claude.sh` (Claude through OpenRouter), `solver_keys_paced.py`

## 10. Round 5: five newer generators (run v6) and the generator paper (`paper_r5/`)
`run_v6.sh` (generation, repairs, reviewer per model), `v6_granite_parallel.sh` + `run_v6_granite_reviewer.sh` (Granite finished in parallel workers; reviewer rerun),
`v6_keys.py` (shuffled judge order), `v6_pilot_keys.py` + `run_v6_pilot.sh` + `v6_pilot_report.py` (screening pilot), `run_v6_claude.sh` (judge and solver),
`v6_status.sh` (progress and spend), `v6_report.py` (main report, pilot left out), `v6_bootstrap.py` (inference vs Qwen3.8-27B), `v6_mapping.py`
(maps per language x level, confusion matrices, figures), `v6_template_copy.py` (copies of template examples), `make_data_release_round5.py`
(data_release/round5.jsonl, survey4_ratings.jsonl). Survey 4: `make_survey_round5.py`, `score_survey_round5.py` (Survey 3: `make_survey_round2.py`,
`score_survey_round2.py`). Logs of Rounds 4 and 5: `exp/logs/round4/`, `exp/logs/round5/`.

Data release of the pipeline paper: `make_data_release.py` (Rounds 1-4; deletes and rebuilds data_release/, so run `fix_script_release.py` after it and then
`make_data_release_round5.py`).
