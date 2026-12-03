#!/bin/bash
# damida - 2026-11-24 - new: run v5 (user approved 2026-11-24): Qwen3.8-27B (OpenRouter, provider ModelRun, thinking off) on all 40 templates
# (en, ja, ko, zhs, zht x L1-L4 x listening/reading), 20 items per template, revised templates of loc/prompts_v5 where they exist
# (GENQ_PROMPTS_OVERRIDE), same settings otherwise (schema mode, temperature 0.7, no vocabulary hint). Then: repairs (tools/v5_repair.py),
# rules v2 + solver v1 (claude-haiku-5.5), reviewer gemma-3-12b prompt item2 and blind level (OpenRouter, provider DeepInfra; blind level
# is recorded, not used as a gate), key-blind judge (claude-sonnet-5.5, one by one), language judge and report (tools/v5_report.py).
# Claude runs through OpenRouter (tools/via_openrouter_claude.sh) while the Anthropic API limit holds (until 2026-12-01).
# Resumable: every step skips finished work.  caffeinate -i bash tools/run_v5.sh
set -u
cd "$(dirname "$0")/.."
PY=../.venv_lex/bin/python
PYGEN=../.venv_genq/bin/python
RUN=exp/fmt/qwen3.8_27b_schema_v5
LOG=exp/logs/round4/run_v5.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
OR_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d '"'"'")
export GENQ_PROMPTS_OVERRIDE=loc/prompts_v5
unset GENQ_VOCAB_HINT

T=""
for l in en ja ko zhs zht; do for v in 1 2 3 4; do for s in listening reading; do T="$T ${l}_l${v}_${s}"; done; done; done

log "=== 1 generation (qwen/qwen3.8-27b, 20 per template)"
OPENROUTER_API_KEY="$OR_KEY" ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=ModelRun OPENROUTER_REASONING=0 PROVIDER=openrouter PYTHON=$PYGEN \
  bash tools/run_format_subset.sh qwen/qwen3.8-27b schema 20 $RUN $T >> $LOG 2>&1 || { log "generation stopped"; exit 1; }
printf 'loc/prompts_v5 (override) + loc/prompts' > $RUN/TEMPLATES.txt

log "=== 2 repairs (fill_shared_blanks, strip_option_labels)"
$PY -W ignore -B tools/v5_repair.py $RUN >> $LOG 2>&1 || { log "repair failed"; exit 1; }

log "=== 3 parallel: judge | reviewer + blind level | rules + solver"
( bash tools/via_openrouter_claude.sh $PY -W ignore -B tools/judge_blind.py --model anthropic/claude-sonnet-5.5 --out exp/judge/judge_sonnet55_blind_v5 \
    --sync 2000 $RUN >> exp/logs/round4/run_v5_judge.log 2>&1 && log "judge done" || log "judge FAILED" ) &
( OPENROUTER_API_KEY="$OR_KEY" ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=DeepInfra $PYGEN -W ignore -B tools/validate_existing.py \
    --reviewer-model google/gemma-3-12b-it --provider openrouter --temperature 0.7 --reviewer-prompt item2 \
    --out exp/validate/reviewer_gemma3_12b_item2_v5 $RUN >> exp/logs/round4/run_v5_reviewer.log 2>&1 \
  && OPENROUTER_API_KEY="$OR_KEY" ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=DeepInfra $PYGEN -W ignore -B tools/level_blind_existing.py \
    --reviewer-model google/gemma-3-12b-it --provider openrouter --temperature 0.7 --levels 34 \
    --out exp/validate/level_blind_gemma3_12b_v5 $RUN >> exp/logs/round4/run_v5_reviewer.log 2>&1 && log "reviewer + blind done" || log "reviewer FAILED" ) &
( bash tools/via_openrouter_claude.sh $PY -W ignore -B tools/check_bank.py --v2 --solve-all --out exp/check/solver_haiku_v5 \
    --solver-model anthropic/claude-haiku-5.5 --solver-provider anthropic --max-usd 15 --workers 6 $RUN >> exp/logs/round4/run_v5_solver.log 2>&1 \
  && log "solver done" || log "solver FAILED" ) &
wait

log "=== 4 language judge + report"
bash tools/via_openrouter_claude.sh $PY -W ignore -B tools/v5_report.py >> $LOG 2>&1 || { log "report failed"; exit 1; }
log "=== V5 DONE: exp/check/v5_report.md"
