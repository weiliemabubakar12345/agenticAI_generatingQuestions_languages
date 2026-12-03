#!/bin/bash
# damida - 2026-11-30 - new: run v6r2 = replication of Round 5 (paper_r5/PLAN_round5.md addendum 2026-11-30), copy of tools/run_v6.sh with run tag v6r2;
# GENQ_MAX_TOKENS only in the generation step (set by the caller for Granite). Original header:
# damida - 2026-11-27 - new: run v6 (= paper Round 5): five further open-weight generators on the 40 templates of run v5, same protocol as
# tools/run_v5.sh (schema mode, temperature 0.7, 20 items per template, revised templates of loc/prompts_v5, no vocabulary hint, repairs of
# tools/v5_repair.py, reviewer gemma-3-12b-it prompt item2 + blind level on DeepInfra). Claude steps (solver, judge) run per model, one model
# at a time, in tools/run_v6_claude.sh (OpenRouter rate limits); report: tools/v6_report.py.
#   caffeinate -i bash tools/run_v6.sh <openrouter model id> <run slug> <provider> <reasoning: 0|low>
# Resumable: every step skips finished work.
set -u
cd "$(dirname "$0")/.."
MODEL=$1; SLUG=$2; PROV=$3; REAS=$4
PYGEN=../.venv_genq/bin/python
PY=../.venv_lex/bin/python
RUN=exp/fmt/${SLUG}_schema_v6r2
LOG=exp/logs/round5r2/run_v6r2_${SLUG}.log; mkdir -p exp/logs/round5r2
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
OR_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d '"'"'")
export GENQ_PROMPTS_OVERRIDE=loc/prompts_v5
unset GENQ_VOCAB_HINT

T=""
for l in en ja ko zhs zht; do for v in 1 2 3 4; do for s in listening reading; do T="$T ${l}_l${v}_${s}"; done; done; done

log "=== 1 generation ($MODEL via $PROV, reasoning $REAS, 20 per template)"
OPENROUTER_API_KEY="$OR_KEY" ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=$PROV OPENROUTER_REASONING=$REAS PROVIDER=openrouter PYTHON=$PYGEN \
  bash tools/run_format_subset.sh $MODEL schema 20 $RUN $T >> $LOG 2>&1 || { log "generation stopped"; exit 1; }
printf 'loc/prompts_v5 (override) + loc/prompts; %s via %s, reasoning %s' "$MODEL" "$PROV" "$REAS" > $RUN/TEMPLATES.txt

log "=== 2 repairs (fill_shared_blanks, strip_option_labels, speaker labels)"
$PY -W ignore -B tools/v5_repair.py $RUN >> $LOG 2>&1 || { log "repair failed"; exit 1; }
touch $RUN/.repaired

GMT_SAVED=${GENQ_MAX_TOKENS:-}; unset GENQ_MAX_TOKENS
log "=== 3 reviewer gemma-3-12b item2 + blind level (DeepInfra)"
OPENROUTER_API_KEY="$OR_KEY" ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=DeepInfra $PYGEN -W ignore -B tools/validate_existing.py \
    --reviewer-model google/gemma-3-12b-it --provider openrouter --temperature 0.7 --reviewer-prompt item2 \
    --out exp/validate/reviewer_gemma3_12b_item2_v6r2_${SLUG} $RUN >> $LOG 2>&1 || { log "reviewer FAILED"; exit 1; }
OPENROUTER_API_KEY="$OR_KEY" ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=DeepInfra $PYGEN -W ignore -B tools/level_blind_existing.py \
    --reviewer-model google/gemma-3-12b-it --provider openrouter --temperature 0.7 --levels 34 \
    --out exp/validate/level_blind_gemma3_12b_v6r2_${SLUG} $RUN >> $LOG 2>&1 || { log "blind level FAILED"; exit 1; }
touch $RUN/.gen_review_done
log "=== V6R2 $SLUG generation + reviewer DONE"
