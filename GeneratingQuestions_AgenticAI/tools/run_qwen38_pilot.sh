#!/bin/bash
# damida - 2026-11-23 - new: pilot of a larger generator, Qwen3.8-27B (OpenRouter, thinking off), on Korean, Japanese and Traditional Chinese,
# levels 1-4, both sections (24 templates x 10 items), with the same settings as run v4 (revised templates, no vocabulary hint, schema mode,
# temperature 0.7) and the same validator parts as the v2+blind bank (rules v2, reviewer gemma3:12b prompt item2, blind level guess for L3/L4,
# solver claude-haiku-5-5) plus the language rules and the language judge; key-blind Sonnet judge as in v4.
# Baseline: Qwen2.5-7B items of run v4 on the same templates (Qwen wrote Traditional Chinese in v4, so zht here too).
# Runs on the Mac (gemma3:12b in the local Ollama). Resumable: every step skips finished work.
#   bash tools/run_qwen38_pilot.sh            (needs OPENROUTER_API_KEY and ANTHROPIC_API_KEY in .env)
#   STEP=smoke bash tools/run_qwen38_pilot.sh (one template, 3 items, to check format and cost first)
set -u
cd "$(dirname "$0")/.."
PY=../.venv_lex/bin/python
PYGEN=../.venv_genq/bin/python   # main.py needs edge_tts (not in .venv_lex)
MODEL=qwen/qwen3.8-27b
RUN=exp/fmt/qwen3.8_27b_schema_p1
LOG=exp/logs/round4/pilot_qwen38.log
mkdir -p exp/logs/round4
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
set -a; . ./.env; set +a
unset GENQ_VOCAB_HINT
export OLLAMA_NUM_CTX=8192
export OPENROUTER_PROVIDER=${OPENROUTER_PROVIDER:-ModelRun}   # pinned for reproducibility (smoke test 2026-11-24 was served by ModelRun)

if [ "${STEP:-all}" = "smoke" ]; then
  log "smoke test: ko_l4_reading x 3"
  rm -rf exp/fmt/qwen3.8_27b_smoke
  OPENROUTER_REASONING=0 PROVIDER=openrouter PYTHON=$PYGEN bash tools/run_format_subset.sh $MODEL schema 3 exp/fmt/qwen3.8_27b_smoke ko_l4_reading 2>&1 | tee -a $LOG
  exit $?
fi

T=""
for l in ko ja zht; do for v in 1 2 3 4; do for s in listening reading; do T="$T ${l}_l${v}_${s}"; done; done; done

log "=== 1 generation ($MODEL)"
OPENROUTER_REASONING=0 PROVIDER=openrouter PYTHON=$PYGEN bash tools/run_format_subset.sh $MODEL schema 10 $RUN $T >> $LOG 2>&1 || { log "generation stopped (see $RUN/*.log)"; exit 1; }
printf 'loc/prompts' > $RUN/TEMPLATES.txt

BASE=exp/fmt/qwen2.5_7b_schema_v4
if [ ! -f exp/.pilot_p1_solver.done ]; then
  log "=== 2 rule checks v2 + solver (claude-haiku-5-5)"
  $PY -W ignore -B tools/check_bank.py --v2 --solve-all --out exp/check/solver_haiku_p1 --solver-model claude-haiku-5-5 --solver-provider anthropic \
      --max-usd 3 --workers 8 $RUN >> $LOG 2>&1 && touch exp/.pilot_p1_solver.done || { log "solver step failed"; exit 1; }
fi

# reviewer and blind level: gemma3:12b, the same model as the v4 reviewer (v4: the server's Ollama), so the Qwen2.5-7B baseline keeps its
# v4 reviewer and blind-level results. 2026-11-24: the Mac's Ollama started swapping (16 GB RAM; 100-250 s per item), so after 85 items the
# rest runs on google/gemma-3-12b-it through OpenRouter, provider pinned to DeepInfra (bf16): on 20 items it agreed 20/20 with the local
# gemma3:12b and gave no unreadable verdict. (OpenRouter's default routing went to NextBit int4 first: 31% unreadable verdicts and rate
# limits; those results are in exp/validate/ABANDONED_reviewer_gemma3_12b_openrouter_pilot_20261124 and are not used.)
unset OPENROUTER_REASONING
export OPENROUTER_PROVIDER=DeepInfra
log "=== 3 reviewer gemma-3-12b (OpenRouter/DeepInfra; first 85 items local Ollama), prompt item2, Qwen3.8 items"
$PYGEN -W ignore -B tools/validate_existing.py --reviewer-model google/gemma-3-12b-it --provider openrouter --temperature 0.7 --reviewer-prompt item2 \
    --out exp/validate/reviewer_gemma3_12b_item2_p1 $RUN >> $LOG 2>&1 || { log "reviewer step failed"; exit 1; }

log "=== 4 blind level guess, L3/L4 (gemma-3-12b, OpenRouter/DeepInfra), Qwen3.8 items"
$PYGEN -W ignore -B tools/level_blind_existing.py --reviewer-model google/gemma-3-12b-it --provider openrouter --temperature 0.7 --levels 34 \
    --out exp/validate/level_blind_gemma3_12b_p1 $RUN >> $LOG 2>&1 || { log "blind level step failed"; exit 1; }

unset OPENROUTER_PROVIDER
log "=== 5 key-blind judge (claude-sonnet-5-5, batch)"
$PY -W ignore -B tools/judge_blind.py --model claude-sonnet-5-5 --out exp/judge/judge_sonnet55_blind_p1 --batch --max-usd 6 $RUN >> $LOG 2>&1 \
    || { log "judge step failed"; exit 1; }

log "=== 6 language judge on the candidate bank + comparison with Qwen2.5-7B"
$PY -W ignore -B tools/pilot_compare.py >> $LOG 2>&1 || { log "comparison failed"; exit 1; }
log "=== PILOT DONE: exp/check/pilot_qwen38.md"
