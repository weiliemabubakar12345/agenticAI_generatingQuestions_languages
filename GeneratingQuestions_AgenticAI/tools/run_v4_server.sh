#!/bin/bash
# damida - 2026-11-19 - round "v4": a FRESH generation of the 32 reported templates per model (en, ja, ko, and the Chinese script reported for the
# model: Qwen zht, the others zhs), same templates, settings and Ollama version as round 2 (revised templates, no vocabulary hint, schema mode,
# temperature 0.7, ten items per template, three attempts), then the UNCHANGED validator parts that run on the server: gemma3:12b key-blind
# reviewer (prompt "item") and the rule checks. Purpose: a held-out test for the improved validator, which is built on v3 only.
# Resumable (templates carry .done, stage markers in v4/).
export OLLAMA_BASE_URL=http://localhost:11500/v1
unset GENQ_VOCAB_HINT
export CONTINUE_ON_TIMEOUT=1
R=/home/internship/genq_review
PY=$R/.venv/bin/python
LOG=$R/v4/run_v4.log
cd $R
mkdir -p v4
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
gpu_ok() { docker exec ollama-gemma nvidia-smi -L >/dev/null 2>&1; }
fix_gpu() { if ! gpu_ok; then log "GPU lost: restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; sleep 25; fi; gpu_ok; }
( while true; do sleep 60; if ! gpu_ok; then log "watchdog: GPU lost, restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; fi; done ) &
WATCH=$!
trap "kill $WATCH 2>/dev/null" EXIT

tpl_list() {  # $1 = chinese script of the model
  local t=""
  for l in en ja ko $1; do for v in 1 2 3 4; do for s in listening reading; do t="$t ${l}_l${v}_${s}"; done; done; done
  echo $t
}
generate() {  # $1 model tag, $2 out dir, $3 chinese script
  local model=$1 out=$2 zh=$3
  [ -f v4/gen_$(basename $out).done ] && { log "skip generation $out (done)"; return 0; }
  for attempt in $(seq 1 20); do
    fix_gpu || { log "GPU missing after restart; stop"; return 3; }
    log "generate $out attempt $attempt"
    PYTHON=$PY bash tools/run_format_subset.sh "$model" schema 10 $out $(tpl_list $zh) >> $LOG 2>&1 && { touch v4/gen_$(basename $out).done; log "generate $out done"; return 0; }
    for d in $out/*_l?_*; do
      [ -d "$d" ] && [ ! -f "$d/.done" ] && { t=$(date +%H%M%S); mv "$d" "$d.aborted_$t"; mv "$d.log" "$d.aborted_$t.log" 2>/dev/null; log "moved aside $d"; }
    done
    sleep 30
  done
  return 1
}

log "=== v4 start"
generate qwen2.5:7b      exp/fmt/qwen2.5_7b_schema_v4       zht || exit 1
generate llama3.1:8b     exp/fmt/llama3.1_8b_schema_v4      zhs || exit 1
generate granite3.3:8b   exp/fmt/granite3.3_8b_schema_v4    zhs || exit 1
generate aya-expanse:8b  exp/fmt/aya-expanse_8b_schema_v4   zhs || exit 1
for m in qwen2.5_7b llama3.1_8b granite3.3_8b aya-expanse_8b; do printf 'loc/prompts' > exp/fmt/${m}_schema_v4/TEMPLATES.txt; done
log "=== generation done"

export OLLAMA_NUM_CTX=8192
RUNS="exp/fmt/qwen2.5_7b_schema_v4 exp/fmt/llama3.1_8b_schema_v4 exp/fmt/granite3.3_8b_schema_v4 exp/fmt/aya-expanse_8b_schema_v4"
for attempt in 1 2 3 4 5 6; do
  fix_gpu || break
  log "reviewer v1 attempt $attempt"
  $PY tools/validate_existing.py --reviewer-model gemma3:12b --provider ollama --temperature 0.7 --reviewer-prompt item \
     --out exp/validate/reviewer_gemma3_12b_item_v4 $RUNS >> $LOG 2>&1 && { touch v4/review_v1.done; break; }
  sleep 20
done
log "rule checks"
$PY tools/check_bank.py --out exp/check/rules_v4 $RUNS >> $LOG 2>&1
log "=== V4 GENERATION AND REVIEWER V1 ALL DONE"
