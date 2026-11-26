#!/bin/bash
# damida - 2026-11-17 - round 2 on the server GPU: new item templates + vocabulary hint for Chinese, all four models,
# then Traditional-Chinese conversion, then the gemma3:12b key-blind reviewer. Resumable (finished templates carry .done,
# stage markers in v2/). Same settings as the first round: schema mode, T=0.7, 10 items per template, 40 templates, max 3
# attempts, num_ctx 16384 for the generators (core/config default), Ollama 0.11.10 in the container ollama-gemma.
# The Claude solver and judge run afterwards (they need the API key, which stays on the Mac).
export OLLAMA_BASE_URL=http://localhost:11500/v1
export GENQ_VOCAB_HINT=zhs,zht
export CONTINUE_ON_TIMEOUT=1
R=/home/internship/genq_review
PY=$R/.venv/bin/python
LOG=$R/v2/run_v2.log
cd $R
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
gpu_ok() { docker exec ollama-gemma nvidia-smi -L >/dev/null 2>&1; }
fix_gpu() { if ! gpu_ok; then log "GPU lost: restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; sleep 25; fi; gpu_ok; }
( while true; do sleep 60; if ! gpu_ok; then log "watchdog: GPU lost, restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; fi; done ) &
WATCH=$!
trap "kill $WATCH 2>/dev/null" EXIT

have_model() { docker exec ollama-gemma ollama list 2>/dev/null | grep -q "^$1 "; }
generate() {  # $1 model tag, $2 out dir
  local model=$1 out=$2
  while ! have_model "$model"; do log "waiting for model $model (pull)"; sleep 120; done
  [ -f v2/gen_$(basename $out).done ] && { log "skip generation $out (done)"; return 0; }
  for attempt in $(seq 1 15); do
    fix_gpu || { log "GPU missing after restart; stop"; return 3; }
    log "generate $out attempt $attempt"
    PYTHON=$PY bash tools/run_format_matrix.sh "$model" schema 10 $out >> $LOG 2>&1 && { touch v2/gen_$(basename $out).done; log "generate $out done"; return 0; }
    for d in $out/*_l?_*; do
      [ -d "$d" ] && [ ! -f "$d/.done" ] && { t=$(date +%H%M%S); mv "$d" "$d.aborted_$t"; mv "$d.log" "$d.aborted_$t.log" 2>/dev/null; log "moved aside $d"; }
    done
    sleep 30
  done
  return 1
}

log "=== round 2 start"
generate qwen2.5:7b        exp/fmt/qwen2.5_7b_schema_v2
generate llama3.1:8b       exp/fmt/llama3.1_8b_schema_v2
generate aya-expanse:8b    exp/fmt/aya-expanse_8b_schema_v2
generate granite3.3:8b     exp/fmt/granite3.3_8b_schema_v2

for m in qwen2.5_7b granite3.3_8b aya-expanse_8b llama3.1_8b; do
  src=exp/fmt/${m}_schema_v2
  [ -d ${src}_zht_from_zhs ] || { $PY tools/make_converted_run.py $src ${src}_zht_from_zhs >> $LOG 2>&1 && log "converted $src"; }
done

export OLLAMA_NUM_CTX=8192
RUNS="exp/fmt/qwen2.5_7b_schema_v2 exp/fmt/llama3.1_8b_schema_v2 exp/fmt/granite3.3_8b_schema_v2 exp/fmt/aya-expanse_8b_schema_v2"
CONV="exp/fmt/qwen2.5_7b_schema_v2_zht_from_zhs exp/fmt/llama3.1_8b_schema_v2_zht_from_zhs exp/fmt/granite3.3_8b_schema_v2_zht_from_zhs exp/fmt/aya-expanse_8b_schema_v2_zht_from_zhs"
for attempt in 1 2 3 4 5; do
  fix_gpu || break
  log "reviewer main attempt $attempt"
  $PY tools/validate_existing.py --reviewer-model gemma3:12b --provider ollama --temperature 0.7 --reviewer-prompt item \
     --out exp/validate/reviewer_gemma3_12b_item_v2 $RUNS >> $LOG 2>&1 && break
  sleep 20
done
for attempt in 1 2 3 4 5; do
  fix_gpu || break
  log "reviewer conv attempt $attempt"
  $PY tools/validate_existing.py --reviewer-model gemma3:12b --provider ollama --temperature 0.7 --reviewer-prompt item \
     --out exp/validate/reviewer_gemma3_12b_item_v2_zhtconv $CONV >> $LOG 2>&1 && break
  sleep 20
done
log "rule checks"
$PY tools/check_bank.py --out exp/check/rules_v2 $RUNS $CONV >> $LOG 2>&1
log "=== ROUND 2 ALL DONE"
