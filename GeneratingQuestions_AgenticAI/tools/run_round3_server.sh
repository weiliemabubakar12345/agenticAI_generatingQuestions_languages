#!/bin/bash
# damida - 2026-11-18 - round 2b on the server GPU: Chinese templates (zhs, zht; 16 per model) again WITHOUT the vocabulary hint, all four
# models, same templates and settings as round 2; then the Traditional-Chinese conversion, the gemma3:12b key-blind reviewer and the
# rule checks. Reason: in round 2 the hint lowered the judged level match of Chinese (tools/round2_facts.py, paper Section 5).
# English, Japanese and Korean are unaffected by the hint (it is Chinese only) and are taken from round 2.
# Resumable (finished templates carry .done, stage markers in v3/).
export OLLAMA_BASE_URL=http://localhost:11500/v1
unset GENQ_VOCAB_HINT
export CONTINUE_ON_TIMEOUT=1
R=/home/internship/genq_review
PY=$R/.venv/bin/python
LOG=$R/v3/run_v3.log
cd $R
mkdir -p v3
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
gpu_ok() { docker exec ollama-gemma nvidia-smi -L >/dev/null 2>&1; }
fix_gpu() { if ! gpu_ok; then log "GPU lost: restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; sleep 25; fi; gpu_ok; }
( while true; do sleep 60; if ! gpu_ok; then log "watchdog: GPU lost, restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; fi; done ) &
WATCH=$!
trap "kill $WATCH 2>/dev/null" EXIT
TPL=""
for l in zhs zht; do for v in 1 2 3 4; do for s in listening reading; do TPL="$TPL ${l}_l${v}_${s}"; done; done; done

generate() {  # $1 model tag, $2 out dir
  local model=$1 out=$2
  [ -f v3/gen_$(basename $out).done ] && { log "skip generation $out (done)"; return 0; }
  for attempt in $(seq 1 15); do
    fix_gpu || { log "GPU missing after restart; stop"; return 3; }
    log "generate $out attempt $attempt"
    PYTHON=$PY bash tools/run_format_subset.sh "$model" schema 10 $out $TPL >> $LOG 2>&1 && { touch v3/gen_$(basename $out).done; log "generate $out done"; return 0; }
    for d in $out/*_l?_*; do
      [ -d "$d" ] && [ ! -f "$d/.done" ] && { t=$(date +%H%M%S); mv "$d" "$d.aborted_$t"; mv "$d.log" "$d.aborted_$t.log" 2>/dev/null; log "moved aside $d"; }
    done
    sleep 30
  done
  return 1
}

log "=== round 2b start (Chinese without vocabulary hint)"
generate qwen2.5:7b        exp/fmt/qwen2.5_7b_schema_v2nh
generate llama3.1:8b       exp/fmt/llama3.1_8b_schema_v2nh
generate granite3.3:8b     exp/fmt/granite3.3_8b_schema_v2nh
generate aya-expanse:8b    exp/fmt/aya-expanse_8b_schema_v2nh

for m in qwen2.5_7b granite3.3_8b aya-expanse_8b llama3.1_8b; do
  src=exp/fmt/${m}_schema_v2nh
  [ -d ${src}_zht_from_zhs ] || { $PY tools/make_converted_run.py $src ${src}_zht_from_zhs >> $LOG 2>&1 && log "converted $src"; }
done

export OLLAMA_NUM_CTX=8192
RUNS="exp/fmt/qwen2.5_7b_schema_v2nh exp/fmt/llama3.1_8b_schema_v2nh exp/fmt/granite3.3_8b_schema_v2nh exp/fmt/aya-expanse_8b_schema_v2nh"
CONV="exp/fmt/qwen2.5_7b_schema_v2nh_zht_from_zhs exp/fmt/llama3.1_8b_schema_v2nh_zht_from_zhs exp/fmt/granite3.3_8b_schema_v2nh_zht_from_zhs exp/fmt/aya-expanse_8b_schema_v2nh_zht_from_zhs"
for attempt in 1 2 3 4 5; do
  fix_gpu || break
  log "reviewer main attempt $attempt"
  $PY tools/validate_existing.py --reviewer-model gemma3:12b --provider ollama --temperature 0.7 --reviewer-prompt item \
     --out exp/validate/reviewer_gemma3_12b_item_v2nh $RUNS >> $LOG 2>&1 && break
  sleep 20
done
for attempt in 1 2 3 4 5; do
  fix_gpu || break
  log "reviewer conv attempt $attempt"
  $PY tools/validate_existing.py --reviewer-model gemma3:12b --provider ollama --temperature 0.7 --reviewer-prompt item \
     --out exp/validate/reviewer_gemma3_12b_item_v2nh_zhtconv $CONV >> $LOG 2>&1 && break
  sleep 20
done
log "rule checks"
$PY tools/check_bank.py --out exp/check/rules_v2nh $RUNS $CONV >> $LOG 2>&1
log "=== ROUND 2b ALL DONE"
