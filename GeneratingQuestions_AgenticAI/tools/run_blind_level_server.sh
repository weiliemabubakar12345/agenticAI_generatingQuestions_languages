#!/bin/bash
# damida - 2026-11-20 - blind level prediction (gemma3:12b, prompt level_blind.txt) for the L3/L4 items of v4 (held-out) and v3 (dev). Resumable; retries.
export OLLAMA_BASE_URL=http://localhost:11500/v1
export OLLAMA_NUM_CTX=8192
R=/home/internship/genq_review; PY=$R/.venv/bin/python; LOG=$R/v4/blind_level.log
cd $R
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
gpu_ok() { docker exec ollama-gemma nvidia-smi -L >/dev/null 2>&1; }
fix_gpu() { if ! gpu_ok; then log "GPU lost: restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; sleep 25; fi; gpu_ok; }
( while true; do sleep 60; if ! gpu_ok; then log "watchdog: GPU lost"; docker restart ollama-gemma >/dev/null; fi; done ) &
WATCH=$!; trap "kill $WATCH 2>/dev/null" EXIT
for tag in v4 v3; do
  RUNS="exp/fmt/qwen2.5_7b_schema_$tag exp/fmt/llama3.1_8b_schema_$tag exp/fmt/granite3.3_8b_schema_$tag exp/fmt/aya-expanse_8b_schema_$tag"
  for attempt in $(seq 1 12); do
    fix_gpu || break
    log "blind level $tag attempt $attempt"
    $PY tools/level_blind_existing.py --reviewer-model gemma3:12b --levels 34 --out exp/validate/level_blind_gemma3_12b_$tag $RUNS >> $LOG 2>&1 && { touch v4/blind_$tag.done; log "blind level $tag done"; break; }
    sleep 30
  done
done
log "=== BLIND LEVEL ALL DONE"
