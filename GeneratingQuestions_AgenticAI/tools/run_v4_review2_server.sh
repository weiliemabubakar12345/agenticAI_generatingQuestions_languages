#!/bin/bash
# damida - 2026-11-19 - after the v4 generation and reviewer v1 (tools/run_v4_server.sh) are done: the validator-v2 reviewer (prompt "item2", gemma3:12b,
# same model, temperature and context as reviewer v1) on the same v4 items. Resumable; markers in v4/.
export OLLAMA_BASE_URL=http://localhost:11500/v1
export OLLAMA_NUM_CTX=8192
R=/home/internship/genq_review; PY=$R/.venv/bin/python; LOG=$R/v4/review2.log
cd $R
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
gpu_ok() { docker exec ollama-gemma nvidia-smi -L >/dev/null 2>&1; }
fix_gpu() { if ! gpu_ok; then log "GPU lost: restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; sleep 25; fi; gpu_ok; }
( while true; do sleep 60; if ! gpu_ok; then log "watchdog: GPU lost, restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; fi; done ) &
WATCH=$!; trap "kill $WATCH 2>/dev/null" EXIT
log "waiting for the v4 generation and reviewer v1"
until grep -q "V4 GENERATION AND REVIEWER V1 ALL DONE" v4/run_v4.log 2>/dev/null; do sleep 60; done
RUNS="exp/fmt/qwen2.5_7b_schema_v4 exp/fmt/llama3.1_8b_schema_v4 exp/fmt/granite3.3_8b_schema_v4 exp/fmt/aya-expanse_8b_schema_v4"
for attempt in $(seq 1 12); do
  fix_gpu || break
  log "reviewer v2 attempt $attempt"
  $PY tools/validate_existing.py --reviewer-model gemma3:12b --provider ollama --temperature 0.7 --reviewer-prompt item2 \
     --out exp/validate/reviewer_gemma3_12b_item2_v4 $RUNS >> $LOG 2>&1 && { touch v4/review2.done; log "=== REVIEWER V2 ALL DONE"; exit 0; }
  sleep 30
done
log "reviewer v2 stopped after retries"
