#!/bin/bash
# damida - 2026-11-18 - repair loop on the server GPU: for each model, the items of the final run (v3) that the validator did not bank are
# rewritten by the generator model (two arms: fb = feedback only, fbex = feedback + one passing item of the template as reference), in two
# rounds, and validated again by the unchanged validator (rule checks + gemma3:12b key-blind reviewer). The blind solver and the judge need
# the Anthropic API and run on the Mac afterwards (tools/repair_eval.py). Order: qwen, llama, granite, aya (each model is independent).
# Resumable: every step skips what is done (repair_map.jsonl, results.jsonl, markers in repair/).
export OLLAMA_BASE_URL=http://localhost:11500/v1
export OLLAMA_NUM_CTX=8192
unset GENQ_VOCAB_HINT
R=/home/internship/genq_review
PY=$R/.venv/bin/python
cd $R
mkdir -p repair exp/repair exp/repair_results
LOG=$R/repair/run_repair.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
gpu_ok() { docker exec ollama-gemma nvidia-smi -L >/dev/null 2>&1; }
fix_gpu() { if ! gpu_ok; then log "GPU lost: restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; sleep 25; fi; gpu_ok; }
( while true; do sleep 60; if ! gpu_ok; then log "watchdog: GPU lost, restarting ollama-gemma"; docker restart ollama-gemma >/dev/null; fi; done ) &
WATCH=$!
trap "kill $WATCH 2>/dev/null" EXIT

TAGS=(qwen2.5:7b llama3.1:8b granite3.3:8b aya-expanse:8b)
DIRS=(qwen2.5_7b llama3.1_8b granite3.3_8b aya-expanse_8b)
ARMS=(fb fbex)
REV=exp/validate/reviewer_gemma3_12b_item_v3/results.jsonl
CHK=exp/check/solver_haiku_v3/results.jsonl

name() { echo "$1_schema_v3_$2_r$3"; }          # model dir, arm, round

gen() {   # $1 tag, $2 model dir, $3 arm, $4 round
  local tag=$1 m=$2 arm=$3 rnd=$4
  local out=exp/repair/$(name $m $arm $rnd)
  [ -f repair/gen_$(basename $out).done ] && { log "skip gen $out (done)"; return 0; }
  local extra=""
  if [ "$rnd" = 2 ]; then
    local prev=$(name $m $arm 1)
    extra="--prev-run exp/repair/$prev --prev-reviewer exp/repair_results/$prev/reviewer/results.jsonl --prev-checks exp/repair_results/$prev/checks/results.jsonl"
  fi
  for attempt in $(seq 1 12); do
    fix_gpu || { log "GPU missing after restart; stop"; return 3; }
    log "repair $out attempt $attempt"
    $PY tools/repair_items.py --model $tag --arm $arm --round $rnd --base-run exp/fmt/${m}_schema_v3 \
        --base-reviewer $REV --base-checks $CHK --zh-pick exp/tables/zh_pick.json $extra --out $out >> $LOG 2>&1 \
        && { touch repair/gen_$(basename $out).done; log "repair $out done: $(wc -l < $out/repair_map.jsonl) source items processed"; return 0; }
    sleep 30
  done
  return 1
}

review() {   # $1 model dir, $2 arm, $3 round : rule checks + reviewer on the rewritten items
  local m=$1 arm=$2 rnd=$3
  local n=$(name $m $arm $rnd)
  [ -f repair/rev_$n.done ] && { log "skip review $n (done)"; return 0; }
  for attempt in $(seq 1 8); do
    fix_gpu || return 3
    log "reviewer $n attempt $attempt"
    $PY tools/validate_existing.py --reviewer-model gemma3:12b --provider ollama --temperature 0.7 --reviewer-prompt item \
        --out exp/repair_results/$n/reviewer exp/repair/$n >> $LOG 2>&1 && break
    sleep 20
    [ $attempt = 8 ] && return 1
  done
  $PY tools/check_bank.py --out exp/repair_results/$n/checks exp/repair/$n >> $LOG 2>&1
  touch repair/rev_$n.done
  log "reviewed $n: $(wc -l < exp/repair_results/$n/reviewer/results.jsonl 2>/dev/null) items"
}

log "=== repair loop start"
for k in 0 1 2 3; do
  tag=${TAGS[$k]}; m=${DIRS[$k]}
  log "--- model $tag"
  for arm in "${ARMS[@]}"; do gen $tag $m $arm 1 || { log "stop: generation failed ($m $arm r1)"; exit 1; }; done
  for arm in "${ARMS[@]}"; do review $m $arm 1 || { log "stop: review failed ($m $arm r1)"; exit 1; }; done
  for arm in "${ARMS[@]}"; do gen $tag $m $arm 2 || { log "stop: generation failed ($m $arm r2)"; exit 1; }; done
  for arm in "${ARMS[@]}"; do review $m $arm 2 || { log "stop: review failed ($m $arm r2)"; exit 1; }; done
  touch repair/model_$m.done
  log "--- model $tag done"
done
log "=== REPAIR LOOP ALL DONE"
