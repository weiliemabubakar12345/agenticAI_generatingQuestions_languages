#!/bin/bash
# damida - 2026-11-19 - Mac side of the v4 test of validator v2: phase A (when the server has generated v4): sync the items, rule checks v1 (+ solver on every
# item) and v2, key-blind judge; phase B (when the server has finished reviewer v1 and v2): sync the reviewer results and compare (tools/validator_compare.py).
cd "$(dirname "$0")/.." || exit 1
PY=../.venv_lex/bin/python
LOG=exp/check/v4_poll_mac.log
S=ntust:/home/internship/genq_review
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
srv() { ssh -o BatchMode=yes -o ConnectTimeout=15 ntust "$@" 2>/dev/null; }
RUNS=(); for m in qwen2.5_7b llama3.1_8b granite3.3_8b aya-expanse_8b; do RUNS+=(exp/fmt/${m}_schema_v4); done
log "poller start"
while true; do
  if [ ! -f exp/check/.v4_phaseA ] && srv 'grep -q "=== generation done" /home/internship/genq_review/v4/run_v4.log'; then
    log "phase A: sync v4 items"
    for m in qwen2.5_7b llama3.1_8b granite3.3_8b aya-expanse_8b; do rsync -a --exclude='*.log' --exclude='*.aborted*' $S/exp/fmt/${m}_schema_v4/ exp/fmt/${m}_schema_v4/ || { log 'rsync failed, retry later'; sleep 300; continue 2; }; done
    log "phase A: rule checks v1 + solver on every item"
    $PY -W ignore -B tools/check_bank.py --solve-all --out exp/check/solver_haiku_v4 --solver-model claude-haiku-5-5 --solver-provider anthropic --max-usd 5 --workers 8 "${RUNS[@]}" >> $LOG 2>&1 || { log "solver step failed, retry later"; sleep 300; continue; }
    log "phase A: rule checks v2"
    $PY -W ignore -B tools/check_bank.py --v2 --out exp/check/rules_v4_v2 "${RUNS[@]}" >> $LOG 2>&1 || { log "rules v2 failed, retry later"; sleep 300; continue; }
    log "phase A: judge"
    [ "$(wc -l < exp/judge/judge_sonnet55_blind_v4/results.jsonl 2>/dev/null || echo 0)" -ge 3 ] || $PY -W ignore -B tools/judge_blind.py --model claude-sonnet-5-5 --out exp/judge/judge_sonnet55_blind_v4 --sync 3 "${RUNS[@]}" >> $LOG 2>&1
    $PY -W ignore -B tools/judge_blind.py --model claude-sonnet-5-5 --out exp/judge/judge_sonnet55_blind_v4 --batch --max-usd 12 "${RUNS[@]}" >> $LOG 2>&1 || { log "judge step failed, retry later"; sleep 300; continue; }
    touch exp/check/.v4_phaseA; log "phase A done"
  fi
  if [ -f exp/check/.v4_phaseA ] && [ ! -f exp/check/.v4_phaseB ] && srv 'test -f /home/internship/genq_review/v4/review2.done'; then
    log "phase B: sync reviewer results and compare"
    rsync -a $S/exp/validate/reviewer_gemma3_12b_item_v4/ exp/validate/reviewer_gemma3_12b_item_v4/ && rsync -a $S/exp/validate/reviewer_gemma3_12b_item2_v4/ exp/validate/reviewer_gemma3_12b_item2_v4/ || { sleep 300; continue; }
    $PY -W ignore -B tools/validator_compare.py --tag v4 --out exp/check/validator_compare_v4.md >> $LOG 2>&1 && { touch exp/check/.v4_phaseB; log "=== ALL DONE v4 comparison"; break; }
    sleep 300
  fi
  sleep 600
done
