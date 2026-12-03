#!/bin/bash
# damida - 2026-11-30 - new: Claude steps of the replication run v6r2 (paper_r5/PLAN_round5.md addendum 2026-11-30): copy of
# tools/run_v6_claude.sh with run tag v6r2 and no screening pilot (every item of run 2 counts). Same judge (claude-sonnet-5.5, key-blind,
# prompt caching, shuffled order of tools/v6_keys.py) and solver (claude-haiku-5.5). Spend cap CAP_USD (default 30).
#   caffeinate -i bash tools/run_v6r2_claude.sh qwen3.8_27b gemma4_31b ...
set -u
cd "$(dirname "$0")/.."
PY=../.venv_lex/bin/python
LOG=exp/logs/round5r2/run_v6r2_claude.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
OR_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d '"'"'")
usage() { curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OR_KEY" | python3 -c "import json,sys; print(json.load(sys.stdin)['data']['usage'])"; }
START=${START_USAGE:-$(usage)}; CAP=${CAP_USD:-30}
log "start usage $START, cap +$CAP"
export JUDGE_CACHE=1 JUDGE_WORKERS=3

judge_keys() {   # $1 slug, $2 keys file; returns 1 when the cap is reached
  local SLUG=$1 KEYS=$2 RUN=exp/fmt/$1_schema_v6r2
  for pass in 1 2 3 4 5 6; do
    bash tools/via_openrouter_claude.sh $PY -W ignore -B tools/judge_blind.py --model anthropic/claude-sonnet-5.5 \
        --out exp/judge/judge_sonnet55_blind_v6r2_${SLUG} --keys $KEYS $RUN >> exp/logs/round5r2/run_v6r2_judge_${SLUG}.log 2>&1 &
    local JP=$!
    while kill -0 $JP 2>/dev/null; do
      sleep 30
      U=$(usage)
      if python3 -c "import sys; sys.exit(0 if $U - $START > $CAP else 1)"; then kill $JP; log "!! spend cap reached (usage $U) during $SLUG"; return 1; fi
    done
    left=$($PY -B -c "
import json
want={(r['run'],r['template'],r['idx']) for r in map(json.loads,open('$KEYS'))}
f='exp/judge/judge_sonnet55_blind_v6r2_${SLUG}/results.jsonl'
import os
got={(r['run'],r['template'],r.get('idx')) for r in map(json.loads,open(f))} if os.path.exists(f) else set()
print(len(want-got))")
    log "$SLUG $(basename $KEYS) pass $pass: $left left"
    [ "$left" = 0 ] && return 0
    sleep 30
  done
  return 0
}

for SLUG in "$@"; do
  RUN=exp/fmt/${SLUG}_schema_v6r2
  while [ ! -f $RUN/.gen_review_done ]; do sleep 60; done
  [ -s exp/judge/keys_v6r2_${SLUG}.jsonl ] || $PY -B tools/v6_keys.py $RUN > exp/judge/keys_v6r2_${SLUG}.jsonl
  log "=== $SLUG full judge + solver (run 2)"
  ( bash tools/via_openrouter_claude.sh $PY -W ignore -B tools/check_bank.py --v2 --solve-all --out exp/check/solver_haiku_v6r2_${SLUG} \
      --solver-model anthropic/claude-haiku-5.5 --solver-provider anthropic --max-usd 4 --workers 3 $RUN >> exp/logs/round5r2/run_v6r2_solver_${SLUG}.log 2>&1 \
    && log "$SLUG solver done" || log "$SLUG solver FAILED" ) &
  judge_keys $SLUG exp/judge/keys_v6r2_${SLUG}.jsonl || { wait; log "=== STOPPED AT CAP"; exit 0; }
  wait
  log "$SLUG judge done"
done
log "=== CLAUDE STEPS DONE (run 2): $*"
