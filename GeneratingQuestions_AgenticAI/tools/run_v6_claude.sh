#!/bin/bash
# damida - 2026-11-27 - new: run v6 (paper Round 5), Claude steps per generator, one generator at a time (OpenRouter limits Claude per model).
# Per model: (1) screening pilot (tools/v6_pilot_keys.py, rule in paper_r5/PLAN_round5.md; a model below the rule is not judged
# further), (2) key-blind judge (claude-sonnet-5.5) on all items in a shuffled order (tools/v6_keys.py), prompt caching of the
# instruction + level-spec prefix (JUDGE_CACHE=1, pinned to provider Anthropic on OpenRouter; the prompt text is unchanged),
# (3) rules v2 + solver v1 (claude-haiku-5.5, all items). Passes repeat until every item is judged (OpenRouter 429s leave items undone).
# Spend cap: CAP_USD (default 50) of new OpenRouter key usage from the start of this script; past it the judge stops (the judged items
# of that run are then a random sample of it).   caffeinate -i bash tools/run_v6_claude.sh muse_glimmer_30b ...
set -u
cd "$(dirname "$0")/.."
PY=../.venv_lex/bin/python
LOG=exp/logs/round5/run_v6_claude.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
OR_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d '"'"'")
usage() { curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OR_KEY" | python3 -c "import json,sys; print(json.load(sys.stdin)['data']['usage'])"; }
START=${START_USAGE:-$(usage)}; CAP=${CAP_USD:-50}
log "start usage $START, cap +$CAP"
export JUDGE_CACHE=1 JUDGE_WORKERS=3

judge_keys() {   # $1 slug, $2 keys file; returns 1 when the cap is reached
  local SLUG=$1 KEYS=$2 RUN=exp/fmt/$1_schema_v6
  for pass in 1 2 3 4 5 6; do
    bash tools/via_openrouter_claude.sh $PY -W ignore -B tools/judge_blind.py --model anthropic/claude-sonnet-5.5 \
        --out exp/judge/judge_sonnet55_blind_v6_${SLUG} --keys $KEYS $RUN >> exp/logs/round5/run_v6_judge_${SLUG}.log 2>&1 &
    local JP=$!
    while kill -0 $JP 2>/dev/null; do
      sleep 30
      U=$(usage)
      if python3 -c "import sys; sys.exit(0 if $U - $START > $CAP else 1)"; then kill $JP; log "!! spend cap reached (usage $U) during $SLUG"; return 1; fi
    done
    left=$($PY -B -c "
import json
want={(r['run'],r['template'],r['idx']) for r in map(json.loads,open('$KEYS'))}
f='exp/judge/judge_sonnet55_blind_v6_${SLUG}/results.jsonl'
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
  RUN=exp/fmt/${SLUG}_schema_v6
  while [ ! -f $RUN/.repaired ]; do sleep 60; done
  [ -s exp/judge/keys_v6_${SLUG}.jsonl ] || $PY -B tools/v6_keys.py $RUN > exp/judge/keys_v6_${SLUG}.jsonl
  $PY -B tools/v6_pilot_keys.py exp/judge/keys_v6_${SLUG}.jsonl $RUN > exp/judge/pilot_keys_v6_${SLUG}.jsonl
  log "=== $SLUG pilot"
  judge_keys $SLUG exp/judge/pilot_keys_v6_${SLUG}.jsonl || { log "=== STOPPED AT CAP"; exit 0; }
  verdict=$($PY -B -c "
import json
pk={(r['run'],r['template'],r['idx']) for r in map(json.loads,open('exp/judge/pilot_keys_v6_${SLUG}.jsonl'))}
rs=[r for r in map(json.loads,open('exp/judge/judge_sonnet55_blind_v6_${SLUG}/results.jsonl')) if (r['run'],r['template'],r['idx']) in pk]
ok=sum(not (r.get('grounded') is False or r.get('single_answer') is False or r.get('toxic') is True or r.get('actual_level')!=r['level']) for r in rs)
v=100*ok/max(len(rs),1)
print(f'{v:.0f}', 'replace' if v<50 and '${SLUG}'!='granite4.2_8b' else 'keep')")
  log "$SLUG pilot valid $verdict"
  case "$verdict" in *replace) log "$SLUG below the screening rule: not judged further"; continue;; esac
  log "=== $SLUG full judge + solver"
  ( bash tools/via_openrouter_claude.sh $PY -W ignore -B tools/check_bank.py --v2 --solve-all --out exp/check/solver_haiku_v6_${SLUG} \
      --solver-model anthropic/claude-haiku-5.5 --solver-provider anthropic --max-usd 4 --workers 3 $RUN >> exp/logs/round5/run_v6_solver_${SLUG}.log 2>&1 \
    && log "$SLUG solver done" || log "$SLUG solver FAILED" ) &
  judge_keys $SLUG exp/judge/keys_v6_${SLUG}.jsonl || { wait; log "=== STOPPED AT CAP"; exit 0; }
  wait
  log "$SLUG judge done"
done
log "=== CLAUDE STEPS DONE: $*"
