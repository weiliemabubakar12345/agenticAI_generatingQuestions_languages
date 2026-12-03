#!/bin/bash
# damida - 2026-11-27 - new: Round 5 screening pilot (rule in paper_r5/PLAN_round5.md): 80 items per model, key-blind Sonnet judge
# through OpenRouter, models one after another as their repairs finish.   bash tools/run_v6_pilot.sh muse_glimmer_30b ...
set -u
cd "$(dirname "$0")/.."
PY=../.venv_lex/bin/python
LOG=exp/logs/round5/run_v6_pilot.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
for SLUG in "$@"; do
  RUN=exp/fmt/${SLUG}_schema_v6
  while [ ! -f $RUN/.repaired ]; do sleep 60; done
  [ -s exp/judge/keys_v6_${SLUG}.jsonl ] || $PY -B tools/v6_keys.py $RUN > exp/judge/keys_v6_${SLUG}.jsonl
  $PY -B tools/v6_pilot_keys.py exp/judge/keys_v6_${SLUG}.jsonl $RUN > exp/judge/pilot_keys_v6_${SLUG}.jsonl
  log "=== pilot judge $SLUG ($(wc -l < exp/judge/pilot_keys_v6_${SLUG}.jsonl) items)"
  for pass in 1 2 3 4 5; do   # 429s leave items undone; judge_blind skips judged items, so repeat until all are judged
    JUDGE_WORKERS=3 bash tools/via_openrouter_claude.sh $PY -W ignore -B tools/judge_blind.py --model anthropic/claude-sonnet-5.5 \
        --out exp/judge/judge_sonnet55_blind_v6_${SLUG} --keys exp/judge/pilot_keys_v6_${SLUG}.jsonl $RUN >> exp/logs/round5/run_v6_judge_${SLUG}.log 2>&1
    left=$($PY -B -c "
import json,sys
want={(r['run'],r['template'],r['idx']) for r in map(json.loads,open('exp/judge/pilot_keys_v6_${SLUG}.jsonl'))}
got={(r['run'],r['template'],r.get('idx')) for r in map(json.loads,open('exp/judge/judge_sonnet55_blind_v6_${SLUG}/results.jsonl'))}
print(len(want-got))")
    log "$SLUG pilot pass $pass: $left items left"
    [ "$left" = 0 ] && break
    sleep 60
  done
done
log "=== PILOT DONE: $*"
