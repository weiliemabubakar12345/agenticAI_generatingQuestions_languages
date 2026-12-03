#!/bin/bash
# damida - 2026-11-30 - new: second judge in passes (OpenRouter 429s leave items undone; every pass judges only the missing ones)
#   bash tools/run_judge2_passes.sh <out dir> <keys file> <workers> RUNS...
set -u
cd "$(dirname "$0")/.."
OUT=$1; KEYS=$2; W=$3; shift 3
for pass in 1 2 3 4 5 6 7 8; do
  ../.venv_lex/bin/python -W ignore -B tools/judge_blind_or.py --model openai/gpt-6.1-terra --out $OUT --keys $KEYS --workers $W "$@"
  left=$(python3 -c "
import json,os
want={(r['run'],r['template'],r['idx']) for r in map(json.loads,open('$KEYS'))}
f='$OUT/results.jsonl'
got={(r['run'],r['template'],r.get('idx')) for r in map(json.loads,open(f))} if os.path.exists(f) else set()
print(len(want-got))")
  echo "$(date '+%H:%M:%S') pass $pass: $left left"
  [ "$left" = 0 ] && break
  sleep 60
done
