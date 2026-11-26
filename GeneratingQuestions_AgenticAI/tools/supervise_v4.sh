#!/bin/bash
# restarts the v4 run if it stops early (up to 30 times)
cd /home/internship/genq_review
for i in $(seq 1 30); do
  grep -q "V4 GENERATION AND REVIEWER V1 ALL DONE" v4/run_v4.log 2>/dev/null && exit 0
  while pgrep -f "tools/run_v4_server.sh" >/dev/null; do sleep 30; done
  grep -q "V4 GENERATION AND REVIEWER V1 ALL DONE" v4/run_v4.log 2>/dev/null && exit 0
  echo "$(date '+%m-%d %H:%M:%S') supervisor: v4 stopped early, restart $i" >> v4/run_v4.log
  sleep 20
  bash tools/run_v4_server.sh >> v4/nohup.out 2>&1
done
