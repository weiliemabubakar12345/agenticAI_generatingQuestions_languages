#!/bin/bash
# restarts the reviewer-v2 run on the server if it stops early (up to 30 times)
cd /home/internship/genq_review
for i in $(seq 1 30); do
  [ -f v4/review2.done ] && exit 0
  while pgrep -f "tools/run_v4_review2_server.sh" >/dev/null; do sleep 30; done
  [ -f v4/review2.done ] && exit 0
  echo "$(date '+%m-%d %H:%M:%S') supervisor: reviewer v2 stopped early, restart $i" >> v4/review2.log
  sleep 20
  bash tools/run_v4_review2_server.sh >> v4/review2.nohup 2>&1
done
