#!/bin/bash
# damida - 2026-11-19 - keeps the Mac poller of the v4 test alive: restarts it if it exits before "ALL DONE v4 comparison" (crash, killed), at most 50 times
cd "$(dirname "$0")/.." || exit 1
for i in $(seq 1 50); do
  grep -q "ALL DONE v4 comparison" exp/check/v4_poll_mac.log 2>/dev/null && exit 0
  bash tools/v4_poll_mac.sh >> exp/check/v4_poll_nohup.out 2>&1
  grep -q "ALL DONE v4 comparison" exp/check/v4_poll_mac.log 2>/dev/null && exit 0
  echo "$(date '+%m-%d %H:%M:%S') supervisor: poller exited, restart $i" >> exp/check/v4_poll_mac.log
  sleep 60
done
