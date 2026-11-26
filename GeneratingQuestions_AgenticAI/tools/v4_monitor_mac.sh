#!/bin/bash
# damida - 2026-11-19 - health monitor for the overnight v4 run. Checks every 5 minutes; exits (so that Claude is woken) with a line "ANOMALY: ..." when something is wrong,
# "DONE" when the comparison exists, or "HEARTBEAT" after HEART minutes of healthy checks.
cd "$(dirname "$0")/.." || exit 1
HEART=${1:-45}
LOG=exp/check/v4_poll_mac.log
STATE=exp/check/.monitor_state; mkdir -p exp/check
srv_status() {
  ssh -o BatchMode=yes -o ConnectTimeout=20 ntust 'cd /home/internship/genq_review; now=$(date +%s);
   m() { [ -f "$1" ] && echo $(( now - $(stat -c %Y "$1") )) || echo -1; };
   echo "run_age=$(m v4/run_v4.log)"; echo "rev2_age=$(m v4/review2.log)";
   echo "gen_done=$(grep -c "=== generation done" v4/run_v4.log)"; echo "rev1_done=$(grep -c "V4 GENERATION AND REVIEWER V1 ALL DONE" v4/run_v4.log)"; echo "rev2_done=$([ -f v4/review2.done ] && echo 1 || echo 0)";
   echo "p_run=$(pgrep -fc "tools/run_v4_server.sh")"; echo "p_sup=$(pgrep -fc "tools/supervise_v4.sh")"; echo "p_rev2=$(pgrep -fc "tools/run_v4_review2_server.sh")"; echo "p_sup2=$(pgrep -fc "tools/supervise_review2.sh")";
   echo "gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)"; echo "disk=$(df --output=pcent / | tail -1 | tr -dc 0-9)"' 2>/dev/null
}
last_hb=$(date +%s)
while true; do
  now=$(date +%s)
  if grep -q "ALL DONE v4 comparison" $LOG 2>/dev/null; then echo "DONE: comparison exists ($(date +%H:%M))"; exit 0; fi
  s=$(srv_status); issues=""
  if [ -z "$s" ]; then
    first=$(cat $STATE.unreach 2>/dev/null || echo $now); echo $first > $STATE.unreach
    [ $(( now - first )) -gt 1200 ] && issues="$issues server unreachable for >20 min;"
  else
    rm -f $STATE.unreach
    eval "$s" 2>/dev/null
    if [ "${rev2_done:-0}" != 1 ]; then
      if [ "${gen_done:-0}" = 0 ]; then
        [ "${run_age:--1}" -gt 1500 ] && issues="$issues generation log silent for $((run_age/60)) min;"
        [ "${p_run:-0}" -eq 0 ] && [ "${p_sup:-0}" -le 1 ] && issues="$issues generation scripts are not running;"
      elif [ "${rev1_done:-0}" = 0 ]; then
        [ "${run_age:--1}" -gt 1200 ] && issues="$issues reviewer v1 log silent for $((run_age/60)) min;"
        [ "${p_run:-0}" -eq 0 ] && [ "${p_sup:-0}" -le 1 ] && issues="$issues reviewer v1 scripts are not running;"
      else
        [ "${rev2_age:--1}" -gt 1500 ] && issues="$issues reviewer v2 log silent for $((rev2_age/60)) min;"
        [ "${p_rev2:-0}" -eq 0 ] && [ "${p_sup2:-0}" -le 1 ] && issues="$issues reviewer v2 scripts are not running;"
      fi
    fi
    [ "${disk:-0}" -ge 99 ] && [ "${disk:-0}" -gt 99 ] && issues="$issues disk $disk%;"
  fi
  # Mac side
  pgrep -f "v4_poll_mac.sh" >/dev/null || issues="$issues Mac poller not running;"
  pgrep -f "v4_supervise_mac.sh" >/dev/null || issues="$issues Mac supervisor not running;"
  b=$(pmset -g batt | sed -n 2p); pct=$(echo "$b" | grep -o '[0-9]*%' | head -1 | tr -d %)
  echo "$b" | grep -q discharging && [ "${pct:-100}" -lt 35 ] && issues="$issues Mac battery ${pct}% and discharging;"
  nf=$(grep -c "failed" $LOG 2>/dev/null); nf=${nf:-0}; [ "$nf" -ge 3 ] && issues="$issues poller log has $nf 'failed' lines;"
  if [ "${gen_done:-0}" != 0 ] && [ ! -f exp/check/.v4_phaseA ]; then
    t0=$(cat $STATE.gen 2>/dev/null || echo $now); echo $t0 > $STATE.gen
    [ $(( now - t0 )) -gt 9000 ] && issues="$issues phase A (solver/judge) not finished 150 min after generation;"
  fi
  if [ -n "$issues" ]; then echo "ANOMALY ($(date +%H:%M)):$issues"; exit 2; fi
  if [ $(( now - last_hb )) -ge $(( HEART * 60 )) ]; then echo "HEARTBEAT ($(date +%H:%M)) healthy"; exit 0; fi
  sleep 300
done
