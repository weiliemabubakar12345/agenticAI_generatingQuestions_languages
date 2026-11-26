#!/bin/bash
# damida - 2026-11-18 - Mac side of the repair loop: whenever the server finishes another model (repair/model_*.done), sync the results and run the
# blind solver + key-blind judge + report (tools/repair_eval.py; every step is resumable and capped in US$). Stops after "REPAIR LOOP ALL DONE".
cd "$(dirname "$0")/.." || exit 1
PY=../.venv_genq/bin/python
LOG=exp/repair/poll_mac.log
mkdir -p exp/repair
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
evalall() {
  log "eval: sync"; $PY -B tools/repair_eval.py sync >> $LOG 2>&1 || { log "sync failed"; return 1; }
  log "eval: build"; $PY -B tools/repair_eval.py build >> $LOG 2>&1 || return 1
  log "eval: solver"; $PY -B tools/repair_eval.py solve >> $LOG 2>&1 || log "solver step failed (will retry next time)"
  log "eval: judge"; $PY -B tools/repair_eval.py judge >> $LOG 2>&1 || log "judge step failed (will retry next time)"
  log "eval: report"; $PY -B tools/repair_eval.py report > exp/repair/report.txt 2>> $LOG; cat exp/repair/report.txt >> $LOG
}
log "poller start"
while true; do
  n=$(ssh -o BatchMode=yes -o ConnectTimeout=15 ntust 'ls /home/internship/genq_review/repair/model_*.done 2>/dev/null | wc -l' 2>/dev/null)
  seen=$(cat exp/repair/.eval_seen 2>/dev/null || echo 0)
  if [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt "$seen" ]; then
    log "server finished $n model(s) (evaluated: $seen)"
    evalall && echo "$n" > exp/repair/.eval_seen
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=15 ntust 'grep -q "REPAIR LOOP ALL DONE" /home/internship/genq_review/repair/run_repair.log' 2>/dev/null; then
    [ "$(cat exp/repair/.eval_seen 2>/dev/null || echo 0)" -ge 4 ] || { evalall && echo 4 > exp/repair/.eval_seen; }
    log "=== ALL DONE (server and evaluation)"; break
  fi
  sleep 600
done
